"""Thin inference wrapper around the official AutoVLA model for closed-loop use.

Reuses autovla/models/autovla.py (prompt construction, action-token decoding)
unchanged; only stubs the RL-reward module, which pulls in nuplan/navsim.
"""
import os
import tempfile
import sys
import types
from pathlib import Path

import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
AUTOVLA_DIR = REPO / "autovla"
sys.path.insert(0, str(AUTOVLA_DIR))

# models.autovla imports models.utils.score (PDM reward, needs nuplan). Not used at inference.
_stub = types.ModuleType("models.utils.score")
_stub.PDM_Reward = _stub.TrajectorySampling = _stub.Trajectory = None
sys.modules["models.utils.score"] = _stub

from models.autovla import AutoVLA  # noqa: E402
from transformers import Qwen2_5_VLForConditionalGeneration, RepetitionPenaltyLogitsProcessor  # noqa: E402

# AutoVLA's __init__ resizes the embeddings for the action tokens. The default mean-resizing
# samples the new rows from a multivariate normal on the GPU (~3 GB transient), and the
# checkpoint overwrites those rows right after, so skip it.
_resize = Qwen2_5_VLForConditionalGeneration.resize_token_embeddings
Qwen2_5_VLForConditionalGeneration.resize_token_embeddings = \
    lambda self, *a, **k: _resize(self, *a, **{**k, "mean_resizing": False})

# AutoVLA's from_pretrained() sets no attention backend. FlashAttention-2 speeds up the ViT's
# windowed attention; override with AUTOVLA_ATTN=sdpa if flash-attn isn't installed.
import transformers.models.qwen2_5_vl.modeling_qwen2_5_vl as _qwen_mod  # noqa: E402


def _rotary_flashatt_fp32(q, k, cos, sin):
    """transformers 4.49 feeds fp32 q/k with bf16 cos/sin to flash-attn's Triton rotary kernel
    (assertion error), and Triton also needs Python headers to build. Use the SDPA path's
    PyTorch rotary instead: same fp32 math, and flash-attn still does the attention."""
    return _qwen_mod.apply_rotary_pos_emb_vision(q, k, cos.float(), sin.float())


_qwen_mod.apply_rotary_pos_emb_flashatt = _rotary_flashatt_fp32
_from_pretrained = Qwen2_5_VLForConditionalGeneration.from_pretrained.__func__
Qwen2_5_VLForConditionalGeneration.from_pretrained = classmethod(
    lambda cls, *a, **k: _from_pretrained(
        cls, *a, **{"attn_implementation": os.environ.get("AUTOVLA_ATTN", "flash_attention_2"), **k}))


def load_state_dict_cached(ckpt: Path, dtype=torch.bfloat16):
    """Load the Lightning checkpoint; cache a safetensors copy in `dtype` for fast reloads."""
    from safetensors.torch import load_file, save_file
    tag = {torch.float16: "fp16", torch.bfloat16: "bf16"}[dtype]
    cache = ckpt.with_suffix(f".{tag}.safetensors")
    if cache.exists():
        return load_file(str(cache))
    sd = torch.load(ckpt, map_location="cpu", mmap=True, weights_only=False)["state_dict"]
    sd = {k.replace("autovla.", "", 1): v.to(dtype).contiguous() for k, v in sd.items()}
    save_file(sd, str(cache))
    return sd


class AutoVLAPolicy:
    def __init__(
        self,
        checkpoint=REPO / "models/AutoVLA_PDMS_89.ckpt",
        base_model=REPO / "models/Qwen2.5-VL-3B-Instruct",
        config=AUTOVLA_DIR / "config/training/qwen2.5-vl-3B-nuplan-grpo-cot.yaml",
        dtype=torch.bfloat16,  # L4/Ada: native dtype (use float16 on V100)
        device="cuda",
        use_cot=True,
        max_new_tokens=1024,
        fast_decode=True,
        cuda_graph=True,
    ):
        with open(config) as f:
            cfg = yaml.safe_load(f)
        cfg["model"]["pretrained_model_path"] = str(base_model)
        cfg["model"]["codebook_cache_path"] = str(AUTOVLA_DIR / "codebook_cache/agent_vocab.pkl")
        cfg["model"]["use_cot"] = use_cot

        # Build the VLM directly on the GPU: a CPU copy plus the state dict doesn't fit in 15 GB of RAM.
        self.model = AutoVLA(cfg, device=device)
        sd = load_state_dict_cached(Path(checkpoint), dtype)
        missing, unexpected = self.model.load_state_dict(sd, strict=False)
        assert not unexpected, unexpected[:5]
        assert not [m for m in missing if "vlm" in m], missing[:5]
        del sd
        self.model.vlm.to(device=device, dtype=dtype).eval()
        # Sharing the GPU with CARLA (~9 GB): release the ~3 GB load-time transient
        # (embedding resize), and skip cuDNN, whose conv3d workspace allocation fails as
        # CUDNN_STATUS_INTERNAL_ERROR when VRAM is tight. The only conv is the ViT patch embed.
        torch.cuda.empty_cache()
        torch.backends.cudnn.enabled = False
        self.model.device = device
        self.device = device
        self.max_new_tokens = max_new_tokens
        self._frame_dir = Path(tempfile.mkdtemp(prefix="autovla_", dir="/dev/shm"))
        self._path_cache, self._counter = {}, 0

        # Verified-draft decoding (exact greedy). ~30 of the ~45 output tokens are the fixed
        # fast-thinking boilerplate ("<think>\nThis is a straightforward scenario ... is: ").
        # The draft is learned from the first slow-path output, then fed through the prefill as a
        # guess and checked token by token against greedy decoding in that same forward pass.
        # Any mismatch (e.g. the model chooses CoT) falls back to plain generate().
        self.fast_decode = fast_decode
        self._draft = None
        self.stats = {"fast": 0, "slow": 0}
        gc = self.model.vlm.generation_config
        self._eos = set(gc.eos_token_id if isinstance(gc.eos_token_id, list) else [gc.eos_token_id])
        self._rep_penalty = RepetitionPenaltyLogitsProcessor(gc.repetition_penalty or 1.0)
        self._graph = None
        if fast_decode and cuda_graph:
            self._setup_cuda_graph()

    # ------------------------------------------------------------------ CUDA-graph decode
    MAX_CACHE = 1536   # prompt (~950) + draft (~30) + action tokens; longer calls take the slow path

    def _setup_cuda_graph(self):
        """Capture one text-decoder step over a StaticCache as a CUDA graph.

        Decode was ~51 ms/token, mostly kernel-launch and Python overhead (36 layers); replaying
        a graph gets it to ~35 ms (the L4's bandwidth floor for 6.2 GB of weights is ~21-25 ms).
        A static cache needs SDPA (flash-attn's padded path has data-dependent shapes), so the
        step is captured with SDPA text attention. Afterwards the layers go back to the loaded
        backend for the prefill and the slow path: a replay doesn't run the Python classes.
        """
        from transformers import StaticCache
        vlm = self.model.vlm
        orig_cls = [layer.self_attn.__class__ for layer in vlm.model.layers]
        orig_impl = vlm.config._attn_implementation
        for layer in vlm.model.layers:
            layer.self_attn.__class__ = _qwen_mod.Qwen2_5_VLSdpaAttention
        vlm.config._attn_implementation = "sdpa"
        self._scache = StaticCache(config=vlm.config, max_batch_size=1, max_cache_len=self.MAX_CACHE,
                                   device=self.device, dtype=vlm.dtype)
        dev = self.device
        self._g_ids = torch.zeros((1, 1), dtype=torch.long, device=dev)
        self._g_cpos = torch.zeros((1,), dtype=torch.long, device=dev)
        self._g_pos = torch.zeros((3, 1, 1), dtype=torch.long, device=dev)

        def step():
            h = vlm.model(input_ids=self._g_ids, position_ids=self._g_pos, past_key_values=self._scache,
                          cache_position=self._g_cpos, use_cache=True)[0]
            return vlm.lm_head(h[:, -1]).float()

        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.no_grad(), torch.cuda.stream(side):
            for _ in range(3):
                step()
        torch.cuda.current_stream().wait_stream(side)
        self._graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(self._graph):
            self._g_logits = step()
        self._scache.reset()
        for layer, cls in zip(vlm.model.layers, orig_cls):
            layer.self_attn.__class__ = cls
        vlm.config._attn_implementation = orig_impl

    def _graph_step(self, tok, pos, rope_delta):
        self._g_ids.fill_(tok)
        self._g_cpos.fill_(pos)
        self._g_pos.fill_(pos + rope_delta)
        self._graph.replay()
        return self._g_logits

    def _learn_draft(self, gen):
        """Cache the generated tokens before the first action token as the draft, if it is the
        fast-thinking preamble."""
        is_action = (gen >= self.model.action_start_id).nonzero()
        if self._draft is None and len(is_action) and "straightforward" in \
                self.model.processor.decode(gen[: is_action[0, 0]]):
            self._draft = gen[: is_action[0, 0]].to(self.device)

    def _draft_decode(self, inputs):
        """Exact greedy decoding with the draft verified in the prefill. Returns None on mismatch."""
        vlm, ids = self.model.vlm, inputs["input_ids"]
        n_in, draft = ids.shape[1], self._draft
        full = torch.cat([ids, draft[None]], 1)
        extra = {k: v for k, v in inputs.items() if k not in ("input_ids", "attention_mask")}
        vlm.rope_deltas = None   # force fresh multimodal RoPE indices for this prompt
        graph = self._graph is not None and full.shape[1] + 32 <= self.MAX_CACHE
        out = vlm(input_ids=full, attention_mask=torch.ones_like(full), use_cache=True, **extra)
        if graph:
            # Prefill ran on the fast backend into a DynamicCache; copy its KV into the static
            # buffers the graph reads. Slots past the current position are masked in the graph.
            L = full.shape[1]
            for sk, sv, dk, dv in zip(self._scache.key_cache, self._scache.value_cache,
                                      out.past_key_values.key_cache, out.past_key_values.value_cache):
                sk[:, :, :L].copy_(dk)
                sv[:, :, :L].copy_(dv)
            rope_delta = int(vlm.rope_deltas.reshape(-1)[0])
        logits = out.logits[0, n_in - 1:].float()          # predictions for draft[0..] and the next token
        logps = []
        for i in range(len(draft)):
            s = self._rep_penalty(full[:, : n_in + i], logits[i: i + 1])
            if int(s.argmax()) != int(draft[i]):
                return None
            logps.append(torch.log_softmax(s, -1)[0, draft[i]])
        seq, cache = full, out.past_key_values
        s = self._rep_penalty(seq, logits[-1:])
        gen, tok_logp = list(draft.tolist()), [float(x) for x in logps]
        limit = self.max_new_tokens - len(draft)
        if graph:
            limit = min(limit, self.MAX_CACHE - full.shape[1])
        n_action = 0
        for _ in range(limit):
            tok = int(s.argmax())
            gen.append(tok)
            tok_logp.append(float(torch.log_softmax(s, -1)[0, tok]))
            n_action += tok >= self.model.action_start_id
            # The trajectory is the first 10 action tokens; skip decoding the closing tags.
            if tok in self._eos or n_action == 10:
                break
            t = torch.tensor([[tok]], device=self.device)
            seq = torch.cat([seq, t], 1)
            if graph:
                logits_t = self._graph_step(tok, seq.shape[1] - 1, rope_delta)
            else:
                out = vlm(input_ids=t, attention_mask=torch.ones_like(seq), past_key_values=cache,
                          use_cache=True, cache_position=torch.tensor([seq.shape[1] - 1], device=self.device))
                cache = out.past_key_values
                logits_t = out.logits[0, -1:].float()
            s = self._rep_penalty(seq, logits_t)
        else:
            if graph:          # ran out of static cache before EOS: redo on the slow path
                return None
        return torch.tensor(gen), torch.tensor(tok_logp)

    def _paths(self, imgs, cam):
        """get_prompt() expects file paths; write frames to RAM-backed storage as JPEG
        (nuPlan sensor blobs are JPEGs). Cache by object id so history frames are written once."""
        out = []
        for im in imgs:
            key = (cam, id(im))
            if key not in self._path_cache:
                self._counter += 1
                path = self._frame_dir / f"{cam}_{self._counter % 64:02d}.jpg"
                im.save(path, quality=95)
                self._path_cache[key] = (str(path), im)
            out.append(self._path_cache[key][0])
        # keep cache small: only frames currently referenced
        live = {(cam, id(im)) for im in imgs}
        for k in [k for k in self._path_cache if k[0] == cam and k not in live]:
            del self._path_cache[k]
        return out

    @torch.no_grad()
    def __call__(self, front, front_left, front_right, speed, accel, command):
        """front/front_left/front_right: lists of 4 PIL images (oldest -> newest, 2 Hz).

        Returns dict with `trajectory` (10x3 array: x fwd, y left, heading; 0.5 s steps,
        ego frame), `text` (decoded completion), and per-token action log-probs.
        """
        feats = {
            "images": {
                "front_camera": self._paths(front, "f"),
                "front_left_camera": self._paths(front_left, "fl"),
                "front_right_camera": self._paths(front_right, "fr"),
            },
            "sensor_data_path": None,
            "vehicle_velocity": float(speed),
            "vehicle_acceleration": float(accel),
            "driving_command": command,
        }
        inputs = self.model.get_prompt(feats)
        inputs = {k: v.to(self.device) for k, v in inputs.items() if isinstance(v, torch.Tensor)}
        res = self._draft_decode(inputs) if (self.fast_decode and self._draft is not None) else None
        self.stats["fast" if res is not None else "slow"] += 1
        if res is None:
            out = self.model.vlm.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                output_scores=True,
                return_dict_in_generate=True,
            )
            gen = out.sequences[0, inputs["input_ids"].shape[1]:].cpu()
            logps = torch.stack([torch.log_softmax(s[0].float(), -1) for s in out.scores]).cpu()
            tok_logp = logps[torch.arange(len(gen)), gen]
            self._learn_draft(gen)
        else:
            gen, tok_logp = res
        text = self.model.processor.decode(gen, skip_special_tokens=False)
        is_action = gen >= self.model.action_start_id
        action_ids = gen[is_action][:10]
        traj = self.model.action_tokenizer.decode_token_ids_to_trajectory(action_ids)[0, 1:]
        traj = traj.numpy() if isinstance(traj, torch.Tensor) else np.zeros((10, 3))
        return {
            "trajectory": traj,
            "text": text,
            "action_logprobs": tok_logp[is_action][:10].numpy(),
            "n_action_tokens": int(is_action.sum()),
        }
