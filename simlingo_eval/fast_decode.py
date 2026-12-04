"""Fast greedy commentary decoding for SimLingo (InternVL2-1B / Qwen2-0.5B).

Upstream `LLM.greedy_sample` re-runs the whole ~600-token sequence for every generated token, and the agent runs in
training mode (LoRA dropout live). `install(model)` changes three things:
  1. model.eval() and LoRA merged into the base weights (deterministic, fewer kernels);
  2. prefill once with HF (FlashAttention-2), then copy the KV cache into static buffers;
  3. every decode step (embed -> 24 layers -> norm -> lm_head -> argmax) is one CUDA-graph replay.
`greedy_sample` keeps the upstream contract: returns (sampled_tokens incl. eos, input_embeds incl. all sampled tokens).
The final waypoint forward pass in DrivingModel.forward is unchanged (plain HF forward over the full sequence).
"""
import types

import torch
import torch.nn.functional as F
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb


class StaticGreedyDecoder:
    def __init__(self, causal_lm, embed_matrix, logit_matrix, max_len=1024):
        self.lm = causal_lm  # merged Qwen2ForCausalLM
        m = causal_lm.model
        cfg = causal_lm.config
        self.layers, self.norm, self.rotary = m.layers, m.norm, m.rotary_emb
        self.nh, self.kvh = cfg.num_attention_heads, cfg.num_key_value_heads
        self.hd = cfg.hidden_size // self.nh
        self.max_len = max_len
        self.E, self.W = embed_matrix, logit_matrix
        dev, dt = embed_matrix.device, embed_matrix.dtype
        L = len(self.layers)
        self.k = torch.zeros(L, 1, self.kvh, max_len, self.hd, device=dev, dtype=dt)
        self.v = torch.zeros_like(self.k)
        self.tok = torch.zeros(1, 1, dtype=torch.long, device=dev)   # graph input: token to feed
        self.pos = torch.zeros(1, dtype=torch.long, device=dev)      # graph input: its position
        self.next_tok = torch.zeros(1, 1, dtype=torch.long, device=dev)  # graph output
        self.ar = torch.arange(max_len, device=dev)
        self.graph = None

    @torch.no_grad()
    def _step(self):
        h = F.embedding(self.tok, self.E)  # [1,1,H]
        cos, sin = self.rotary(h, self.pos.view(1, 1))
        mask = (self.ar <= self.pos).view(1, 1, 1, self.max_len)
        g = self.nh // self.kvh
        for i, layer in enumerate(self.layers):
            r = h
            x = layer.input_layernorm(h)
            a = layer.self_attn
            q = a.q_proj(x).view(1, 1, self.nh, self.hd).transpose(1, 2)
            k = a.k_proj(x).view(1, 1, self.kvh, self.hd).transpose(1, 2)
            v = a.v_proj(x).view(1, 1, self.kvh, self.hd).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            self.k[i].index_copy_(2, self.pos, k)
            self.v[i].index_copy_(2, self.pos, v)
            K = self.k[i][:, :, None].expand(1, self.kvh, g, self.max_len, self.hd).reshape(1, self.nh, self.max_len, self.hd)
            V = self.v[i][:, :, None].expand(1, self.kvh, g, self.max_len, self.hd).reshape(1, self.nh, self.max_len, self.hd)
            o = F.scaled_dot_product_attention(q, K, V, attn_mask=mask)
            h = r + a.o_proj(o.transpose(1, 2).reshape(1, 1, self.nh * self.hd))
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        h = self.norm(h)
        self.next_tok.copy_(F.linear(h[:, -1], self.W).argmax(-1, keepdim=True))

    def _capture(self):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                self._step()
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self._step()

    @torch.no_grad()
    def greedy(self, input_embeds, attention_mask, eos_token_id, max_new_tokens=100):
        assert input_embeds.size(0) == 1
        T = input_embeds.size(1)
        assert T + max_new_tokens <= self.max_len, (T, self.max_len)
        out = self.lm(inputs_embeds=input_embeds, attention_mask=attention_mask, use_cache=True,
                      output_hidden_states=True, return_dict=True, num_logits_to_keep=1)
        kv = out.past_key_values
        if hasattr(kv, "key_cache"):  # DynamicCache
            kv = list(zip(kv.key_cache, kv.value_cache))
        for i in range(len(self.layers)):  # legacy tuple: ((k, v), ...) with k [1, kvh, T, hd], post-RoPE
            self.k[i, :, :, :T].copy_(kv[i][0])
            self.v[i, :, :, :T].copy_(kv[i][1])
        if self.graph is None:  # capture after the buffers hold a real prefix (warm-up writes are harmless)
            self.pos.fill_(T)
            self.tok.zero_()
            self._capture()
            for i in range(len(self.layers)):  # restore slot T, which warm-up/capture overwrote
                self.k[i, :, :, T:].zero_()
                self.v[i, :, :, T:].zero_()
        tok = F.linear(out.hidden_states[-1][:, -1], self.W).argmax(-1)  # same op as upstream
        toks = [tok]
        self.pos.fill_(T)
        for i in range(1, max_new_tokens):
            if eos_token_id is not None and int(tok) == eos_token_id:
                break
            self.tok.copy_(tok.view(1, 1))
            self.graph.replay()
            self.pos += 1
            tok = self.next_tok.view(1).clone()
            toks.append(tok)
        sampled = torch.stack(toks, dim=1)  # [1, n] incl. eos (or max_new_tokens tokens)
        new_embeds = F.embedding(sampled, self.E)
        return sampled, torch.cat([input_embeds, new_embeds], dim=1)


def install(driving_model, max_len=1024):
    """eval mode + merge LoRA + swap in the static-cache CUDA-graph greedy decoder. Returns the decoder."""
    driving_model.eval()
    llm = driving_model.language_model
    if hasattr(llm.model, "merge_and_unload"):
        llm.model = llm.model.merge_and_unload()
    dec = StaticGreedyDecoder(llm.model, driving_model.adaptors.language.embed_tokens.weight,
                              driving_model.adaptors.language.lm_head.weight, max_len=max_len)

    def greedy_sample(self, input_embeds, inputs_mask=None, max_new_tokens=100, temperature=0.0, top_k=None,
                      top_p=None, eos_token_id=None, cache_offset=0, input_embed_matrix=None, logit_matrix=None,
                      restrict_tokens=None, attention_mask=None, position_ids=None):
        assert temperature <= 0.0 and restrict_tokens is None and position_ids is None
        return dec.greedy(input_embeds, attention_mask, eos_token_id, max_new_tokens)

    llm.greedy_sample = types.MethodType(greedy_sample, llm)
    return dec
