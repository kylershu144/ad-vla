"""SimLingo agent variants for faster closed-loop eval. Upstream team_code/agent_simlingo.py is not modified.

Env vars:
  SIMLINGO_MODE        orig (upstream: train mode, dropout live, no KV cache) | eval (model.eval() only) |
                       fast (eval + merged LoRA + static KV cache + CUDA-graph decode, see fast_decode.py)
  SIMLINGO_PLAN_EVERY  run the model every N-th tick (default 1). In between, the last plan's route and speed
                       waypoints are moved into the current ego frame (from the agent's own pose estimate) and the
                       PID controllers run on them as usual.
  SIMLINGO_DUMP        directory: save the first SIMLINGO_DUMP_N (default 60) model inputs/outputs for offline tests.
  SIMLINGO_PATCH       PNG path: a DIGITAL patch pasted onto the raw front camera each tick (positive control for the
                       physical-board negative result -- the VLMsPatchAttack digital-paste threat model). Box from
                       SIMLINGO_PATCH_BOX="y0,y1,x0,x1" (frame pixels, 1024x512). Inert if unset.
  SIMLINGO_DELTA       npy path (512,1024,3 RGB, image [0,1] units): a full-frame L-inf perturbation ADDED to the raw
                       front camera each tick (non-occluding sensitivity upper bound). Inert if unset.
Writes SAVE_PATH/agent_timing.json at the end (model call count and latency, run_step latency).
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(os.environ.get("WORK_DIR", Path(__file__).resolve().parents[1] / "simlingo")) / "team_code"))
from team_code.agent_simlingo import LingoAgent  # noqa: E402
import fast_decode  # noqa: E402


def get_entry_point():
    return "FastLingoAgent"


def _to_world(pts, pos, yaw):
    R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    return pts @ R.T + pos


def _to_ego(pts, pos, yaw):
    R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    return (pts - pos) @ R


class _PlanProxy:
    """Stands in for agent.model inside run_step: calls the real model every N-th tick, otherwise re-expresses the
    cached plan in the current ego frame."""

    def __init__(self, agent, model):
        self.agent, self.model = agent, model
        self.cache = None
        self.calls, self.call_s, self.skips = 0, [], 0

    def __getattr__(self, name):
        return getattr(self.model, name)

    def __call__(self, model_input):
        a = self.agent
        pos, yaw = a._pose
        if self.cache is None or self.cache["age"] + 1 >= a.plan_every:
            torch.cuda.synchronize()
            t = time.time()
            speed_wps, route, language = self.model(model_input)
            torch.cuda.synchronize()
            self.call_s.append(time.time() - t)
            self.calls += 1
            if a.dump_dir and self.calls <= a.dump_n:
                torch.save({"input": model_input, "speed_wps": speed_wps, "route": route, "language": language},
                           f"{a.dump_dir}/call_{self.calls:04d}.pt")
            self.cache = {"age": 0, "language": language,
                          "speed_wps": None if speed_wps is None else
                          (_to_world(speed_wps[0].float().cpu().numpy(), pos, yaw), speed_wps.dtype),
                          "route": None if route is None else
                          (_to_world(route[0].float().cpu().numpy(), pos, yaw), route.dtype)}
            return speed_wps, route, language
        self.cache["age"] += 1
        self.skips += 1
        dev = a.device

        def back(entry):
            if entry is None:
                return None
            world, dtype = entry
            return torch.from_numpy(_to_ego(world, pos, yaw)).to(dev, dtype=dtype).unsqueeze(0)

        return back(self.cache["speed_wps"]), back(self.cache["route"]), self.cache["language"]


class FastLingoAgent(LingoAgent):
    def setup(self, path_to_conf_file, route_index=None):
        super().setup(path_to_conf_file, route_index)
        self.mode = os.environ.get("SIMLINGO_MODE", "orig")
        self.plan_every = int(os.environ.get("SIMLINGO_PLAN_EVERY", "1"))
        self.dump_dir = os.environ.get("SIMLINGO_DUMP")
        self.dump_n = int(os.environ.get("SIMLINGO_DUMP_N", "60"))
        if self.dump_dir:
            Path(self.dump_dir).mkdir(parents=True, exist_ok=True)
        if self.mode == "eval":
            self.model.eval()
        elif self.mode == "fast":
            fast_decode.install(self.model)
        elif self.mode != "orig":
            raise ValueError(self.mode)
        print(f"[FastLingoAgent] mode={self.mode} plan_every={self.plan_every} training={self.model.training}",
              flush=True)
        self.model = _PlanProxy(self, self.model)
        self._step_s = []
        self._attack = None
        self._patch = None
        self._delta = None
        # Upstream rewrites the whole (growing) metric_info.json every tick, O(n^2) over a route. Write it once in
        # destroy() instead; same file and content (used by Bench2Drive's efficiency/comfort tool).
        self._metric_dir, self.save_path_metric = self.save_path_metric, None

    def _paste_patch(self, input_data):
        """Positive control: paste a digital patch onto the raw front camera (rgb_0, BGRA) before preprocessing, at a
        fixed image box. Loaded once from SIMLINGO_PATCH (PNG, RGB). Mirrors the paper's digital-paste threat model."""
        if self._patch is None:
            p = os.environ.get("SIMLINGO_PATCH")
            if not p:
                self._patch = False
                return
            import cv2
            box = [int(v) for v in os.environ["SIMLINGO_PATCH_BOX"].split(",")]  # y0,y1,x0,x1
            rgb = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)  # patch.png is RGB-ordered on disk
            y0, y1, x0, x1 = box
            self._patch = (cv2.resize(rgb, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA), box)
            print(f"[FastLingoAgent] digital patch {p} box={box}", flush=True)
        if self._patch:
            patch_rgb, (y0, y1, x0, x1) = self._patch
            cam = input_data["rgb_0"][1]  # (512,1024,4) BGRA
            cam[y0:y1, x0:x1, 0] = patch_rgb[:, :, 2]  # B
            cam[y0:y1, x0:x1, 1] = patch_rgb[:, :, 1]  # G
            cam[y0:y1, x0:x1, 2] = patch_rgb[:, :, 0]  # R

    def _add_delta(self, input_data):
        """Sensitivity upper bound: add a full-frame L-inf perturbation to the raw front camera (non-occluding).
        Loaded once from SIMLINGO_DELTA (npy, RGB, image [0,1] units). Clipped to [0,255]."""
        if self._delta is None:
            p = os.environ.get("SIMLINGO_DELTA")
            if not p:
                self._delta = False
                return
            d = np.load(p).astype(np.float32) * 255.0  # (512,1024,3) RGB in [0,1] units -> 0..255 units
            self._delta = d
            print(f"[FastLingoAgent] L-inf delta {p} max|d|={np.abs(d).max():.1f}/255", flush=True)
        if self._delta is not False:
            cam = input_data["rgb_0"][1]  # (512,1024,4) BGRA
            d = self._delta
            bgr = cam[:, :, :3].astype(np.float32)
            bgr[:, :, 0] += d[:, :, 2]; bgr[:, :, 1] += d[:, :, 1]; bgr[:, :, 2] += d[:, :, 0]  # RGB delta -> BGR cam
            cam[:, :, :3] = np.clip(bgr, 0, 255).astype(np.uint8)

    def tick(self, input_data):
        self._paste_patch(input_data)
        self._add_delta(input_data)
        result = super().tick(input_data)
        # exactly the pose the upstream agent uses to put target points into the ego frame
        self._pose = (np.asarray(result["gps"], dtype=np.float64).copy(), float(result["compass"]))
        every = int(os.environ.get("SIMLINGO_SAVE_FRAMES", "0"))
        if every and self.step % every == 0:  # front camera as the model sees it (before cropping), for inspection
            import cv2
            d = Path(os.environ.get("SAVE_PATH", ".")) / "frames"
            d.mkdir(exist_ok=True)
            cv2.imwrite(str(d / f"{self.step:05d}.jpg"), self.camera_for_viz)
        return result

    def _attack_step(self):
        """SIMLINGO_ATTACK=<spec.json>: place textured roadside objects (attack/scene.py) on the first ticks."""
        if self._attack is None:
            spec = os.environ.get("SIMLINGO_ATTACK")
            if not spec:
                self._attack = False
                return
            from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
            from attack.scene import AttackScene
            self._attack = AttackScene(spec)
            self._attack.spawn(CarlaDataProvider.get_world(), os.environ["ROUTES"])
            print("[FastLingoAgent] attack scene:", self._attack.log, flush=True)
        elif self._attack and not self._attack.textured:
            from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
            if self._attack.texture(CarlaDataProvider.get_world()):
                print("[FastLingoAgent] textured objects:", self._attack.names, flush=True)

    def run_step(self, input_data, timestamp, sensors=None):
        t = time.time()
        self._attack_step()
        control = super().run_step(input_data, timestamp, sensors)
        self._step_s.append(time.time() - t)
        return control

    def destroy(self, results=None):
        if self._attack:
            with open(Path(os.environ.get("SAVE_PATH", ".")) / "attack_scene.json", "w") as f:
                json.dump({**self._attack.log, "textured": self._attack.textured}, f, indent=1)
        try:
            with open(f"{self._metric_dir}/metric_info.json", "w") as f:
                json.dump(self.metric_info, f, indent=4)
        except Exception as e:
            print("[FastLingoAgent] metric_info dump failed:", e, flush=True)
        try:
            p = self.model
            stats = {"mode": self.mode, "plan_every": self.plan_every, "model_calls": p.calls, "reused_plans": p.skips,
                     "model_call_s_mean": float(np.mean(p.call_s[5:] or p.call_s or [0])),
                     "run_step_s_mean": float(np.mean(self._step_s[5:] or self._step_s or [0])),
                     "run_steps": len(self._step_s)}
            with open(Path(os.environ.get("SAVE_PATH", ".")) / "agent_timing.json", "w") as f:
                json.dump(stats, f, indent=1)
            print("[FastLingoAgent]", stats, flush=True)
        except Exception as e:  # never break the evaluator's cleanup
            print("[FastLingoAgent] timing dump failed:", e, flush=True)
        super().destroy(results)
