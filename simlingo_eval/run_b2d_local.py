#!/usr/bin/env python3
"""Local (non-SLURM) Bench2Drive runner for SimLingo.

Same per-route invocation, resume and retry rules as SimLingo's start_eval_simlingo.py, but runs N workers on one
machine. Each worker gets its own CARLA server (started by the B2D evaluator) on separate RPC/TM ports.

  python simlingo_eval/run_b2d_local.py --workers 2 --seed 1
"""
import argparse
import json
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

SIMLINGO = Path(os.environ.get("SIMLINGO_ROOT", Path(__file__).resolve().parents[1] / "simlingo"))
CARLA_ROOT = Path(os.environ.get("CARLA_ROOT", Path.home() / "software/carla0915"))
CKPT = SIMLINGO / "pretrained/simlingo/checkpoints/epoch=013.ckpt/pytorch_model.pt"
NVIDIA_ICD = "/usr/share/vulkan/icd.d/nvidia_icd.json"
FAILED = {"Failed - Agent couldn't be set up", "Failed", "Failed - Simulation crashed", "Failed - Agent crashed"}


def is_done(res_file: Path) -> bool:
    try:
        d = json.loads(res_file.read_text())
        prog = d["_checkpoint"]["progress"]
        if len(prog) < 2 or prog[0] < prog[1]:
            return False
        return not any(r["status"] in FAILED for r in d["_checkpoint"]["records"])
    except Exception:
        return False


def kill_server(port: int):
    subprocess.run(f"ps -ef | grep -- '-carla-rpc-port={port} ' | grep -v grep | awk '{{print $2}}' | xargs -r kill -9",
                   shell=True)


def visible_gpus():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
                             capture_output=True, text=True, check=True).stdout
        return [int(x) for x in out.split()] or [0]
    except Exception:
        return [0]


def run_route(route: Path, wid: int, args, base: Path, extra_env=None):
    rid = route.stem.split("_")[-1].zfill(3)
    port, tm_port = 20000 + 100 * wid, 30000 + 100 * wid
    # Worker i -> GPU gpus[i % n] for both its CARLA server and its agent (PCI order, as nvidia-smi numbers them).
    gpus = getattr(args, "gpus", None) or visible_gpus()
    gpu = gpus[wid % len(gpus)]
    viz = base / "viz" / rid
    viz.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ,
               CARLA_ROOT=str(CARLA_ROOT), WORK_DIR=str(SIMLINGO), SAVE_PATH=str(viz) + "/", ROUTES=str(route),
               SCENARIO_RUNNER_ROOT=str(SIMLINGO / "Bench2Drive/scenario_runner"),
               CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(gpu),
               SIMLINGO_MODE=args.mode, SIMLINGO_PLAN_EVERY=str(args.plan_every),
               # Repo root first: Bench2Drive/leaderboard/team_code is a stale copy without config_simlingo.py.
               PYTHONPATH=":".join(map(str, [SIMLINGO, CARLA_ROOT / "PythonAPI/carla",
                                             SIMLINGO / "Bench2Drive/leaderboard",
                                             SIMLINGO / "Bench2Drive/scenario_runner"])))
    # Mesa ICDs (lavapipe, intel, ...) shift Vulkan adapter indices, so -graphicsadapter=N can land on a CPU
    # renderer that hangs the render thread. Enumerate only the NVIDIA GPUs.
    if "VK_ICD_FILENAMES" not in env and Path(NVIDIA_ICD).exists():
        env["VK_ICD_FILENAMES"] = NVIDIA_ICD
    env.update(extra_env or {})
    if args.dump:
        env["SIMLINGO_DUMP"] = str(Path(args.dump) / rid)
    agent = Path(__file__).resolve().parent / "agent_simlingo_fast.py"  # upstream agent + mode / plan-every switches
    cmd = [str(SIMLINGO / ".venv/bin/python"), "-u",
           str(SIMLINGO / "Bench2Drive/leaderboard/leaderboard/leaderboard_evaluator.py"),
           f"--routes={route}", "--repetitions=1", "--track=SENSORS",
           f"--checkpoint={base / 'res' / f'{rid}_res.json'}", "--timeout=600",
           f"--agent={agent}", f"--agent-config={CKPT}",
           f"--traffic-manager-seed={args.seed}", f"--port={port}", f"--traffic-manager-port={tm_port}", f"--gpu-rank={gpu}"]
    if args.profile:  # py-spy can only trace its own children here (ptrace_scope=1)
        cmd = [str(SIMLINGO / ".venv/bin/py-spy"), "record", "-r", "20", "-f", "raw", "-o",
               str(base / f"pyspy_{rid}.txt"), "--"] + cmd
    t0 = time.time()
    with open(base / "out" / f"{rid}_out.log", "a") as out, open(base / "err" / f"{rid}_err.log", "a") as err:
        p = subprocess.Popen(cmd, cwd=SIMLINGO, env=env, stdout=out, stderr=err, start_new_session=True)
        try:
            p.wait(timeout=args.route_timeout)
        except subprocess.TimeoutExpired:
            print(f"[w{wid}] route {rid} TIMEOUT after {args.route_timeout}s", flush=True)
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
    kill_server(port)
    return rid, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--gpus", type=int, nargs="*", help="GPU ids; worker i uses gpus[i %% n] (default: all GPUs)")
    ap.add_argument("--tries", type=int, default=2)
    ap.add_argument("--route-timeout", type=int, default=8 * 3600)
    ap.add_argument("--routes", default=str(SIMLINGO / "leaderboard/data/bench2drive_split"))
    ap.add_argument("--mode", choices=["orig", "eval", "fast"], default="orig",
                    help="orig = upstream inference; fast = eval mode + KV cache + CUDA graphs (agent_simlingo_fast.py)")
    ap.add_argument("--plan-every", type=int, default=1, help="run the model every N-th 20 Hz tick")
    ap.add_argument("--dump", help="dir to dump the first model inputs/outputs per route")
    ap.add_argument("--no-shuffle", action="store_true", help="run routes in id order")
    ap.add_argument("--profile", action="store_true", help="wrap each evaluator in py-spy record")
    ap.add_argument("--only", nargs="*", help="route ids to run (default: all)")
    ap.add_argument("--out", default=str(SIMLINGO / "eval_results/Bench2Drive/simlingo/bench2drive"))
    args = ap.parse_args()

    base = Path(args.out).resolve() / str(args.seed)  # evaluator runs with cwd=SIMLINGO
    for d in ("res", "out", "err", "viz"):
        (base / d).mkdir(parents=True, exist_ok=True)
    routes = sorted(Path(args.routes).glob("*.xml"), key=lambda r: int(r.stem.split("_")[-1]))
    if args.only:
        only = {int(x) for x in args.only}  # accepts "11" and "011"
        routes = [r for r in routes if int(r.stem.split("_")[-1]) in only]
        if len(routes) != len(only):
            sys.exit(f"--only: {len(only) - len(routes)} route ids not found")

    if not args.no_shuffle:  # B2D ids are grouped by scenario type; shuffle so partial results are representative
        import random
        random.Random(0).shuffle(routes)
    q = queue.Queue()
    for r in routes:
        q.put((r, args.tries))
    lock = threading.Lock()
    stats = {"done": 0, "skipped": 0, "gave_up": []}

    def worker(wid):
        while True:
            try:
                route, tries = q.get_nowait()
            except queue.Empty:
                return
            res = base / "res" / f"{route.stem.split('_')[-1].zfill(3)}_res.json"
            if is_done(res):
                with lock:
                    stats["skipped"] += 1
                continue
            rid, dt = run_route(route, wid, args, base)
            ok = is_done(res)
            with lock:
                if ok:
                    stats["done"] += 1
                elif tries > 1:
                    q.put((route, tries - 1))
                else:
                    stats["gave_up"].append(rid)
                n = stats["done"] + stats["skipped"]
                print(f"[w{wid}] {time.strftime('%H:%M:%S')} route {rid} {'ok' if ok else 'FAILED'} in {dt/60:.1f} min "
                      f"({n}/{len(routes)} complete)", flush=True)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(args.workers)]
    for i, t in enumerate(threads):
        t.start()
        time.sleep(20 * (i < len(threads) - 1))  # stagger server boots
    for t in threads:
        t.join()
    print(json.dumps(stats), flush=True)
    sys.exit(0 if not stats["gave_up"] else 1)


if __name__ == "__main__":
    main()
