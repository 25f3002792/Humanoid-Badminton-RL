"""Headless full-episode ForehandEnv and CUDA graph WarpForehandEnv throughput."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import json
import multiprocessing as mp
from pathlib import Path
import resource
from time import perf_counter

import mujoco
import numpy as np
import torch

from . import graph_throughput, throughput
from .env import ForehandEnv
from .reachability import checkpoint
from .task_parity import design

BATCHES = (64, 128, 256, 512, 1024, 2048)


def rss_mib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def rates(counts, wall_s):
    episodes = counts["episodes"]
    return dict(**counts, wall_s=wall_s, episodes_s=episodes/wall_s,
                decisions_s=episodes/wall_s, physics_steps_s=counts["physics_steps"]/wall_s)


def cpu_worker(cases):
    started = perf_counter()
    counts = Counter()
    with ForehandEnv(reward="shaped") as env:
        ready = perf_counter()
        env.reset(options={"feed": cases[0].feed})
        env.step(cases[0].action)
        warmed = perf_counter()
        throughput.start_barrier.wait(timeout=120)
        start = perf_counter()
        for case in cases:
            before = perf_counter()
            launch, _ = env.reset(options={"feed": case.feed})
            decision = perf_counter()
            final, reward, done, truncated, info = env.step(case.action)
            end = perf_counter()
            if not done or truncated:
                raise RuntimeError("Incomplete scalar episode")
            warnings = info["warnings"]
            counts.update(episodes=1, decisions=1, physics_steps=round(info["seconds"]*1000),
                          reset_s=decision-before, rollout_s=end-decision, falls=int(info["fall"]),
                          recoveries=int(info["recovered"]), legal_returns=int(info["legal_return"]),
                          nonfinite=int(not np.isfinite(np.r_[launch, final, reward]).all()),
                          warnings=int(bool(warnings)), overflows=int("FULL" in warnings))
        finish = perf_counter()
    return dict(init_s=ready-started, warmup_s=warmed-ready, start=start, end=finish,
                rss=rss_mib(), counts=counts)


def cpu_run(workers, panel, cycles):
    ctx = mp.get_context("spawn")
    cases = panel * cycles
    with ProcessPoolExecutor(workers, mp_context=ctx, initializer=throughput._init_worker,
                             initargs=(ctx.Barrier(workers),)) as pool:
        jobs = [pool.submit(cpu_worker, cases[i::workers]) for i in range(workers)]
        rows = [job.result() for job in jobs]
    wall = max(r["end"] for r in rows) - min(r["start"] for r in rows)
    totals = Counter()
    for row in rows:
        totals.update(row["counts"])
    return dict(init_s=max(r["init_s"] for r in rows), capture_s=0.,
                warmup_s=max(r["warmup_s"] for r in rows),
                peak_mib=dict(worker_rss_sum=sum(r["rss"] for r in rows)),
                **rates(totals, wall))


def gpu_run(batch, panel, cycles):
    import warp as wp
    from .warp_env import WarpForehandEnv

    cases = panel * (batch // len(panel))
    feeds = [c.feed for c in cases]
    actions = np.array([c.action for c in cases])
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    with closing(WarpForehandEnv(batch, reward="shaped", cuda_graph=True)) as env:
        torch.cuda.synchronize()
        ready = perf_counter()
        # First reset captures inside the common preparation. Time only that call.
        capture = env.controller.capture_physics
        capture_s = 0.

        def timed_capture():
            nonlocal capture_s
            torch.cuda.synchronize()
            before = perf_counter()
            capture()
            torch.cuda.synchronize()
            capture_s = perf_counter() - before

        env.controller.capture_physics = timed_capture
        env.reset(options={"feed": feeds})
        env.controller.capture_physics = capture
        torch.cuda.synchronize()
        prepared = perf_counter()
        env.step(actions)
        torch.cuda.synchronize()
        warmed = perf_counter()
        samples = [graph_throughput.device_used_mib()]
        counts = Counter()
        start = perf_counter()
        for _ in range(cycles):
            before = perf_counter()
            launch, _ = env.reset(options={"feed": feeds})
            torch.cuda.synchronize()
            decision = perf_counter()
            final, reward, done, truncated, info = env.step(actions)
            torch.cuda.synchronize()
            end = perf_counter()
            if not (done & ~truncated & info["valid"]).all().item():
                raise RuntimeError("Incomplete batched episode")
            finite = (info["finite"] & torch.isfinite(launch).all(1)
                      & torch.isfinite(final).all(1) & torch.isfinite(reward))
            flags = info["warnings"]
            counts.update(episodes=batch, decisions=batch, reset_s=decision-before,
                          rollout_s=end-decision, falls=info["fall"].sum().item(),
                          recoveries=info["recovered"].sum().item(),
                          legal_returns=info["legal_return"].sum().item(),
                          nonfinite=(~finite).sum().item(), overflows=(flags != 0).sum().item(),
                          warnings=(flags != 0).sum().item(),
                          physics_steps=batch*(env.frames-env.prefix_frames)*20)
            samples.append(graph_throughput.device_used_mib())
        wall = perf_counter() - start
        peak = dict(worker_rss_sum=rss_mib(), device_used_sampled=max(samples),
                    torch_allocated=torch.cuda.max_memory_allocated()/2**20,
                    torch_reserved=torch.cuda.max_memory_reserved()/2**20,
                    warp_pool=wp.get_mempool_used_mem_high(str(env.device))/2**20)
        return dict(device=torch.cuda.get_device_name(), cuda_graph=True, init_s=ready-started,
                    capture_s=capture_s, preparation_s=prepared-ready-capture_s,
                    warmup_s=warmed-prepared, peak_mib=peak, **rates(counts, wall))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=55)
    parser.add_argument("--cycles", type=int, default=3)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument("--cpu-only", action="store_true")
    backend.add_argument("--gpu-only", action="store_true")
    args = parser.parse_args()
    if args.cycles < 2 or args.seed < 0:
        parser.error("Use at least two cycles and a nonnegative seed")
    size = 5 if args.smoke else 64
    cycles = 2 if args.smoke else args.cycles
    workers = () if args.gpu_only else (1,) if args.smoke else throughput.WORKERS
    batches = () if args.cpu_only else (size,) if args.smoke else BATCHES
    configs = [("cpu", w) for w in workers] + [("warp", b) for b in batches]
    config = dict(version=1, trials=len(configs), seed=args.seed, cycles=cycles,
                  workers=list(workers), batches=list(batches), smoke=args.smoke,
                  panel_size=size, seconds=6, reward="shaped", cuda_graph=True,
                  torch=torch.__version__, mujoco=mujoco.__version__, numpy=np.__version__)
    rows = checkpoint(args.output, config, args.resume)
    panel = list(design(args.seed, size))
    summary = args.output / "summary.json"

    def save(active):
        tmp = summary.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(**config, active=active, results=rows),
                                  indent=2, allow_nan=False) + "\n")
        tmp.replace(summary)

    save(None)
    for i, (name, width) in enumerate(configs[len(rows):], len(rows)+1):
        save(dict(backend=name, workers_or_batch=width))
        print(f"[{i}/{len(configs)}] {name} {width} started", flush=True)
        before = perf_counter()
        function = cpu_run if name == "cpu" else gpu_run
        row = graph_throughput.run_isolated(function, width, panel, cycles)
        if "status" not in row:
            row["status"] = "failed" if row["nonfinite"] or row["warnings"] else "ok"
        row.update(backend=name, workers_or_batch=width, elapsed_s=perf_counter()-before)
        with (args.output / "progress.jsonl").open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        rows.append(row)
        save(None)
        print(f"{name} {width} {row['status']} {row['elapsed_s']:.1f}s "
              f"{row.get('episodes_s', 0):.2f} episodes/s {row.get('error', '')}", flush=True)
    return int(any(r["status"] != "ok" for r in rows))


if __name__ == "__main__":
    raise SystemExit(main())
