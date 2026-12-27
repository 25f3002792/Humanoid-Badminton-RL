"""CUDA graph replay throughput for heterogeneous dry forehands."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from twist_baseline.controller import FrozenPolicy
from . import graph_parity, throughput
from .warp_controller import WarpController

MODE = "heterogeneous"


def device_used_mib():
    free, total = torch.cuda.mem_get_info()
    return (total - free) / 2**20


def rollout(gpu, pose, commands, clock):
    sim = gpu.sim
    gpu.tracker.reset()
    sim.reset(pose)
    frames, batch = commands.shape[:2]
    shape = (frames, batch, 1)
    trace = dict(qpos=gpu.qpos.new_empty((frames, batch, 7)), time=clock.new_empty(shape),
                 finite=torch.empty(shape, dtype=torch.bool, device=sim.device),
                 overflow=sim.overflow.new_empty(shape),
                 saturated=torch.empty(shape, dtype=torch.long, device=sim.device))

    torch.cuda.synchronize()
    start = perf_counter()
    for i, command in enumerate(commands):
        gpu.tracker.reference.copy_(command)
        saturated, finite, flags = gpu.step()
        trace["qpos"][i].copy_(gpu.qpos[:, :7])
        trace["time"][i, :, 0].copy_(clock)
        trace["finite"][i, :, 0].copy_(finite)
        trace["overflow"][i, :, 0].copy_(flags)
        trace["saturated"][i, :, 0].copy_(saturated)
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    used = device_used_mib()
    health = graph_parity.health({k: v.cpu().numpy() for k, v in trace.items()}, MODE)
    recovery = health["recovered"]
    return throughput.rates(
        "warp", batch, frames,
        dict(wall_s=elapsed, device_used_mib=used, finite=all(health["finite"]), falls=sum(health["falls"]),
             recovery_failures=None if recovery is None else recovery.count(False),
             overflow_worlds=int(np.count_nonzero(health["overflow_bits"])),
             overflow_bits=int(np.bitwise_or.reduce(health["overflow_bits"])),
             clock_errors=health["time_valid"].count(False), passed=health["passed"]))


def benchmark(batch, repetitions, smoke):
    import warp as wp
    from .warp_physics import WarpPhysics

    frames = 2 if smoke else graph_parity.HORIZONS[MODE]
    started = perf_counter()
    sim = WarpPhysics(batch, court=True)
    gpu = WarpController(sim, FrozenPolicy(device=sim.device))
    clock = wp.to_torch(sim.data.time)
    torch.cuda.synchronize()
    ready = perf_counter()
    samples = [device_used_mib()]
    print(f"B={batch} initialized in {ready-started:.2f}s, preparing references", flush=True)
    pose, refs = graph_parity.inputs(MODE, batch, frames)
    commands = torch.as_tensor(refs, device=sim.device)
    sim.reset(pose)
    gpu.tracker.reference.copy_(commands[0])
    gpu.step()
    torch.cuda.synchronize()
    before = perf_counter()
    gpu.capture_physics()
    torch.cuda.synchronize()
    captured = perf_counter()
    samples.append(device_used_mib())
    for command in commands[:throughput.WARMUP]:
        gpu.tracker.reference.copy_(command)
        gpu.step()
    torch.cuda.synchronize()
    warmed = perf_counter()
    samples.append(device_used_mib())
    trials = []
    for i in range(1, repetitions + 1):
        result = rollout(gpu, pose, commands, clock)
        trials.append(result)
        samples.append(result["device_used_mib"])
        elapsed = perf_counter() - warmed
        print(f"B={batch} trial {i}/{repetitions} {result['episodes_s']:.2f} episodes/s "
              f"elapsed={perf_counter()-started:.1f}s remaining in batch~{elapsed*(repetitions-i)/i:.1f}s",
              flush=True)
    peak = dict(device_used_sampled=max(samples),
                torch_allocated=torch.cuda.max_memory_allocated()/2**20,
                torch_reserved=torch.cuda.max_memory_reserved()/2**20,
                warp_pool=wp.get_mempool_used_mem_high(str(sim.device))/2**20)
    passed = all(t["passed"] for t in trials)
    status = "smoke" if smoke else "ok"
    if not passed:
        status = "failed"
    return dict(status=status, device=torch.cuda.get_device_name(), init_s=ready-started,
                preparation_and_first_frame_s=before-ready, capture_s=captured-before,
                warmup_s=warmed-captured, peak_mib=peak, trials=trials,
                episodes_s=batch*repetitions/sum(t["wall_s"] for t in trials))


def run_batch(batch, repetitions, smoke):
    return run_isolated(benchmark, batch, repetitions, smoke)


def run_isolated(function, *args):
    # A failed capture can leave the process CUDA context unusable.
    try:
        with ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")) as pool:
            return pool.submit(function, *args).result()
    except Exception as exc:
        message = str(exc)
        oom = isinstance(exc, (torch.cuda.OutOfMemoryError, MemoryError)) or any(
            token in message.lower() for token in ("out of memory", "out_of_memory", "failed to allocate"))
        return dict(status="oom" if oom else "error", error=f"{type(exc).__name__}: {message}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", nargs="+", type=int, default=[256, 512, 1024])
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--smoke", action="store_true", help="Two frames, skips recovery")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.batches) < 2 or len(set(args.batches)) != len(args.batches) or args.repetitions < 1:
        parser.error("Use distinct batches >= 2 and positive repetitions")
    args.output.mkdir(parents=True, exist_ok=False)
    summary = args.output / "summary.json"
    report = dict(mode=MODE, cuda_graph=True, smoke=args.smoke, repetitions=args.repetitions,
                  requested=args.batches, batches={})
    start = perf_counter()
    for i, batch in enumerate(args.batches, 1):
        before = perf_counter()
        print(f"[{i}/{len(args.batches)}] B={batch} elapsed={before-start:.1f}s", flush=True)
        row = run_batch(batch, args.repetitions, args.smoke)
        elapsed = perf_counter() - start
        row["elapsed_s"] = perf_counter() - before
        report["batches"][batch] = row
        report["elapsed_s"] = elapsed
        tmp = summary.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        tmp.replace(summary)
        remaining = elapsed * (len(args.batches)-i) / i
        print(f"B={batch} {row['status']} elapsed={elapsed:.1f}s remaining~{remaining:.1f}s "
              f"{row.get('error', '')}", flush=True)
    return int(any(row["status"] in ("oom", "failed", "error") for row in report["batches"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
