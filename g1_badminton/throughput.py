"""Headless TWIST throughput on the Phase 5C dry court."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
import multiprocessing as mp
from pathlib import Path
import resource
from time import perf_counter

import mujoco
import numpy as np
import torch

from twist_baseline.controller import Controller, FrozenPolicy, STAND
from .experiment import tilt
from .reference import Forehand
from .scene import Grip, make_model
from .spatial import SpatialForehand
from .warp_controller import WarpController
from .warp_motion import samples

WORKERS = (1, 2, 4, 6)
BATCHES = (1, 16, 32, 64, 128, 256)
SWING = SpatialForehand(Forehand(80, 1.08, .9, 8), .02, -.03)
WARMUP = 10


def initial_pose(mode):
    return None if mode == "stand" else samples(SWING, False, 1)[0]


def reference(mode, frame):
    if mode == "stand":
        return STAND.astype(np.float32)
    return SWING(frame * .02)[0].astype(np.float32)


def falls(poses):
    angles = tilt(np.moveaxis(poses, -1, 0))
    return int(((poses[..., 2] < .4) | (angles > 75)).any(axis=0).sum())


def _init_worker(barrier):
    global start_barrier
    start_barrier = barrier


def cpu_worker(mode, frames):
    model = make_model(Grip.rolled(96))
    cpu = Controller(model=model, solver="Newton")
    initial = initial_pose(mode)
    poses = np.empty((frames, 6))
    cpu.reset(initial)
    ready = perf_counter()
    cpu.step(reference(mode, 1))
    first = perf_counter()
    for k in range(WARMUP):
        cpu.step(reference(mode, k+1))
    warmed = perf_counter()
    cpu.reset(initial)
    start_barrier.wait(timeout=120)
    start = perf_counter()
    for k in range(frames):
        cpu.step(reference(mode, k+1))
        poses[k] = cpu.data.qpos[:6]
    end = perf_counter()
    warnings = {mujoco.mjtWarning(i).name: int(w.number)
                for i, w in enumerate(cpu.data.warning) if w.number}
    return dict(ready=ready, first=first, warmed=warmed, start=start, end=end, warnings=warnings,
                falls=falls(poses), rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


def cpu_run(mode, workers, frames):
    ctx = mp.get_context("spawn")
    launch = perf_counter()
    with ProcessPoolExecutor(workers, mp_context=ctx, initializer=_init_worker,
                             initargs=(ctx.Barrier(workers),)) as pool:
        jobs = [pool.submit(cpu_worker, mode, frames) for _ in range(workers)]
        results = [job.result() for job in jobs]
    warnings = Counter()
    for result in results:
        warnings.update(result["warnings"])
    return dict(init_s=max(r["ready"] for r in results)-launch,
                first_frame_s=max(r["first"]-r["ready"] for r in results),
                warmup_s=max(r["warmed"]-r["first"] for r in results),
                wall_s=max(r["end"] for r in results)-min(r["start"] for r in results),
                peak_mib=dict(worker_rss_sum=sum(r["rss"] for r in results)),
                falls=sum(r["falls"] for r in results), warnings=dict(warnings))


class FrameProfile:
    """Adjacent events on the shared Torch/Warp stream. Read only after the run."""

    def __init__(self, device):
        self.stream = torch.cuda.current_stream(device)
        self.intervals = []
        self.host_ms = Counter()

    def begin(self):
        self.previous = torch.cuda.Event(enable_timing=True)
        self.previous.record(self.stream)
        self.start = perf_counter()

    def mark(self, stage):
        self.host_ms[stage] += (perf_counter() - self.start) * 1000
        event = torch.cuda.Event(enable_timing=True)
        event.record(self.stream)
        self.intervals.append((stage, self.previous, event))
        self.previous = event
        self.start = perf_counter()

    def summary(self, frames):
        stream_ms = Counter()
        calls = Counter()
        for stage, start, end in self.intervals:
            stream_ms[stage] += start.elapsed_time(end)
            calls[stage] += 1
        return {stage: dict(calls_per_frame=calls[stage] // frames,
                            host_dispatch_ms=self.host_ms[stage] / frames,
                            cuda_stream_ms=stream_ms[stage] / frames)
                for stage in calls}


def gpu_loop(gpu, mode, frames, profile=None):
    sim = gpu.sim
    commands = np.empty((sim.nworld, 33), np.float32)
    poses = gpu.qpos.new_empty((frames, sim.nworld, 6))
    valid = torch.ones(sim.nworld, dtype=torch.bool, device=sim.device)
    flags = sim.overflow.clone()
    for k in range(frames):
        if profile is not None:
            profile.begin()
        if mode == "stand":
            commands[:] = reference(mode, k+1)
        else:
            for row in commands:
                row[:] = reference(mode, k+1)
        if profile is not None:
            profile.mark("reference_generation")
        gpu.tracker.reference.copy_(torch.from_numpy(commands), non_blocking=True)
        if profile is None:
            _, finite, overflow = gpu.step()
        else:
            profile.mark("reference_upload")
            _, finite, overflow = gpu.step(profile)
        flags |= overflow
        valid &= finite
        poses[k].copy_(gpu.qpos[:, :6])
        if profile is not None:
            profile.mark("diagnostics")
    return poses, valid, flags


def measure_gpu(gpu, mode, initial, frames, profile=None):
    import mujoco_warp as mjw

    sim = gpu.sim
    gpu.tracker.reset()
    sim.reset(initial)
    torch.cuda.synchronize(sim.device)
    start = perf_counter()
    poses, valid, flags = gpu_loop(gpu, mode, frames, profile)
    dispatched = perf_counter()
    torch.cuda.synchronize(sim.device)
    end = perf_counter()
    bits = flags.cpu().numpy()
    warnings = {bit.name: int(np.count_nonzero(bits & int(bit))) for bit in mjw.OverflowType
                if (bits & int(bit)).any()}
    if not valid.all().item():
        warnings["nonfinite"] = int((~valid).sum().item())
    return dict(wall_s=end-start, host_loop_s=dispatched-start, final_sync_s=end-dispatched,
                falls=falls(poses.cpu().numpy()), warnings=warnings)


def gpu_run(mode, batch, frames, profile=False, cuda_graph=False):
    launch = perf_counter()
    import warp as wp
    from .warp_physics import WarpPhysics

    sim = WarpPhysics(batch, court=True)
    gpu = WarpController(sim, FrozenPolicy(device=sim.device))
    initial = initial_pose(mode)
    sim.reset(initial)
    torch.cuda.synchronize(sim.device)
    ready = perf_counter()
    gpu_loop(gpu, mode, 1)
    torch.cuda.synchronize(sim.device)
    first = perf_counter()
    if cuda_graph:
        gpu.capture_physics()
    captured = perf_counter()
    gpu_loop(gpu, mode, WARMUP)
    torch.cuda.synchronize(sim.device)
    warmed = perf_counter()
    ordinary = measure_gpu(gpu, mode, initial, frames)
    result = dict(init_s=ready-launch, first_frame_s=first-ready, warmup_s=warmed-captured,
                  cuda_graph=cuda_graph, capture_s=captured-first if cuda_graph else 0,
                  **ordinary,
                  peak_mib=dict(torch_allocated=torch.cuda.max_memory_allocated()/2**20,
                                torch_reserved=torch.cuda.max_memory_reserved()/2**20,
                                warp_pool=wp.get_mempool_used_mem_high(str(sim.device))/2**20))
    if profile:
        timer = FrameProfile(sim.device)
        measured = measure_gpu(gpu, mode, initial, frames, timer)
        result["instrumented"] = rates("warp", batch, frames, measured)
        result["wall_overhead_pct"] = 100 * (measured["wall_s"] / ordinary["wall_s"] - 1)
        result["throughput_loss_pct"] = 100 * (1 - ordinary["wall_s"] / measured["wall_s"])
        result["mean_ms_per_batched_frame"] = timer.summary(frames)
    return result


def rates(backend, size, frames, measurement):
    elapsed = measurement["wall_s"]
    fps = size*frames/elapsed
    return dict(backend=backend, workers_or_batch=size, frames_per_episode=frames,
                physics_steps_s=20*fps, controller_frames_s=fps, episodes_s=size/elapsed,
                **measurement)


def speedups(rows):
    cpu = {r["workers_or_batch"]: r["controller_frames_s"] for r in rows
           if r["backend"] == "cpu" and not r["falls"] and not r["warnings"]}
    for row in rows:
        fps = row["controller_frames_s"]
        row["vs_cpu_1"] = fps/cpu[1] if 1 in cpu else None
        row["vs_cpu_fastest"] = fps/max(cpu.values()) if cpu else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--cuda-graph", action="store_true",
                        help="Capture 20 PD/physics ticks after the first eager frame. Fail on capture error.")
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument("--cpu-only", action="store_true")
    backend.add_argument("--profile", action="store_true",
                         help="GPU only, ordinary then timed replay of the same workload")
    parser.add_argument("--batch", type=int, choices=BATCHES, help="Single GPU profile batch")
    args = parser.parse_args()
    if args.cpu_only and args.cuda_graph:
        parser.error("--cuda-graph requires GPU execution")
    if args.batch is not None and not args.profile:
        parser.error("--batch requires --profile")
    if not args.cpu_only and (mujoco.__version__ != "4.2.0" or not torch.cuda.is_available()):
        parser.error("Use the MuJoCo 4.2.0 Warp environment with CUDA enabled")
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(mujoco=mujoco.__version__, torch=torch.__version__, solver="Newton",
                  grip_deg=96, controller_hz=50, physics_hz=1000, warmup_frames=WARMUP,
                  smoke=args.smoke, forehand=asdict(SWING), results={})
    batches = BATCHES[:2] if args.smoke else BATCHES
    workers_to_run = WORKERS[:2] if args.smoke else WORKERS
    if args.profile:
        workers_to_run = ()
        batches = (args.batch,) if args.batch else (16, 128, 256)
        report["profile"] = dict(
            cuda_graph="20 PD/physics ticks with diagnostics" if args.cuda_graph else "Eager",
            host_dispatch_ms="CPU wall time including blocking calls, excluding event markers",
            cuda_stream_ms="CUDA event spans include idle gaps during host dispatch. Times overlap host.",
            comparison="Ordinary first, instrumented second after reset. Both include final device sync.")
    if args.cpu_only:
        batches = ()
    else:
        report["gpu"] = torch.cuda.get_device_name()
    for mode, seconds in (("stand", 15), ("forehand", 6)):
        frames = 2 if args.smoke else seconds*50
        rows = report["results"][mode] = []
        for workers in workers_to_run:
            rows.append(rates("cpu", workers, frames, cpu_run(mode, workers, frames)))
        for batch in batches:
            # Fresh process per batch so device allocator peaks are independent.
            with ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")) as pool:
                result = pool.submit(gpu_run, mode, batch, frames, args.profile, args.cuda_graph).result()
            rows.append(rates("warp", batch, frames, result))
        speedups(rows)
        (args.output/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    runs = [row for rows in report["results"].values() for row in rows]
    instrumented = [row["instrumented"] for row in runs if "instrumented" in row]
    if any(run["falls"] or run["warnings"] for run in runs + instrumented):
        raise SystemExit("Falls or warnings recorded")


if __name__ == "__main__":
    main()
