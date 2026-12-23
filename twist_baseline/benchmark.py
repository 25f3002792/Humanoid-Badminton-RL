"""Headless TWIST latency benchmark. Run from the WSL checkout."""
import argparse
import json
import platform
import resource
import time

import mujoco
import numpy as np
import torch

from .controller import Controller, FrozenPolicy, STAND, pd_control


def stats(samples):
    return dict(zip(("mean", "median", "p95"), map(float, (
        np.mean(samples), np.median(samples), np.percentile(samples, 95)))))


def benchmark(device, warmup, iterations):
    weights = FrozenPolicy(device=device)
    sim = Controller(weights=weights)
    observation = sim.tracker.observation(sim.data, STAND)
    host = torch.from_numpy(observation).unsqueeze(0)
    cuda = weights.device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats()

    def measure(operation, synchronize=False):
        def run():
            operation()
            if cuda and synchronize:
                torch.cuda.synchronize()
        for _ in range(warmup):
            run()
        samples = []
        for _ in range(iterations):
            start = time.perf_counter_ns()
            run()
            samples.append((time.perf_counter_ns()-start)/1000)
        return stats(samples)

    result = {}
    with torch.inference_mode():
        if cuda:
            result["pageable_host_to_device_us"] = measure(lambda: host.to(device), True)
        for batch in (1, 4, 16):
            tensor = host.repeat(batch, 1).to(device)
            actions = weights.module(tensor)
            if actions.shape != (batch, 23):
                raise RuntimeError(f"Unexpected batch output shape {actions.shape}")
            result[f"forward_batch_{batch}_us"] = measure(lambda: weights.module(tensor), True)
    result["inference_round_trip_us"] = measure(lambda: weights.infer(observation))
    result["observation_us"] = measure(lambda: sim.tracker.observation(sim.data, STAND))
    target = sim.tracker.targets(sim.data, STAND)
    result["pd_tick_us"] = measure(lambda: pd_control(target, sim.data))

    sim.reset()
    physics = []
    for frame in range(warmup + iterations):
        target = sim.tracker.targets(sim.data, STAND)
        for _ in range(20):
            sim.data.ctrl[:], _ = pd_control(target, sim.data)
            start = time.perf_counter_ns()
            mujoco.mj_step(sim.model, sim.data)
            elapsed = (time.perf_counter_ns()-start)/1000
            if frame >= warmup:
                physics.append(elapsed)
    result["physics_tick_us"] = stats(physics)
    result["physics_ticks_per_s"] = 1e6 / np.mean(physics)
    sim.reset()
    result["full_frame_us"] = measure(lambda: sim.step(STAND))
    result["full_frames_per_s"] = 1e6 / result["full_frame_us"]["mean"]
    result["process_peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    if cuda:
        result["cuda_peak_allocated_mib"] = torch.cuda.max_memory_allocated()/2**20
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iterations", type=int, default=300)
    args = parser.parse_args()
    if args.iterations < 1 or args.warmup < 1:
        parser.error("iterations and warmup must be positive")
    result = benchmark(args.device, args.warmup, args.iterations)
    result.update(vars(args), python=platform.python_version(), torch=torch.__version__,
                  mujoco=mujoco.__version__, threads=torch.get_num_threads())
    if args.device == "cuda":
        result["gpu"] = torch.cuda.get_device_name(0)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
