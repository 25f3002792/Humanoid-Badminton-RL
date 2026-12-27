"""Check TWIST on identical states, then compare independent Newton standing loops."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from twist_baseline.controller import BODY, Controller, FrozenPolicy, STAND, pd_control
from .warp_controller import WarpController

ATOL = dict(observation=1e-6, action=1e-4, target=5e-5, torque=8e-3)


def preflight(cpu, tracker, frames=12):
    """Exercise history rollover, supplying the same previous raw actions to both."""
    errors = dict.fromkeys(ATOL, 0.)
    data = cpu.data

    def tensor(a):
        value = torch.tensor(a, dtype=torch.float32, device=tracker.weights.device)
        return value.expand(*tracker.reference.shape[:-1], -1)

    def check(key, expected, actual):
        diff = float(np.max(np.abs(expected - actual.cpu().numpy())))
        errors[key] = max(errors[key], diff) if np.isfinite(diff) else float("inf")

    for _ in range(frames):
        pos, vel = tensor(data.qpos), tensor(data.qvel)
        obs = tracker.observation(pos, vel, tensor(data.sensor("orientation").data),
                                  tensor(data.sensor("angular-velocity").data))
        check("observation", cpu.tracker.observation(data, STAND), obs)
        target = tracker.targets(obs)
        expected = cpu.tracker.targets(data, STAND)
        check("action", cpu.last_action, tracker.last_action)
        check("target", expected, target)
        check("torque", pd_control(expected, data)[0], tracker.pd_control(target, pos, vel)[0])
        tracker.last_action.copy_(tensor(cpu.last_action))
        for _ in range(20):
            data.ctrl[:] = pd_control(expected, data)[0]
            mujoco.mj_step(cpu.model, data)
    tracker.reset()
    passed = all(errors[k] <= tol for k, tol in ATOL.items())
    return dict(frames=frames, passed=passed, atol=ATOL,
                max_abs_error={k: v if np.isfinite(v) else None for k, v in errors.items()})


def metrics(rows, saturated, finite):
    result = dict(frames=len(rows), finite=finite, fell=False)
    if len(rows):
        pos = np.asarray(rows, dtype=float)
        if not np.isfinite(pos).all():
            result["finite"] = False
            pos = pos[np.isfinite(pos).all(axis=1)]
            if not len(pos):
                return result
        tilt = np.rad2deg(np.arccos(np.clip(1-2*(pos[:, 4]**2+pos[:, 5]**2), -1, 1)))
        rmse = np.sqrt(np.mean((pos[:, 7:][:, BODY]-STAND[8:][BODY])**2, axis=1))
        result.update(min_pelvis_m=float(pos[:, 2].min()), max_tilt_deg=float(tilt.max()),
                      mean_joint_rmse_rad=float(rmse.mean()),
                      saturation_fraction=saturated/(len(rows)*20*25),
                      fell=bool((pos[:, 2] < .4).any() or (tilt > 75).any()))
    return result


def compare(seconds, worlds=1):
    import warp as wp
    import mujoco_warp as mjw
    from .warp_physics import WarpPhysics

    if mujoco.__version__ != "4.2.0":
        raise RuntimeError("Use the dedicated MuJoCo 4.2.0 Warp environment")
    frames = round(seconds*50)
    if frames < 1 or not np.isclose(frames, seconds*50, rtol=0):
        raise ValueError("Expected a positive multiple of 0.02 seconds")
    torch.cuda.reset_peak_memory_stats(torch.cuda.current_device())
    sim = WarpPhysics(worlds)
    gpu = WarpController(sim, FrozenPolicy(device=sim.device))
    cpu = Controller(model=sim.cpu_model, solver="Newton")
    initial = sim.qpos[0].cpu().numpy().copy()
    cpu.reset(initial)
    report = dict(worlds=worlds, mujoco=mujoco.__version__, solver="Newton", seconds=seconds,
                  preflight=preflight(cpu, gpu.tracker))
    if not report["preflight"]["passed"]:
        return report

    cpu.reset(initial)
    cpu_rows = []
    gpu_rows = sim.qpos.new_empty((frames, worlds, 32))
    cpu_count = 0
    gpu_count = torch.zeros(worlds, dtype=torch.long, device=sim.device)
    cpu_finite = True
    gpu_finite = torch.ones(worlds, dtype=torch.bool, device=sim.device)
    flags = sim.overflow.clone()
    for frame in range(frames):
        try:
            cpu_count += cpu.step(STAND)
        except RuntimeError as exc:
            if str(exc) != "Nonfinite simulation state":
                raise
            cpu_finite = False
            break
        cpu_rows.append(cpu.data.qpos.copy())
        count, finite, overflow = gpu.step()
        flags |= overflow
        gpu_finite &= finite
        gpu_count += count
        gpu_rows[frame].copy_(gpu.qpos)

    # Transfer diagnostics only once the rollout is over.
    rows = gpu_rows[:len(cpu_rows)].cpu().numpy()
    results = [metrics(rows[:, i], count, ok) for i, (count, ok) in
               enumerate(zip(gpu_count.tolist(), gpu_finite.tolist()))]
    report.update(cpu=metrics(cpu_rows, cpu_count, cpu_finite),
                  warp=results[0] if worlds == 1 else results,
                  falls=sum(r["fell"] for r in results),
                  nonfinite_worlds=sum(not r["finite"] for r in results),
                  peak_mib=dict(torch_allocated=torch.cuda.max_memory_allocated()/2**20,
                                torch_reserved=torch.cuda.max_memory_reserved()/2**20,
                                warp_pool=wp.get_mempool_used_mem_high(str(sim.device))/2**20),
                  cpu_warnings=int(cpu.data.warning.number.sum()),
                  overflow_warnings=[bit.name for bit in mjw.OverflowType
                                     if (flags & int(bit)).any()])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=.04)
    parser.add_argument("--worlds", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    report = compare(args.seconds, args.worlds)
    summary = json.dumps(report, indent=2, allow_nan=False)
    (args.output / "summary.json").write_text(summary+"\n")
    print(json.dumps({k: v for k, v in report.items() if k != "warp" or args.worlds == 1},
                     indent=2, allow_nan=False))
    if (not report["preflight"]["passed"] or report["cpu_warnings"]
            or report["overflow_warnings"] or report["falls"] or report["nonfinite_worlds"]
            or report["cpu"]["fell"] or not report["cpu"]["finite"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
