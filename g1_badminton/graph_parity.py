"""Phase 5C.3C.6B.1 closed-loop eager versus CUDA graph validation."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from twist_baseline.controller import FrozenPolicy, WRISTS
from . import throughput, warp_motion, warp_standing
from .experiment import tilt
from .warp_controller import WarpController

HORIZONS = dict(stand=750, motion=1000, heterogeneous=300)
LIMITS = dict(qpos=1e-4, qvel=1e-3, action=warp_standing.ATOL["action"],
              target=warp_standing.ATOL["target"], torque=warp_standing.ATOL["torque"],
              **warp_motion.FK_ATOL, time=0, saturated=0, finite=0, overflow=0)


def inputs(mode, worlds, frames):
    if mode == "stand":
        return throughput.initial_pose(mode), np.broadcast_to(
            throughput.reference(mode, 1), (frames, worlds, 33)).copy()
    motion = mode == "motion"
    programs = warp_motion.sources(mode, worlds)
    if motion:
        pose, refs, _ = warp_motion.samples(programs[0], True, frames)
        return pose, np.repeat(refs[:, None], worlds, axis=1)
    rows = [warp_motion.samples(p, False, frames)[:2] for p in programs]
    poses, commands = zip(*rows)
    return np.stack(poses), np.stack(commands, axis=1)


def state(gpu, clock):
    sim, tracker = gpu.sim, gpu.tracker
    return dict(qpos=sim.qpos, qvel=sim.qvel, torque=sim.ctrl, sensors=sim.sensors,
                time=clock, overflow=sim.overflow, history=tracker.history,
                reference=tracker.reference, action=tracker.last_action, target=tracker.target)


def rollout(gpu, clock, mode, initial, commands):
    sim, tracker = gpu.sim, gpu.tracker
    tracker.reset()
    sim.reset(initial)
    return record(gpu, clock, mode, commands)


def record(gpu, clock, mode, commands, *, measure_slip=False):
    """Record from the current state, including a restored diagnostic checkpoint."""
    sim, tracker = gpu.sim, gpu.tracker
    live = state(gpu, clock)
    start = {k: v.cpu().numpy().copy() for k, v in live.items()}
    mask = torch.arange(sim.nworld, device=sim.device) % 2 == 0
    checks = {}
    routed = torch.ones_like(mask)
    records = {key: [] for key in LIMITS}
    if measure_slip:
        records["slip"] = []
    diagnostics = []
    for i, command in enumerate(torch.as_tensor(commands, device=sim.device)):
        if mode == "reset" and i == 1:
            before = {k: v.clone() for k, v in live.items()}
            gpu.reset(mask)
            checks["continuing"] = all(torch.equal(v[~mask], before[k][~mask])
                                       for k, v in live.items())
            checks["reset"] = all(torch.equal(v[mask], torch.as_tensor(start[k], device=sim.device)[mask])
                                  for k, v in live.items())
        tracker.reference.copy_(command)
        count, valid, flags = gpu.step()
        diagnostics.append((count, valid, flags))
        history = tracker.history[:, -1]
        routed &= (history[:, :27] == command[:, :27]).all(-1)
        routed &= (history[:, 27:31] == command[:, 28:32]).all(-1)
        routed &= (tracker.target[:, WRISTS] == command[:, WRISTS+8]).all(-1)
        if measure_slip:
            records["slip"].append(sim.loaded_slip())
        center, rotation, velocity = sim.racket().split((3, 9, 3), dim=1)
        frame = dict(qpos=sim.qpos, qvel=sim.qvel, action=tracker.last_action,
                     target=tracker.target, torque=sim.ctrl, center_m=center, rotation=rotation,
                     velocity_m_s=velocity, time=clock[:, None], saturated=count[:, None],
                     finite=valid[:, None], overflow=flags[:, None])
        for key, value in frame.items():
            records[key].append(value.clone())
    trace = {key: torch.stack(values).cpu().numpy() for key, values in records.items()}
    # Replay must not overwrite diagnostics returned to previous callers.
    checks["frame_owned"] = all(
        np.array_equal(trace[key][..., 0], torch.stack(values).cpu().numpy())
        for key, values in zip(("saturated", "finite", "overflow"), zip(*diagnostics)))
    checks["routing"] = bool(routed.all())
    if mode == "reset":
        wrist = trace["target"][:, :, WRISTS[0]]
        checks["changing_targets"] = np.array_equal(wrist, commands[:, :, WRISTS[0]+8]) and bool(
            (np.diff(wrist[:, ::2], axis=0) != 0).all())
        checks["distinct_worlds"] = bool((trace["qpos"][0, ::2, 7+WRISTS[0]]
                                         != trace["qpos"][0, 1, 7+WRISTS[0]]).all())
    return start, trace, checks


def health(trace, mode, *, continuing=None):
    pos = trace["qpos"]
    frames, worlds = pos.shape[:2]
    # Warp adds the float32 timestep once per physics tick.
    ticks = (frames + int(continuing is not None))*20
    expected = np.cumsum(np.full(ticks, .001, np.float32))[19::20]
    times = np.broadcast_to(expected[:frames, None], (frames, worlds)).copy()
    if continuing is not None:
        times[:, continuing] = expected[1:, None]
    if mode == "reset":
        times[1:, ::2] = expected[:-1, None]
    finite = trace["finite"][..., 0].astype(bool)
    for values in trace.values():
        finite &= np.isfinite(values).all(-1)
    flags = np.bitwise_or.reduce(trace["overflow"][..., 0].astype(np.int64), axis=0)
    counts = trace["saturated"][..., 0]
    time_ok = (trace["time"][..., 0] == times).all(0)
    falls, recovery = [], []
    for i in range(worlds):
        poses = pos[:, i].astype(float)
        falls.append(bool(throughput.falls(poses[:, None])))
        if mode == "heterogeneous" and frames >= 300:
            tail = poses[249:]
            recovery.append(warp_motion.recovered(dict(
                seconds=frames*.02, fall=falls[-1], warnings=bool(flags[i]),
                recovery_min_height_m=tail[:, 2].min(), recovery_max_tilt_deg=tilt(tail.T).max(),
                recovery_xy_excursion_m=np.linalg.norm(tail[:, :2]-tail[0, :2], axis=1).max())))
    passed = (finite.all() and not flags.any() and time_ok.all() and not any(falls)
              and all(recovery) and ((counts >= 0) & (counts <= 500)).all())
    return dict(finite=finite.all(0).tolist(), overflow_bits=flags.tolist(),
                time_valid=time_ok.tolist(), falls=falls, recovered=recovery or None,
                saturated_ticks=counts.astype(np.int64).sum(0).tolist(), passed=bool(passed))


def compare(mode, eager, graph):
    start, expected, checks = eager
    initial, actual, replay_checks = graph
    same = all(np.array_equal(initial[k], v) for k, v in start.items())
    left, right = health(expected, mode), health(actual, mode)
    passed = same and all(checks.values()) and all(replay_checks.values()) and left == right and left["passed"]
    errors = {}
    for key, limit in LIMITS.items():
        if key in ("finite", "overflow"):
            delta = (expected[key] != actual[key]).any(axis=2)
        else:
            delta = np.abs(expected[key] - actual[key]).max(axis=2)
        peaks = delta.max(axis=0).astype(float)
        worst = int(peaks.argmax())
        passed &= bool((peaks <= limit).all())
        errors[key] = dict(per_world=[float(x) if np.isfinite(x) else None for x in peaks],
                           worst_world=worst, worst_frame=int(delta[:, worst].argmax())+1)
        if np.isfinite(peaks).all():
            errors[key].update(p50=float(np.median(peaks)), p95=float(np.percentile(peaks, 95)),
                               maximum=float(peaks[worst]))
    return dict(frames=len(expected["time"]), identical_start=same, eager=left, graph=right,
                eager_checks=checks, graph_checks=replay_checks, errors=errors, passed=passed)


@torch.no_grad()
def validate(batch, smoke):
    import warp as wp
    from .warp_physics import WarpPhysics

    sim = WarpPhysics(batch, court=True)
    gpu = WarpController(sim, FrozenPolicy(device=sim.device))
    clock = wp.to_torch(sim.data.time)
    cases = {mode: inputs(mode, batch, 2 if smoke else frames) for mode, frames in HORIZONS.items()}
    probe = inputs("stand", batch, 3)[1]
    probe[:, ::2, 27] = np.array([2., 0., -.1])[:, None]
    probe[2, 1::2, 27] = .3
    cases["reset"] = None, probe
    throughput.gpu_loop(gpu, "stand", 1)

    def run_cases():
        runs = {mode: rollout(gpu, clock, mode, *args) for mode, args in cases.items()}
        # Continuing worlds follow uninterrupted standing, reset rows restart frame one.
        stand = runs["stand"][1]
        _, reset, checks = runs["reset"]
        checks["independent"] = all(
            np.array_equal(reset[k][1, ::2], v[0, ::2]) and
            np.array_equal(reset[k][:2, 1::2], v[:2, 1::2]) for k, v in stand.items())
        checks["saturation_changed"] = bool((reset["saturated"][0, ::2] > stand["saturated"][0, ::2]).all())
        return runs

    eager = run_cases()
    before = {k: v.clone() for k, v in state(gpu, clock).items()}
    torch.cuda.synchronize(sim.device)
    gpu.capture_physics()
    preserved = all(torch.equal(v, before[k]) for k, v in state(gpu, clock).items())
    results = {mode: compare(mode, eager.pop(mode), run) for mode, run in run_cases().items()}
    return dict(batch=batch, smoke=smoke, mujoco=mujoco.__version__, atol=LIMITS,
                capture_preserved_state=preserved, results=results,
                checks_passed=preserved and all(row["passed"] for row in results.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.batch < 2:
        parser.error("Selective reset requires at least two worlds")
    args.output.mkdir(parents=True, exist_ok=False)
    report = validate(args.batch, args.smoke)
    path = args.output / "summary.json"
    path.write_text(json.dumps(report, allow_nan=False, separators=(",", ":"))+"\n")
    print(path)
    if not report["checks_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
