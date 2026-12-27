"""Paired behavioural validation of eager and captured TWIST physics."""
import argparse
import json
from pathlib import Path
import time

import mujoco
import numpy as np
import torch
import warp as wp

from twist_baseline.controller import FrozenPolicy, WRISTS
from . import graph_diagnostics as diagnostics, graph_parity as parity, warp_motion
from .reference import standing
from .warp_controller import WarpController
from .warp_physics import WarpPhysics

# Fixed absolute margins on differences of batch averages, in native units.
MARGINS = dict(joint_rmse_rad=.01, root_height_rmse_m=.005,
               face_center_rmse_m=.02, face_orientation_rmse_deg=2.,
               face_velocity_rmse_m_s=.15, min_pelvis_m=.01, max_tilt_deg=2.,
               saturation_fraction=.005, left_slip_m_s=.05, right_slip_m_s=.05)
EVENT_MARGIN = .05
# Upward-rounded Student t(.95), using the next smaller listed degrees of freedom.
CRITICAL = {1: 6.314, 2: 2.921, 3: 2.354, 4: 2.132, 5: 2.016, 6: 1.944,
            7: 1.895, 8: 1.860, 9: 1.834, 10: 1.813, 15: 1.754, 20: 1.725,
            25: 1.709, 30: 1.698, 40: 1.684, 50: 1.676, 59: 1.672, 100: 1.661}


def interval(values):
    n = len(values)
    effect = float(np.mean(values))
    if n < 2:
        return effect, None, "inconclusive"
    critical = CRITICAL[max(df for df in CRITICAL if df < n)]
    half = critical * values.std(ddof=1) / np.sqrt(n)
    lo, hi = effect - half, effect + half
    if lo > -1 and hi < 1:
        status = "equivalent"
    elif lo >= 1 or hi <= -1:
        status = "different"
    else:
        status = "inconclusive"
    return effect, [float(lo), float(hi)], status


def verdict(statuses):
    if "failed" in statuses or "different" in statuses:
        return "failed"
    return "equivalent" if statuses and all(x == "equivalent" for x in statuses) else "inconclusive"


def comparison(blocks, smoke, reset=False):
    # Each array contains [block, world, metric]. A second control and treatment
    # measure within-mode scatter without treating worlds as independent samples.
    left, repeat, right, replay = np.asarray(blocks).transpose(1, 0, 2, 3)
    delta = right - left
    effects = np.abs(delta) - np.abs(repeat-left) if reset else delta
    rows = {}
    statuses = []
    for i, (key, margin) in enumerate(MARGINS.items()):
        a, b = left[..., i], right[..., i]
        effect, ci, status = interval(effects[..., i].mean(1) / margin)
        if smoke:
            status = "inconclusive"
        statuses.append(status)
        rows[key] = [a.mean(), b.mean(), effect*margin,
                     None if ci is None else [v*margin for v in ci],
                     np.abs(repeat[..., i]-a).mean(), np.abs(replay[..., i]-b).mean(), status]
    events = {}
    for i, name in enumerate(("falls", "recovery_failures"), start=len(MARGINS)):
        a, b = left[..., i], right[..., i]
        if (a < 0).all():
            continue
        events[name] = dict(control=int(a.sum()), treatment=int(b.sum()),
                            control_repeat=int(repeat[..., i].sum()),
                            treatment_repeat=int(replay[..., i].sum()),
                            rate_delta=float((b-a).mean()))
    unsafe = int(np.any(np.asarray(blocks)[..., len(MARGINS):] > 0, axis=(1, 2, 3)).sum())
    # With zero unsafe blocks, bound both absolute risks and their difference.
    upper = 1 - .05**(1/len(blocks)) if not unsafe else None
    if unsafe:
        statuses.append("failed")
    elif upper >= EVENT_MARGIN:
        statuses.append("inconclusive")
    return dict(status=verdict(statuses), metrics=rows, events=events,
                worlds_per_run=left.shape[1], blocks=len(blocks), unsafe_blocks=unsafe,
                unsafe_block_upper95=upper)


def desired_faces(model, mode, worlds, frames):
    scratch = mujoco.MjData(model)
    programs = [standing] if mode == "stand" else warp_motion.sources(mode, worlds)
    rows = []
    for source in programs[:1] if mode == "motion" else programs:
        if mode == "stand":
            poses = np.repeat(source()[1][None], frames+1, axis=0)
        else:
            initial, _, poses = warp_motion.samples(source, mode == "motion", frames)
            poses = np.vstack((initial, poses))
        # Backward difference uses the same 50 Hz sample times as tracking.
        faces = np.array([warp_motion.cpu_face(model, scratch, q, np.zeros(model.nv))
                          for q in poses])
        faces[1:, 12:] = np.diff(faces[:, :3], axis=0) * 50
        rows.append(faces[1:])
    return np.broadcast_to(np.stack(rows, axis=1), (frames, worlds, 15))


def metrics(trace, commands, desired, mode, continuing=None):
    health = parity.health(trace, mode, continuing=continuing)
    counts = trace["saturated"]
    if (not all(health["finite"]) or any(health["overflow_bits"]) or not all(health["time_valid"])
            or (counts < 0).any() or (counts > 500).any()):
        failures = {k: sum(bool(x) != (k in ("finite", "time_valid", "recovered")) for x in v)
                    for k, v in health.items() if isinstance(v, list) and k != "saturated_ticks"}
        raise RuntimeError(f"{mode} health failure: {failures}")
    racket = np.concatenate([trace[k] for k in ("center_m", "rotation", "velocity_m_s")], -1)
    rows = []
    for i in range(racket.shape[1]):
        actual, target = racket[:, i].astype(float), desired[:, i]
        result = warp_motion.summarize(trace["qpos"][:, i].astype(float), commands[:, i],
                                       actual, target, trace["slip"][:, i],
                                       trace["saturated"][:, i], [], mode == "heterogeneous")
        result["face_velocity_rmse_m_s"] = np.sqrt(np.mean(
            np.sum((actual[:, 12:]-target[:, 12:])**2, axis=1)))
        result["left_slip_m_s"], result["right_slip_m_s"] = result["max_loaded_contact_slip_m_s"]
        recovery = health["recovered"]
        rows.append([result[key] for key in MARGINS] +
                    [health["falls"][i], -1 if recovery is None else int(not recovery[i])])
    values = np.array(rows, float)
    if not np.isfinite(values).all():
        raise RuntimeError("Nonfinite behavioural metric")
    return values


def run(gpu, start, commands, desired, mode, initial=None):
    start.restore()
    continuing = None
    if initial is not None:
        mask = torch.arange(gpu.sim.nworld, device=gpu.sim.device) % 2 == 0
        before = diagnostics.host(diagnostics.fields(gpu))
        gpu.reset(mask)
        after = diagnostics.host(diagnostics.fields(gpu))
        for key, value in after.items():
            if not np.array_equal(value[1::2], before[key][1::2]):
                raise RuntimeError(f"Immediate continuing mismatch: {key}")
            if not np.array_equal(value[::2], initial[key][::2]):
                raise RuntimeError(f"Immediate restart mismatch: {key}")
        continuing = slice(1, None, 2)
    elif mode == "control":
        continuing = slice(None)
    clock = wp.to_torch(gpu.sim.data.time)
    _, trace, checks = parity.record(gpu, clock, mode, commands, measure_slip=True)
    if not all(checks.values()):
        raise RuntimeError(f"Strict implementation checks failed: {checks}")
    return metrics(trace, commands, desired, mode, continuing)


def reset_case(gpu, commands, desired, trials):
    gpu.reset()
    fresh = diagnostics.Snapshot(gpu)
    initial = diagnostics.host(diagnostics.fields(gpu))
    gpu.tracker.reference.copy_(gpu.tracker.stand)
    baseline, _, _ = gpu.step()
    fresh.restore()
    disturbed = torch.as_tensor(commands[0], device=gpu.sim.device).clone()
    disturbed[::2, WRISTS[0]+8] = 2.
    gpu.tracker.reference.copy_(disturbed)
    count, valid, flags = gpu.step()
    if (not valid.all() or flags.any() or not (count[::2] > baseline[::2]).all()
            or not (gpu.tracker.target[::2, WRISTS[0]] == 2.).all()
            or not (gpu.qpos[::2, 7+WRISTS[0]] != gpu.qpos[1, 7+WRISTS[0]]).all()):
        raise RuntimeError("Invalid reset disturbance")
    checkpoint = diagnostics.Snapshot(gpu)
    keep, restart = [], []
    for rng in trials:
        runs = {}
        for index in rng.permutation(6):
            if index < 2:
                runs[index] = run(gpu, checkpoint, commands, desired, "control")
            elif index < 4:
                runs[index] = run(gpu, fresh, commands, desired, "stand")
            else:
                runs[index] = run(gpu, checkpoint, commands, desired, "selective", initial)
        keep.append([runs[i][1::2] for i in (0, 1, 4, 5)])
        restart.append([runs[i][::2] for i in (2, 3, 4, 5)])
    return keep, restart


@torch.no_grad()
def validate(batch, seeds, repetitions, smoke, report):
    sim = WarpPhysics(batch, court=True)
    weights = FrozenPolicy(device=sim.device)
    eager, graph = WarpController(sim, weights), WarpController(sim, weights)
    graph.tracker = eager.tracker
    eager.step()
    report["capture"] = diagnostics.capture(graph)
    if report["capture"]["changed"]:
        raise RuntimeError("Capture mutated checkpoint buffers")
    cases = report["cases"]
    trials = [np.random.default_rng([seed, i]) for seed in seeds for i in range(repetitions)]
    for mode, horizon in parity.HORIZONS.items():
        frames = 2 if smoke else horizon
        pose, refs = parity.inputs(mode, batch, frames)
        faces = desired_faces(sim.cpu_model, mode, batch, frames)
        blocks = []
        for rng in trials:
            order = rng.permutation(batch)
            eager.tracker.reset()
            sim.reset(pose[order] if mode == "heterogeneous" else pose)
            start = diagnostics.Snapshot(eager)
            commands = refs[:, order]
            desired = faces[:, order]
            runs = {}
            for index in rng.permutation(4):
                gpu = eager if index < 2 else graph
                runs[index] = run(gpu, start, commands, desired, mode)
            blocks.append([runs[i] for i in range(4)])
        cases[mode] = comparison(blocks, smoke)
    frames = 2 if smoke else 40
    commands = parity.inputs("stand", batch, frames)[1]
    commands[0, ::2, WRISTS[0]+8] = 0.
    commands[1, ::2, WRISTS[0]+8] = -.1
    commands[1, 1::2, WRISTS[0]+8] = .3
    faces = desired_faces(sim.cpu_model, "stand", batch, frames)
    for label, gpu in (("eager", eager), ("graph", graph)):
        keep, restart = reset_case(gpu, commands, faces, trials)
        cases[label+"_continuing"] = comparison(keep, smoke, reset=True)
        cases[label+"_restarted"] = comparison(restart, smoke, reset=True)
    report["status"] = verdict([case["status"] for case in cases.values()])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", nargs="+", type=int, default=[2, 16, 256])
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 23, 47])
    parser.add_argument("--repetitions", type=int, default=20)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.batches) < 2 or len(set(args.batches)) != len(args.batches):
        parser.error("Use distinct batch sizes of at least two")
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds) or args.repetitions < 1:
        parser.error("Use distinct nonnegative seeds and positive repetitions")
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output / "summary.json"
    report = dict(seeds=args.seeds, repetitions=args.repetitions, smoke=args.smoke,
                  frames={k: 2 if args.smoke else v for k, v in parity.HORIZONS.items()},
                  reset_frames=2 if args.smoke else 40, margins=MARGINS,
                  unsafe_block_margin=EVENT_MARGIN, strict_atol=parity.LIMITS,
                  effects=dict(main="graph - eager", reset="abs(selective - control) - abs(repeat - control)"),
                  columns=["control", "treatment", "effect", "ci90", "control_repeat_mae",
                           "treatment_repeat_mae", "status"], batches={})
    for batch in args.batches:
        row = dict(cases={})
        report["batches"][batch] = row
        started = time.monotonic()
        try:
            validate(batch, args.seeds, args.repetitions, args.smoke, row)
        except RuntimeError as error:
            row.update(status="failed", error=str(error))
        row["elapsed_s"] = round(time.monotonic()-started, 2)
        print(batch, row["status"], row["elapsed_s"], row.get("error", ""), flush=True)
        report["status"] = verdict([r["status"] for r in report["batches"].values()])
        report["passed"] = report["status"] == "equivalent" and len(report["batches"]) == len(args.batches)
        path.write_text(json.dumps(report, allow_nan=False, separators=(",", ":"))+"\n")
    print(path)
    if report["status"] == "failed":
        raise SystemExit(1)
    if not report["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
