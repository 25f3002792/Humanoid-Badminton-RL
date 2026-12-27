"""Matched G1 open-loop batch comparisons and isolated replay."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import warp as wp
from mujoco_warp._src.types import ContactType

from twist_baseline.controller import JOINTS
from .warp_smoke import compare

LABELS = {
    "qpos": ["x", "y", "z", "qw", "qx", "qy", "qz", *JOINTS],
    "qvel": ["vx", "vy", "vz", "wx", "wy", "wz", *JOINTS],
}


def contacts(data):
    # Match the contact filter used by MuJoCo Warp's CPU export.
    n = min(int(data.nacon.numpy()[0]), data.naconmax)
    ids = data.contact.worldid.numpy()[:n]
    active = (data.contact.type.numpy()[:n] & int(ContactType.CONSTRAINT)) != 0
    return np.bincount(ids[active], minlength=data.nworld)


class Trace:
    def __init__(self):
        self.cpu = []
        self.gpu = []
        self.commands = []
        self.checks = {}

    def start(self, sim):
        self.initial = [sim.qpos.clone(), sim.qvel.clone()]
        self.checks["shared_storage"] = all(
            getattr(sim, key).data_ptr() == getattr(sim.data, key).ptr
            for key in ("qpos", "qvel", "ctrl")
        )
        self.checks["stream_visibility"] = True

    def record(self, sim, cpu, torque, reference, actual):
        self.commands.append(torque)
        self.cpu.append(dict(**reference, contacts=np.array([d.ncon for d in cpu])))
        # The runner read Torch on its current stream before this device fence.
        wp.synchronize_device(str(sim.device))
        self.checks["stream_visibility"] &= (
            np.array_equal(actual["qpos"], sim.data.qpos.numpy())
            and np.array_equal(actual["qvel"], sim.data.qvel.numpy())
            and np.array_equal(torque, sim.data.ctrl.numpy()))
        self.gpu.append(dict(**actual, contacts=contacts(sim.data)))

    def check_reset(self, sim):
        # Perturb only the last row, then check the other rows in a fresh episode.
        sim.reset()
        sim.ctrl[-1, -1] = 2
        sim.step()
        sim.reset()
        self.checks["reset_state"] = bool(
            torch.equal(sim.qpos, self.initial[0]) and torch.equal(sim.qvel, self.initial[1])
            and not sim.ctrl.any() and not sim.overflow.any())
        sim.ctrl.copy_(torch.as_tensor(self.commands[0], device=sim.device))
        sim.step()
        self.checks["reset_first_step"] = all(
            np.array_equal(getattr(sim, key).cpu().numpy(), self.gpu[0][key])
            for key in LABELS)
        self.checks["reset_contacts"] = np.array_equal(contacts(sim.data), self.gpu[0]["contacts"])


def statistics(errors):
    peaks = errors.max(axis=(0, 2))
    median, p95, p99 = np.percentile(peaks, [50, 95, 99])
    return dict(per_world=peaks.tolist(), median=float(median), p95=float(p95),
                p99=float(p99), maximum=float(peaks.max()), worst_world=int(peaks.argmax()))


def differences(left, right):
    return {key: np.abs(np.stack([row[key] for row in left]).astype(float)
                        - np.stack([row[key] for row in right]))
            for key in LABELS}


def progression(errors, cpu, gpu, world, limits):
    result = dict(cpu_contacts=[int(row["contacts"][world]) for row in cpu],
                  warp_contacts=[int(row["contacts"][world]) for row in gpu])
    first = []
    for key, values in errors.items():
        series = values[:, world]
        crossing = np.flatnonzero(series.max(axis=1) > limits[key])
        affected = np.flatnonzero(series.max(axis=0) > limits[key])
        if crossing.size:
            first.append(int(crossing[0]) + 1)
        result[key] = dict(max_abs_by_step=series.max(axis=1).tolist(),
                           peak_component=LABELS[key][series.max(axis=0).argmax()],
                           first_step=int(crossing[0]) + 1 if crossing.size else None,
                           affected=[LABELS[key][i] for i in affected])
    result["first_significant_step"] = min(first, default=None)
    return result


def run(worlds, steps, seed, limits, commands=None):
    trace = Trace()
    summary = compare(worlds, steps, seed, commands=commands, trace=trace)
    if not all(summary["finite"].values()):
        return dict(summary=summary, checks=trace.checks), None
    errors = differences(trace.cpu, trace.gpu)
    stats = {key: statistics(values) for key, values in errors.items()}
    # Choose the largest error relative to its own significance threshold.
    worst = max(stats, key=lambda key: stats[key]["maximum"] / limits[key])
    index = stats[worst]["worst_world"]
    return dict(summary=summary, checks=trace.checks, errors=stats, worst_world=index,
                progression=progression(errors, trace.cpu, trace.gpu, index, limits)), trace


def against_singleton(batch, single, index=None):
    result = dict(initial_equal=all(torch.equal(values, base.expand_as(values))
                                    for values, base in zip(batch.initial, single.initial)))
    for backend in ("cpu", "gpu"):
        rows = getattr(batch, backend)
        if index is not None:
            rows = [{key: value[index:index+1] for key, value in row.items()} for row in rows]
        baseline = getattr(single, backend)
        delta = differences(rows, baseline)
        result[backend] = {key: values.max(axis=(1, 2)).tolist() for key, values in delta.items()}
        result[backend]["contact_mismatches"] = sum(
            int(np.count_nonzero(a["contacts"] != b["contacts"])) for a, b in zip(rows, baseline))
    return result


def diagnose(worlds, steps, seed, limits):
    report = dict(thresholds=limits, matched={}, step_origin=1, world_origin=0)
    randomized, batch = run(worlds, steps, seed, limits)
    report["randomized"] = randomized
    if batch is None:
        return report
    index = randomized["worst_world"]
    commands = np.stack(batch.commands)[:, index:index+1].copy()
    replay, single = run(1, steps, seed, limits, commands)
    report["matched"]["1"] = replay
    if single is None:
        return report
    replay_delta = against_singleton(batch, single, index)
    report["replay"] = dict(source_world=index, batch_minus_single_abs=replay_delta)
    deltas = [replay_delta]
    # Use the worst trajectory for both homogeneous and heterogeneous comparisons.
    del batch
    for count in sorted({2, worlds} - {1}):
        shared = np.broadcast_to(commands, (steps, count, commands.shape[-1])).copy()
        case, trace = run(count, steps, seed, limits, shared)
        report["matched"][str(count)] = case
        if trace is None:
            return report
        case["batch_minus_single_abs"] = against_singleton(trace, single)
        deltas.append(case["batch_minus_single_abs"])
        del trace
    report["same_initial_state"] = all(delta["initial_equal"] for delta in deltas)
    report["batch_effect_above_threshold"] = {
        backend: any(max(delta[backend][key]) > limits[key] for delta in deltas for key in limits)
        for backend in ("cpu", "gpu")
    }
    report["significant_in_isolation"] = replay["progression"]["first_significant_step"] is not None
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worlds", type=int, default=2)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--qpos-limit", type=float, default=1e-4)
    parser.add_argument("--qvel-limit", type=float, default=1e-3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    limits = dict(qpos=args.qpos_limit, qvel=args.qvel_limit)
    if any(not np.isfinite(v) or v <= 0 for v in limits.values()):
        parser.error("Expected positive finite thresholds")
    args.output.mkdir(parents=True, exist_ok=False)
    with torch.cuda.stream(torch.cuda.Stream()):
        report = diagnose(args.worlds, args.steps, args.seed, limits)
    path = args.output / "diagnostics.json"
    path.write_text(json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n")
    print(path)
    if not report.get("same_initial_state"):
        raise SystemExit(1)
    for case in [report["randomized"], *report["matched"].values()]:
        summary = case["summary"]
        if (not all(summary["finite"].values()) or summary["overflow_worlds"]
                or summary["cpu_warnings"] or not all(case["checks"].values())):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
