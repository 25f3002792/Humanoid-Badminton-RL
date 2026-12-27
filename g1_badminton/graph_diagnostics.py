"""Phase 5C.3C.6C.1A. Localize eager and CUDA graph drift without changing physics."""
import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np
import torch
import warp as wp

from twist_baseline.controller import FrozenPolicy
from .graph_parity import LIMITS, inputs, state
from .warp_controller import WarpController
from .warp_physics import WarpPhysics

MODES = ("stand", "swing", "motion", "heterogeneous")
PAIRS = {"eager/eager": (0, 1), "graph/graph": (2, 3), "eager/graph": (0, 2)}
TICKS = 20


def buffers(data, prefix=""):
    for field in dataclasses.fields(data):
        value = getattr(data, field.name)
        name = prefix + field.name
        if isinstance(value, wp.array) and value.size:
            yield name, wp.to_torch(value)
        elif dataclasses.is_dataclass(value):
            yield from buffers(value, name + ".")


class Snapshot:
    """Restore in place so graph pointers, including solver scratch, remain valid."""

    def __init__(self, gpu):
        self.live = dict(buffers(gpu.sim.data))
        for name in ("reference", "history", "last_action", "target"):
            self.live["tracker." + name] = getattr(gpu.tracker, name)
        self.saved = {k: v.cpu().clone() for k, v in self.live.items()}

    def changed(self):
        return [k for k, v in self.live.items()
                if not torch.equal(v.cpu().view(torch.uint8), self.saved[k].view(torch.uint8))]

    def restore(self):
        for k, v in self.live.items():
            v.copy_(self.saved[k])
        changed = self.changed()
        if changed:
            raise RuntimeError(f"State restore failed for {changed}")


def capture(gpu):
    torch.cuda.synchronize()
    before = Snapshot(gpu)
    gpu.capture_physics()
    changed = before.changed()
    before.restore()
    return dict(buffers_checked=len(before.live), changed=changed)


def fields(gpu):
    data = gpu.sim.data
    views = state(gpu, wp.to_torch(data.time))
    for key in ("qacc", "qacc_warmstart", "solver_niter", "nefc"):
        views[key] = wp.to_torch(getattr(data, key))
    return views


def contact_views(data):
    return dict(nacon=wp.to_torch(data.nacon), world=wp.to_torch(data.contact.worldid),
                geom=wp.to_torch(data.contact.geom), pos=wp.to_torch(data.contact.pos),
                dist=wp.to_torch(data.contact.dist), address=wp.to_torch(data.contact.efc_address))


def contacts(raw, worlds):
    # Ignore unused slots and interleaving between worlds. Retain within-world order.
    n = int(raw["nacon"][0])
    world = raw["world"][:n]
    counts = np.bincount(world, minlength=worlds)
    order = np.argsort(world, kind="stable")
    geom, pos, dist = (raw[k][:n] for k in ("geom", "pos", "dist"))
    canonical = np.lexsort((dist, *pos.T[::-1], *geom.T[::-1], world))
    slot = np.arange(n) - np.repeat(counts.cumsum() - counts, counts)
    result = {"contact_count": counts}
    for key, value, indices in (
        ("contact_order", geom, order), ("constraint_address", raw["address"][:n, 0], order),
        ("contact_geom", geom, canonical), ("contact_pos", pos, canonical),
        ("contact_dist", dist, canonical),
    ):
        rows = np.zeros((worlds, counts.max(), *value.shape[1:]), value.dtype)
        rows[world[indices], slot] = value[indices]
        result[key] = rows.reshape(worlds, -1)
    return result


def host(views):
    return {k: v.cpu().numpy().copy() for k, v in views.items()}


def frame(gpu):
    result = host(fields(gpu))
    result.update(contacts(host(contact_views(gpu.sim.data)), gpu.sim.nworld))
    center, rotation, velocity = np.split(gpu.sim.racket().cpu().numpy(), (3, 12), axis=1)
    result.update(center_m=center, rotation=rotation, velocity_m_s=velocity)
    return result


class TickController(WarpController):
    """Insert read-only copies after each advance, including inside the diagnostic graph."""

    def __init__(self, sim, weights):
        super().__init__(sim, weights)
        views = fields(self)
        self.sources = {k: views[k] for k in (
            "qpos", "qvel", "torque", "qacc", "qacc_warmstart", "solver_niter",
            "nefc", "sensors", "time", "overflow")}
        self.sources.update(contact_views(sim.data))
        self.trace = {k: v.new_empty((TICKS, *v.shape)) for k, v in self.sources.items()}

    def _substeps(self, target, advance, profile=None, finite=None):
        ticks = iter(range(TICKS))

        def record(torque):
            advance(torque)
            tick = next(ticks)
            for key, value in self.sources.items():
                self.trace[key][tick].copy_(value)

        return super()._substeps(target, record, profile, finite)

    def samples(self):
        raw = host(self.trace)
        for tick in range(TICKS):
            sample = {k: raw[k][tick] for k in self.sources}
            contact = {k: sample.pop(k) for k in contact_views(self.sim.data)}
            sample.update(contacts(contact, self.sim.nworld))
            yield sample


def compare(left, right, rows=slice(None), ticks=1, offset=0):
    """Absolute component maxima per sample and world. Times are one-based."""
    result = {}
    for key in left[0]:
        errors = []
        detail = None
        for a, b in zip(left, right, strict=True):
            x, y = a[key][rows], b[key][rows]
            x, y = x.reshape(len(x), -1), y.reshape(len(y), -1)
            if x.shape != y.shape:
                width = max(x.shape[1], y.shape[1])
                x, y = (np.pad(v, ((0, 0), (0, width-v.shape[1]))) for v in (x, y))
            delta = np.abs(x.astype(float) - y.astype(float))
            delta[~np.isfinite(delta)] = np.inf
            if detail is None and delta.any():
                row, component = np.unravel_index((delta > 0).argmax(), delta.shape)
                values = (x[row, component], y[row, component])
                detail = dict(component=int(component), values=[
                    float(v) if np.isfinite(v) else None for v in values])
            errors.append(delta.max(axis=1, initial=0))
        error = np.stack(errors)
        worlds = np.arange(len(left[0][key]))[rows]

        def location(index):
            step, world = np.unravel_index(index, error.shape)
            return [int(offset + step//ticks + 1), int(step % ticks + 1 if ticks > 1 else TICKS),
                    int(worlds[world])]

        def first(limit):
            mask = error > limit
            return location(mask.argmax()) if mask.any() else None

        if error.any():
            finite = error[np.isfinite(error)]
            entry = dict(first=first(0), detail=detail, peak=location(error.argmax()),
                         changed=int(np.count_nonzero(error)), nonfinite=int(error.size-finite.size))
            if finite.size:
                entry["p50_p95_max"] = np.percentile(finite, [50, 95, 100]).tolist()
            if key in LIMITS:
                entry["first_over_limit"] = first(LIMITS[key])
            if ticks > 1:
                step, world = np.unravel_index((error > 0).argmax(), error.shape)
                entry["adjacent_tick_max"] = [
                    float(row) if np.isfinite(row) else None
                    for row in error[max(0, step-1):step+2, world]]
            result[key] = entry
    first = min((v["first"] for v in result.values()), default=None)
    return dict(exact=not result, first=first, fields=result)


def pairs(runs, **kwargs):
    return {name: compare(runs[a], runs[b], **kwargs) for name, (a, b) in PAIRS.items()}


def rollout(gpu, commands, targets=None, trace=False):
    frames, samples = [], []
    for i, command in enumerate(commands):
        gpu.tracker.reference.copy_(command)
        if targets is None:
            gpu.step()
        else:
            gpu.tracker.target.copy_(targets[i])
            if gpu._graph is None:
                gpu._substeps(gpu.tracker.target, gpu.sim.step)
            else:
                gpu._graph.replay()
        frames.append(frame(gpu))
        if trace:
            samples.extend(gpu.samples())
    return frames, samples


def experiment(eager, graph, start, commands, targets=None, trace=False):
    runs, ticks = [], []
    for gpu in (eager, eager, graph, graph):
        start.restore()
        frames, samples = rollout(gpu, commands, targets, trace)
        runs.append(frames)
        ticks.append(samples)
    report = dict(frames=pairs(runs))
    if trace:
        report["ticks"] = pairs(ticks, ticks=TICKS)
    return report, runs[0]


def reset_probe(gpu, commands):
    mask = torch.arange(gpu.sim.nworld, device=gpu.sim.device) % 2 == 0
    gpu.reset()
    fresh = Snapshot(gpu)
    initial = frame(gpu)
    clean = commands.clone()
    clean[:, ::2] = gpu.tracker.stand
    uninterrupted = rollout(gpu, clean)[0]
    fresh.restore()
    restart = rollout(gpu, commands[1:])[0]
    fresh.restore()
    disturbed = rollout(gpu, commands[:1])[0]
    checkpoint = Snapshot(gpu)
    before = frame(gpu)
    control = rollout(gpu, commands[1:])[0]
    checkpoint.restore()
    repeat = rollout(gpu, commands[1:])[0]
    checkpoint.restore()
    gpu.reset(mask)
    after = frame(gpu)
    selective = rollout(gpu, commands[1:])[0]
    keep, reset = slice(1, None, 2), slice(None, None, 2)
    return dict(neighbor_disturbance=compare(uninterrupted, disturbed + control, keep),
                continuing_immediate=compare([before], [after], keep),
                restarted_immediate=compare([initial], [after], reset),
                continuing_control_repeat=compare(control, repeat, keep),
                continuing_vs_control=compare(control, selective, keep),
                restarted_vs_fresh=compare(restart, selective, reset))


@torch.no_grad()
def diagnose(batch, smoke):
    sim = WarpPhysics(batch, court=True)
    weights = FrozenPolicy(device=sim.device)
    eager, graph = WarpController(sim, weights), WarpController(sim, weights)
    tick_eager, tick_graph = TickController(sim, weights), TickController(sim, weights)
    # All four paths must use the same checkpointed storage, including graph inputs.
    for controller in (graph, tick_eager, tick_graph):
        controller.tracker = eager.tracker
    frames = 2 if smoke else 40
    probe = torch.as_tensor(inputs("stand", batch, 3)[1], device=sim.device)
    probe[:, ::2, 27] = torch.tensor([2., 0., -.1], device=sim.device)[:, None]
    probe[2, 1::2, 27] = .3
    eager.step()
    report = dict(batch=batch, frames=frames, atol=LIMITS, capture=capture(graph),
                  location=["frame", "tick", "world_zero_based"], cases={})
    tick_eager.step()
    report["signals"] = list(frame(eager))
    report["tick_signals"] = list(next(tick_eager.samples()))
    report["tick_capture"] = capture(tick_graph)
    report["restore"] = "All simulator and tracker buffers verified bytewise before each paired run"
    report["fixed_target_source"] = "First production eager run, PD recomputed every tick"
    for mode in MODES:
        pose, refs = inputs(mode, batch, frames)
        commands = torch.as_tensor(refs, device=sim.device)
        eager.tracker.reset()
        sim.reset(pose)
        start = Snapshot(eager)
        closed, baseline = experiment(eager, graph, start, commands)
        targets = torch.as_tensor(np.stack([row["target"] for row in baseline]), device=sim.device)
        traced, replay = experiment(tick_eager, tick_graph, start, commands, trace=True)
        fixed, _ = experiment(tick_eager, tick_graph, start, commands, targets, trace=True)
        report["cases"][mode] = dict(production=closed, traced=traced, fixed_target=fixed,
                                     eager_trace_vs_production=compare(baseline, replay))
    report["reset"] = {"eager": reset_probe(eager, probe), "graph": reset_probe(graph, probe)}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", required=True, type=int)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.batch < 2:
        parser.error("Selective reset requires at least two worlds")
    args.output.mkdir(parents=True, exist_ok=False)
    report = diagnose(args.batch, args.smoke)
    path = args.output / "summary.json"
    path.write_text(json.dumps(report, allow_nan=False, separators=(",", ":")) + "\n")
    print(path)


if __name__ == "__main__":
    main()
