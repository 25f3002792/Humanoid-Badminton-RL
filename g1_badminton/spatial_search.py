"""Matched-budget offline search for stationary spatial forehands."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
from tempfile import TemporaryDirectory

from . import clone_benchmark as benchmark
import numpy as np

from twist_baseline.controller import CHECKPOINT_SHA256
from .demonstrations import digest, encode
from .experiment import run
from .planner import Motion, branch_time, crossing_time, forecast
from .reachability import ARRIVAL, checkpoint, latin, launch, measurements
from .reference import BOUNDS, Forehand
from .sensitivity import sample
from .spatial import LIMITS, SpatialForehand


def design(seed, feeds, budget):
    """Matched base actions and identical releases, independent of rollout outcomes."""
    states = latin(np.random.default_rng([seed, 407]), feeds, ARRIVAL)
    for i, state in enumerate(states):
        state[-1] = round(state[-1], 3)
        feed = launch(state)
        branch = branch_time(feed.release)
        rng = np.random.default_rng([seed, 408, i])
        actions = [Forehand(), *(Forehand(*v) for v in latin(rng, budget-1, BOUNDS))]
        # A release-only heuristic aims toward the forecast at the nominal stroke.
        path = forecast(feed)
        target = np.array([np.interp(2.60, path[:,0], path[:,k]) for k in (2,3)])
        direction = (target - [-.774, .862])/LIMITS
        direction /= max(1., np.abs(direction).sum())
        for attempt, action in enumerate(actions):
            if not attempt:
                offset = np.zeros(2)
            elif attempt == 1:
                offset = direction
            else:
                offset = rng.uniform(-1., 1., 2)
                offset /= max(1., np.abs(offset).sum())
            for method in ("original", "expanded"):
                dy, dz = LIMITS*offset if method == "expanded" else (0., 0.)
                target_action = SpatialForehand(action, dy, dz) if method == "expanded" else action
                spec = dict(feed_id=f"spatial-{i:05}", method=method, attempt=attempt,
                            **dict(zip(ARRIVAL, state)), release_s=feed.release, branch_s=branch,
                            **vars(action), lateral_m=dy, vertical_m=dz)
                yield spec, (feed, Motion(branch, target_action))


def simulate(job):
    feed, motion, output = job
    with TemporaryDirectory(dir=output) as tmp:
        path = Path(tmp)/"episode"
        result = run(path, "contact", weights=benchmark.weights, swing_reference=motion, feed=feed)
        row = measurements(result)
        with np.load(path/"actual.npz") as a, np.load(path/"reference.npz") as ref:
            window = (a["time"]>=2.3) & (a["time"]<=2.9)
            error = a["face_center"][window]-ref["face_center"][window]
            row.update(stroke_slip_m_s=float(a["sole_slip"][window].max()) if window.any() else None,
                       both_supported=bool(window.sum()==31 and a["foot_loaded"][window].all()),
                       stroke_rmse_m=float(np.sqrt(np.mean(np.sum(error**2,axis=1)))) if window.any() else None,
                       tilt_deg=result["max_tilt_deg"], joint_rmse_rad=result["mean_joint_rmse_rad"],
                       face_rmse_m=result["face_center_rmse_m"], normal_error_deg=result["mean_face_normal_error_deg"],
                       peak_speed_m_s=result["peak_face_speed_m_s"])
            try:
                t = crossing_time(a["time"], a["face_center"])
            except ValueError:
                t = None
            row.update(crossing_s=t, crossing_y=None, crossing_z=None, crossing_speed_m_s=None)
            if t is not None:
                center, _, speed = sample(a, t)
                row.update(crossing_y=center[1], crossing_z=center[2], crossing_speed_m_s=speed)
    return row


def execute(args):
    config = dict(version=1, trials=2*args.feeds*args.budget, seed=args.seed, feeds=args.feeds,
                  budget=args.budget, offsets_m=LIMITS.tolist(), checkpoint=CHECKPOINT_SHA256,
                  grip_deg=96, bounds={k:list(v) for k,v in BOUNDS.items()})
    saved = checkpoint(args.output, config, args.resume)
    rows, pending = [], []
    for spec, (feed, motion) in design(args.seed, args.feeds, args.budget):
        if len(rows) < len(saved):
            record = saved[len(rows)]
            row = record["row"]
            if digest(encode(row).encode()) != record["sha256"] or any(row[k]!=v for k,v in spec.items()):
                raise ValueError("Inconsistent checkpoint")
            rows.append(row)
        else:
            pending.append((spec, (feed, motion, args.output)))
    if pending:
        with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn"),
                                 initializer=benchmark.setup_worker, initargs=("cpu",)) as pool, \
                (args.output/"progress.jsonl").open("a") as stream:
            for (spec, _), result in zip(pending, pool.map(simulate, (job for _,job in pending)), strict=True):
                row = dict(**spec, **result)
                stream.write(encode(dict(row=row, sha256=digest(encode(row).encode())))+"\n")
                stream.flush()
                rows.append(row)
    from .spatial_report import report
    report(args.output, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=48)
    parser.add_argument("--feeds", type=int, default=9)
    parser.add_argument("--budget", type=int, default=3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.feeds<1 or args.budget<2 or args.workers<1 or args.seed<0:
        parser.error("Use positive counts, budget >= 2 and nonnegative seed")
    execute(args)


if __name__ == "__main__":
    main()
