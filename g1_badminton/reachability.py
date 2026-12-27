"""Seeded, paired stationary forehand trials. Run with python -m g1_badminton.reachability."""
import argparse
import json
from pathlib import Path
import time

import mujoco
import numpy as np
import torch

from badminton_humanoid.physics import flight_step
from twist_baseline.controller import FrozenPolicy
from .experiment import run
from .reachability_report import report
from .reference import BOUNDS, Forehand
from .shuttle import Feed

# Uninterrupted incoming state at the fixed x-plane, in world coordinates.
X_PLANE = -1.894
ARRIVAL = dict(y_m=(-.924, -.624), z_m=(.73, 1.00), vx_m_s=(-2.3, -1.3),
               vy_m_s=(-.35, .35), vz_m_s=(-1.45, -.55), arrival_s=(2.48, 2.72))
SPLITS = ("exploration", "validation", "test")
METHODS = ("fixed", "random", "latin", "focused")


def latin(rng, n, bounds):
    """One independent permutation of equal-width strata per dimension."""
    return np.column_stack([
        lo + (hi-lo)*(rng.permutation(n) + rng.random(n))/n for lo, hi in bounds.values()
    ])


def launch(state):
    y, z, vx, vy, vz, arrival = state
    p, v = np.array([X_PLANE, y, z]), np.array([vx, vy, vz])
    for _ in range(250):
        p, v = flight_step(p, v, -.001)
    return Feed(round(arrival-.25, 3), tuple(p), tuple(v))


def design(seed, trials):
    if trials < 12 or trials % 4 or seed < 0:
        raise ValueError("Use a nonnegative seed and a multiple of four trials (minimum 12)")
    total = trials//4
    holdout = round(total*.2)
    sizes = (total-2*holdout, holdout, holdout)
    for index, (split, n) in enumerate(zip(SPLITS, sizes)):
        # Feed streams never consume swing RNG or depend on trial outcomes.
        feeds, actions, random, focus = [
            np.random.default_rng([seed, index, stream]) for stream in range(4)
        ]
        states = latin(feeds, n, ARRIVAL)
        states[:, -1] = states[:, -1].round(3)
        for i, (state, action) in enumerate(zip(states, latin(actions, n, BOUNDS))):
            feed = launch(state)
            info = dict(split=split, feed_id=f"{split}-{i:04}", x_m=X_PLANE,
                        **dict(zip(ARRIVAL, state)), release_s=feed.release)
            info.update(zip(("launch_x", "launch_y", "launch_z"), feed.position))
            info.update(zip(("launch_vx", "launch_vy", "launch_vz"), feed.velocity))
            lo, hi = np.array(list(BOUNDS.values())).T
            yield (info, feed, Forehand(*random.uniform(lo, hi)), Forehand(*action),
                   focus.uniform(-1, 1, len(BOUNDS)))


def quality(row):
    """Rank safe returns first, then hits and near misses."""
    return (not row["recovered"], not row["legal_return"], not row["contact"],
            row["min_miss_m"] if row["min_miss_m"] is not None else np.inf,
            row["landing_error_m"] if row["landing_error_m"] is not None else np.inf)


def focused(info, history, jitter):
    exploration = [r for r in history if r["split"] == "exploration"]
    if info["split"] == "exploration":
        # Local refinement of this feed's first three trials.
        best = min((r for r in exploration if r["feed_id"] == info["feed_id"]), key=quality)
        lo, hi = np.array(list(BOUNDS.values())).T
        center = np.array([best[k] for k in BOUNDS])
        return Forehand(*np.clip(center + .12*(hi-lo)*jitter, lo, hi))

    # Transfer one observed action. No evaluation outcomes participate in selection.
    def distance(row):
        return sum(((row[k]-info[k])/(hi-lo))**2 for k, (lo, hi) in ARRIVAL.items())

    neighbors = sorted(exploration, key=distance)[:12]  # four trials per exploration feed
    best = min(neighbors, key=lambda r: (quality(r)[:3], distance(r), quality(r)[3:]))
    return Forehand(**{k: best[k] for k in BOUNDS})


def recovered(result):
    return bool(not result["fall"] and not result["warnings"] and result["seconds"] >= 6
                and result["recovery_min_height_m"] >= .77
                and result["recovery_max_tilt_deg"] <= 5
                and result["recovery_xy_excursion_m"] <= .005)


def measurements(result):
    hit, net, landing = (result[k] or {} for k in ("hit", "net", "landing"))
    x, y = landing.get("point", (None, None))[:2]
    nx, ny, nz = hit.get("normal", (None,)*3)
    return dict(
        min_miss_m=result["min_miss_m"], contact=bool(hit), contact_s=hit.get("time"),
        racket_speed_m_s=hit.get("center_speed_m_s"),
        surface_speed_m_s=float(np.linalg.norm(hit["surface"])) if hit else None,
        normal_x=nx, normal_y=ny, normal_z=nz, net_clear=net.get("clear", False),
        clearance_m=net.get("clearance_m"), legal_landing=landing.get("region") == "opponent",
        legal_return=result["legal_return"], landing_x_m=x, landing_y_m=y,
        landing_error_m=float(np.hypot(x-2, y)) if landing else None,
        fall=result["fall"], recovered=recovered(result), warnings=" ".join(result["warnings"]),
        saturation_fraction=result["saturation_fraction"],
        recovery_min_height_m=result.get("recovery_min_height_m"),
        recovery_max_tilt_deg=result.get("recovery_max_tilt_deg"),
        recovery_xy_excursion_m=result.get("recovery_xy_excursion_m"))


def checkpoint_rows(output, config, resume):
    """Stream committed trials so large collections can bound host memory."""
    manifest = output/"config.json"
    path = output/"progress.jsonl"
    if not resume:
        output.mkdir(parents=True, exist_ok=False)
        manifest.write_text(json.dumps(config, indent=2)+"\n")
        path.touch()
    elif json.loads(manifest.read_text()) != config:
        raise ValueError("Resume requires the original seed, trial count, design and versions")
    # A newline commits one complete trial. Discard only a torn final write.
    with path.open("rb+") as stream:
        for index, line in enumerate(iter(stream.readline, b"")):
            if not line.endswith(b"\n"):
                stream.truncate(stream.tell()-len(line))
                break
            if index >= config["trials"]:
                raise ValueError("Checkpoint exceeds trial count")
            yield json.loads(line)


def checkpoint(output, config, resume):
    return list(checkpoint_rows(output, config, resume))


def execute(output, trials, seed, resume=False):
    jobs = list(design(seed, trials))
    config = dict(version=1, trials=trials, seed=seed, grip_deg=96, plane_x_m=X_PLANE,
                  arrival={k: list(v) for k, v in ARRIVAL.items()},
                  swing={k: list(v) for k, v in BOUNDS.items()},
                  numpy=np.__version__, mujoco=mujoco.__version__, torch=torch.__version__)
    saved = checkpoint(output, config, resume)
    history = []
    weights = None
    with (output/"progress.jsonl").open("a") as stream:
        for info, feed, random, action, jitter in jobs:
            for method, swing in zip(METHODS, (Forehand(), random, action, None), strict=True):
                if swing is None:
                    swing = focused(info, history, jitter)
                trial = dict(trial=len(history), **info, method=method, **vars(swing))
                if len(history) < len(saved):
                    row = saved[len(history)]
                    if any(row[k] != v for k, v in trial.items()):
                        raise ValueError(f"Checkpoint design mismatch at trial {len(history)}")
                else:
                    if weights is None:
                        weights = FrozenPolicy()
                    start = time.perf_counter()
                    result = run(None, "contact", weights=weights, feed=feed, **vars(swing))
                    row = dict(**trial, **measurements(result), elapsed_s=time.perf_counter()-start)
                    stream.write(json.dumps(row, allow_nan=False, separators=(",", ":"))+"\n")
                    stream.flush()
                history.append(row)
    return report(output, history, ARRIVAL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    start = time.perf_counter()
    summary = execute(args.output, args.trials, args.seed, args.resume)
    print(f"{args.trials} trials total, {summary['trials_per_second']:.3f} trials/s "
          f"(simulation), this invocation {time.perf_counter()-start:.1f} s")


if __name__ == "__main__":
    main()
