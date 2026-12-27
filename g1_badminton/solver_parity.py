"""Compare CPU PGS and Newton on fixed TWIST court episodes."""
import argparse
import json
from pathlib import Path
import random

import mujoco
import numpy as np
import torch

from twist_baseline.controller import FrozenPolicy
from .demo import contact_feed
from .experiment import run
from .reachability import recovered

METRICS = (
    "seconds", "min_pelvis_m", "max_tilt_deg", "mean_joint_rmse_rad",
    "root_height_rmse_m", "saturation_fraction", "face_center_rmse_m",
    "mean_face_normal_error_deg", "peak_face_speed_m_s", "recovery_min_height_m",
    "recovery_max_tilt_deg", "recovery_xy_excursion_m", "contact_s",
)


def measure(mode, solver, weights, seed, smoke):
    random.seed(seed)
    np.random.seed(seed)
    torch.random.default_generator.manual_seed(seed)
    feed = contact_feed("nominal") if mode == "contact" else None
    result = run(None, mode, weights=weights, solver=solver, feed=feed,
                 seconds=.04 if smoke else None)
    # Wall times depend on scheduling and JIT warmup order.
    del result["control_mean_ms"], result["control_p95_ms"]
    if mode in ("swing", "contact"):
        result["recovered"] = None if smoke else recovered(result)
    if feed:
        result["contact_s"] = result["hit"]["time"] if result["hit"] else None
        if smoke:
            result["legal_return"] = None
    return result


def compare(output, *, seed=0, smoke=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    weights = FrozenPolicy()
    cases = {}
    for mode in ("stand", "motion", "swing", "contact"):
        pgs = measure(mode, "PGS", weights, seed, smoke)
        newton = measure(mode, "Newton", weights, seed, smoke)
        delta = {
            key: newton[key] - pgs[key]
            for key in METRICS
            if pgs.get(key) is not None and newton.get(key) is not None
        }
        cases[mode] = {"PGS": pgs, "Newton": newton, "newton_minus_pgs": delta}
    report = dict(seed=seed, smoke=smoke, mujoco=mujoco.__version__, device="cpu", cases=cases)
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Fresh output directory")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smoke", action="store_true", help="Two control frames per episode")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output directory")
    if not 0 <= args.seed < 2**32:
        parser.error("Seed must be an unsigned 32-bit integer")
    compare(args.output, seed=args.seed, smoke=args.smoke)
    print(args.output / "summary.json")


if __name__ == "__main__":
    main()
