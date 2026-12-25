"""Headless Phase 4A dry swings at nominal, single-axis endpoints and all corners."""
import argparse
import csv
from itertools import product
from pathlib import Path

from twist_baseline.controller import FrozenPolicy
from .experiment import run
from .reference import BOUNDS, Forehand


def cases():
    yield "default", Forehand()
    for name, endpoints in BOUNDS.items():
        for side, value in zip(("low", "high"), endpoints):
            yield f"{name}-{side}", Forehand(**{name: value})
    for i, values in enumerate(product(*BOUNDS.values())):
        yield f"corner-{i:02}", Forehand(**dict(zip(BOUNDS, values)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=False)
    weights = FrozenPolicy()
    metrics = ("peak_face_speed_m_s", "face_center_rmse_m", "mean_joint_rmse_rad",
               "mean_face_normal_error_deg", "max_tilt_deg", "saturation_fraction",
               "min_pelvis_m", "fall", "warnings", "recovery_max_tilt_deg",
               "recovery_min_height_m", "recovery_xy_excursion_m")
    with (output/"summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["case", *vars(Forehand()), *metrics])
        writer.writeheader()
        for name, swing in cases():
            result = run(output/name, "swing", weights=weights, **vars(swing))
            writer.writerow({"case": name, **vars(swing), **{k: result.get(k) for k in metrics}})
            stream.flush()


if __name__ == "__main__":
    main()
