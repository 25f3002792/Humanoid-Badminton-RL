"""Dry causal ablations of coordinated and arm-only face corrections."""
import argparse
import csv
from pathlib import Path

import numpy as np

from twist_baseline.controller import FrozenPolicy
from .experiment import run
from .planner import BRANCHES, Motion, NOMINAL
from .sensitivity import differences
from .reachability import recovered
from .spatial import LIMITS, corrected, mapping


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=False)
    weights = FrozenPolicy()
    run(output/"nominal", "swing", weights=weights)
    y, z = LIMITS
    with np.load(output/"nominal/actual.npz") as base, (output/"probe.csv").open("w") as stream:
        writer = None
        for branch in BRANCHES:
            for coordinated, dy, dz in [(False,-y,0), (False,y,0), (True,-y,0), (True,y,0),
                                        (True,0,-z), (True,0,z), (True,y,z), (True,-y,-z)]:
                # Include the original box corners for the recovery ablation only.
                delta = mapping(coordinated) @ [dy, dz]
                def probe(t):
                    return corrected(NOMINAL, t, *NOMINAL(t), delta)
                motion = Motion(branch, probe)
                path = output/f"{branch}-{coordinated}-{dy}-{dz}"
                result = run(path, "swing", weights=weights, swing_reference=motion)
                with np.load(path/"actual.npz") as data:
                    for entry in differences(data, base):
                        row = dict(branch=branch, coordinated=coordinated, lateral_m=dy, vertical_m=dz,
                                   **entry, recovered=recovered(result), recovery_xy_m=result["recovery_xy_excursion_m"],
                                   tilt=result["max_tilt_deg"], saturation=result["saturation_fraction"])
                        if writer is None:
                            writer = csv.DictWriter(stream, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                        stream.flush()


if __name__ == "__main__":
    main()
