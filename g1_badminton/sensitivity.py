"""Compare measured face states at nominal time and a common forward crossing."""
import argparse
import csv
from pathlib import Path

import numpy as np

from .planner import crossing_time
from .reference import BOUNDS


def sample(trace, t):
    def interp(values):
        return np.array([np.interp(t, trace["time"], v) for v in values.T])

    center = interp(trace["face_center"])
    normal = interp(trace["face_rotation"][:, :, 2])
    return center, normal/np.linalg.norm(normal), np.linalg.norm(interp(trace["face_twist"][:, :3]))


def differences(trace, base):
    for mode in ("time", "plane"):
        def at(data):
            return 2.60 if mode == "time" else crossing_time(data["time"], data["face_center"])
        t = at(trace)
        p, n, v = sample(trace, t)
        p0, n0, v0 = sample(base, at(base))
        yield dict(mode=mode, t_s=t, x=p[0], y=p[1], z=p[2], nx=n[0], ny=n[1], nz=n[2],
                   speed_m_s=v, delta_t_ms=1000*(t-at(base)), dx_mm=1000*(p-p0)[0],
                   dy_mm=1000*(p-p0)[1], dz_mm=1000*(p-p0)[2], delta_speed_m_s=v-v0,
                   normal_change_deg=np.degrees(np.arccos(np.clip(n@n0, -1, 1))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", type=Path, default=Path("runs/phase4a/sweep"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    rows = []
    with np.load(args.sweep/"default/actual.npz") as base:
        for key, ends in BOUNDS.items():
            for side, value in zip(("low", "high"), ends):
                with np.load(args.sweep/f"{key}-{side}"/"actual.npz") as trace:
                    rows.extend(dict(action=key, value=value, **r) for r in differences(trace, base))
    with args.output.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
