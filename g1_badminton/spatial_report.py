"""Summarize paired spatial searches at equal simulation budgets."""
import csv
import json

import numpy as np

from .generalization_report import heatmaps, paired
from .reachability import quality

METHODS = ("original", "expanded")


def usable(row):
    return row["recovered"] and row["both_supported"]


def summarize(rows):
    winners, summary, solved = [], {}, {}
    for method in METHODS:
        trials = [r for r in rows if r["method"] == method]
        groups = {}
        for row in trials:
            groups.setdefault(row["feed_id"], []).append(row)
        best = [min(group, key=lambda r: (not usable(r), quality(r))) for group in groups.values()]
        winners.extend(best)
        solved[method] = {r["feed_id"] for r in best if usable(r) and r["legal_return"]}
        outside = {r["feed_id"] for r in best if abs(r["y_m"]+.774)>.10}
        summary[method] = dict(
            trials=len(trials), feeds=len(best), contacts=sum(r["contact"] for r in trials),
            legal_returns=sum(r["legal_return"] for r in trials),
            contact_feeds=sum(any(r["contact"] for r in g) for g in groups.values()),
            legal_feeds=sum(any(r["legal_return"] for r in g) for g in groups.values()),
            supported_recovered_legal_feeds=len(solved[method]), outside_feeds=len(outside),
            outside_solved=len(outside & solved[method]), falls=sum(r["fall"] for r in trials),
            recovered=sum(r["recovered"] for r in trials), supported=sum(r["both_supported"] for r in trials),
            warnings=sum(bool(r["warnings"]) for r in trials))
        for key in ("stroke_slip_m_s", "stroke_rmse_m", "joint_rmse_rad", "normal_error_deg",
                    "saturation_fraction", "recovery_xy_excursion_m", "crossing_y", "crossing_z"):
            values = [r[key] for r in trials if r[key] is not None]
            if values:
                summary[method][key] = dict(mean=float(np.mean(values)), low=min(values), high=max(values))
    summary["expanded_vs_original"] = paired(solved["expanded"], solved["original"], len(best))
    original = {(r["feed_id"],r["attempt"]):r for r in rows if r["method"]=="original"}
    for axis in ("y", "z"):
        field = "crossing_"+axis
        shifts = []
        for r in rows:
            if r["method"] == "expanded":
                base = original[r["feed_id"],r["attempt"]]
                if r[field] is not None and base[field] is not None:
                    shifts.append(abs(r[field]-base[field]))
        summary["expanded_vs_original"][f"max_abs_{axis}_shift_m"] = max(shifts, default=None)
    return summary, winners


def coverage(output, rows):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig = Figure(figsize=(10, 4.5), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2, sharex=True, sharey=True)
    maps = []
    for method in METHODS:
        points = [r for r in rows if r["method"]==method and r["crossing_s"] is not None]
        grid, y, z = np.histogram2d([r["crossing_y"] for r in points], [r["crossing_z"] for r in points],
                                    bins=(16, 20), range=((-0.934,-.614),(.66,1.06)))
        maps.append(grid.T)
    for ax, method, grid in zip(axes, METHODS, maps):
        mesh = ax.pcolormesh(y, z, grid, vmin=0, vmax=max(1,np.max(maps)), cmap="viridis")
        ax.set_title(method.title())
        ax.set_xlabel("Actual lateral y (m)")
    axes[0].set_ylabel("Actual height (m)")
    fig.suptitle("Racket center at x = −1.894 m", weight="bold")
    fig.colorbar(mesh, ax=axes, label="Crossings per 2 cm bin")
    fig.savefig(output/"coverage.png", dpi=150)


def report(output, rows):
    summary, winners = summarize(rows)
    for name, records in (("trials", rows), ("best", winners)):
        with (output/f"{name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    (output/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    heatmaps(output, [dict(r, contact=usable(r) and r["contact"], legal_return=usable(r) and r["legal_return"])
                      for r in winners], METHODS)
    coverage(output, rows)
    print(summary["expanded_vs_original"])
