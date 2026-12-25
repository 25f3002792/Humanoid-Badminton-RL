"""Feed-level coverage and paired trial summaries for stationary forehands."""
import csv
import json

import numpy as np


def coverage(rows):
    """One observation per distinct feed, regardless of repeated hits."""
    groups = {}
    for row in rows:
        groups.setdefault(row["feed_id"], []).append(row)
    points = []
    for group in groups.values():
        point = group[0].copy()
        for k in ("contact", "legal_return"):
            point[k] = any(r[k] for r in group)
        points.append(point)
    return points


def counts(rows):
    return {k: sum(r[k] for r in rows) for k in
            ("contact", "net_clear", "legal_landing", "legal_return", "fall", "recovered")}


def heatmaps(output, groups, bounds):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    for x, y, xlabel, ylabel, filename in (
        ("y_m", "z_m", "Lateral y (m)", "Height (m)", "position"),
        ("arrival_s", "vx_m_s", "Arrival (s)", "Incoming vx (m/s)", "arrival"),
    ):
        fig = Figure(figsize=(11, 7), layout="constrained")
        FigureCanvasAgg(fig)
        axes = fig.subplots(2, len(groups), sharex=True, sharey=True)
        fig.suptitle("Stationary forehand   /   feeds with ≥1 observed success per bin",
                     fontsize=15, weight="bold")
        n = max(2, min(6, int(np.sqrt(sum(map(len, groups.values()))/9))))
        for col, (split, points) in enumerate(groups.items()):
            def histogram(weights=None):
                return np.histogram2d([p[x] for p in points], [p[y] for p in points],
                                      bins=n, range=[bounds[x], bounds[y]], weights=weights)
            total, xs, ys = histogram()
            for i, (metric, title) in enumerate((("contact", "Contact"), ("legal_return", "Legal return"))):
                ax = axes[i, col]
                successes = histogram([float(p[metric]) for p in points])[0]
                fraction = np.divide(successes, total, out=np.full_like(total, np.nan), where=total>0)
                ax.set_facecolor("#e6ebef")
                mesh = ax.pcolormesh(xs, ys, fraction.T, vmin=0, vmax=1, cmap="viridis",
                                     edgecolors="white", linewidth=1)
                for a, b in zip(*np.nonzero(total)):
                    ax.text(xs[a:a+2].mean(), ys[b:b+2].mean(), f"{successes[a,b]:.0f}/{total[a,b]:.0f}",
                            ha="center", va="center", fontsize=9,
                            color="white" if fraction[a,b] < .55 else "#14212b")
                if i == 0:
                    ax.set_title(f"{split.title()} · {len(points)} feeds")
                else:
                    ax.set_xlabel(xlabel)
                if col == 0:
                    ax.set_ylabel(title+"\n"+ylabel)
        fig.colorbar(mesh, ax=axes, shrink=.75, label="Observed fraction  ·  grey = unsampled")
        fig.savefig(output/f"{filename}.png", dpi=150)


def report(output, rows, bounds):
    with (output/"trials.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(output/"trials.npz", **{
        key: np.array([np.nan if r[key] is None else r[key] for r in rows]) for key in rows[0]
    })
    seconds = sum(r["elapsed_s"] for r in rows)
    summary = dict(trials=len(rows), simulation_s=seconds, trials_per_second=len(rows)/seconds,
                   **counts(rows), warnings=sum(bool(r["warnings"]) for r in rows),
                   mean_saturation=float(np.mean([r["saturation_fraction"] for r in rows])),
                   splits={})
    groups = {}
    methods = list(dict.fromkeys(r["method"] for r in rows))
    for split in dict.fromkeys(r["split"] for r in rows):
        subset = [r for r in rows if r["split"] == split]
        points = groups[split] = coverage(subset)
        summary["splits"][split] = dict(
            feeds=len(points), contacted_feeds=sum(p["contact"] for p in points),
            returned_feeds=sum(p["legal_return"] for p in points),
            methods={m: counts([r for r in subset if r["method"] == m]) for m in methods})
    (output/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    heatmaps(output, groups, bounds)
    return summary
