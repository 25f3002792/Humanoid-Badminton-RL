"""Feed-level statistics and paired diagnostics for Phase 4F."""
from collections import Counter
import csv
from itertools import combinations
import json
from math import comb, sqrt

import numpy as np

from .reachability import ARRIVAL


def wilson(k, n):
    z = 1.95996398454
    center = (k+z*z/2)/(n+z*z)
    half = z*sqrt(k*(n-k)/n+z*z/4)/(n+z*z)
    return [max(0., center-half), min(1., center+half)]


def paired(a, b, n):
    wins, losses = len(a-b), len(b-a)
    d = wins+losses
    p = min(1., 2*sum(comb(d, i) for i in range(min(wins, losses)+1))/2**d)
    return dict(wins=wins, losses=losses, both=len(a & b), neither=n-len(a | b),
                rate_difference=(wins-losses)/n, exact_mcnemar_p=p)


def category(r):
    if r["legal_return"]:
        return "legal"
    if r["fall"]:
        return "fall"
    if not r["contact"]:
        return "abstained_miss" if r["abstain"] else "miss"
    if r["clearance_m"] is not None and not r["net_clear"]:
        return "net_fault"
    if r["landing_region"] == "own":
        return "own_court"
    return "out" if r["landing_region"] == "out" else "incomplete"


def stats(rows):
    n = len(rows)
    hits = sum(r["contact"] for r in rows)
    legal = sum(r["legal_return"] for r in rows)
    return dict(n=n, contacts=hits, contact_rate=hits/n, legal=legal, legal_rate=legal/n,
                wilson95=wilson(legal, n), conversion=legal/hits if hits else None,
                abstentions=sum(r["abstain"] for r in rows), falls=sum(r["fall"] for r in rows),
                recovered=sum(r["recovered"] for r in rows), outcomes=dict(Counter(map(category, rows))))


def analyze(rows):
    methods = list(dict.fromkeys(r["method"] for r in rows))
    ids = {r["feed_id"] for r in rows}
    groups, solved = {}, {}
    for m in methods:
        subset = [r for r in rows if r["method"] == m]
        if len(subset) != len(ids) or {r["feed_id"] for r in subset} != ids:
            raise ValueError("Incomplete or duplicate pairs")
        solved[m] = {r["feed_id"] for r in subset if r["legal_return"]}
        groups[m] = stats(subset)
        for field in ("difficulty", "beyond_demo_p90"):
            groups[m][field] = {str(k):stats([r for r in subset if r[field] == k])
                                for k in sorted({r[field] for r in subset})}
    patterns = {}
    for key in sorted(ids):
        winners = [m for m in methods if key in solved[m]]
        patterns.setdefault("+".join(winners) or "none", []).append(key)
    for m in methods:
        groups[m]["exclusive"] = patterns.get(m, [])
    return dict(methods=groups, solved_by=patterns, all_solved=sorted(set.intersection(*solved.values())),
                none_solved=patterns.get("none", []),
                paired={f"{a}_vs_{b}":paired(solved[a], solved[b], len(ids)) for a,b in combinations(methods,2)})


def heatmaps(output, rows, methods):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    for x, y, name in (("y_m","z_m","position"), ("arrival_s","vx_m_s","arrival")):
        fig = Figure(figsize=(15, 6.5), layout="constrained")
        FigureCanvasAgg(fig)
        axes = fig.subplots(2, len(methods), sharex=True, sharey=True)
        fig.suptitle("Development feeds    /    successes per sampled bin", weight="bold")
        for col, method in enumerate(methods):
            group = [r for r in rows if r["method"]==method]
            n = max(2, min(6, int(sqrt(len(group)/8))))
            def hist(weights=None):
                return np.histogram2d([r[x] for r in group], [r[y] for r in group], bins=n,
                                      range=[ARRIVAL[x], ARRIVAL[y]], weights=weights)
            total, xs, ys = hist()
            for i, metric in enumerate(("contact", "legal_return")):
                ax = axes[i,col]
                values = hist([float(r[metric]) for r in group])[0]
                fraction = np.divide(values, total, out=np.full_like(total,np.nan), where=total>0)
                ax.set_facecolor("#e1e5eb")
                mesh = ax.pcolormesh(xs, ys, fraction.T, vmin=0, vmax=1, cmap="viridis", edgecolors="white")
                for a,b in zip(*np.nonzero(total)):
                    ax.text(xs[a:a+2].mean(), ys[b:b+2].mean(), f"{values[a,b]:.0f}/{total[a,b]:.0f}",
                            color="white" if fraction[a,b]<.55 else "black", fontsize=8, ha="center", va="center")
                if not col:
                    ax.set_ylabel(metric.replace("_"," ").title()+"\n"+y)
                if i:
                    ax.set_xlabel(x)
                else:
                    ax.set_title("CPU clone" if method=="cpu" else method.title())
        fig.colorbar(mesh, ax=axes, shrink=.8, label="Rate   /   grey = unsampled")
        fig.savefig(output/f"{name}.png", dpi=140)


def report(output, rows):
    summary = analyze(rows)
    (output/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    with (output/"trials.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[*rows[0], "category"])
        writer.writeheader()
        for row in rows:
            writer.writerow(dict(row, category=category(row)))
    heatmaps(output, rows, summary["methods"])
    for name, metrics in summary["methods"].items():
        print(name, metrics["contacts"], "contacts,", metrics["legal"], "legal returns")
