"""Paired release-time interception benchmark with separate dry calibration."""
import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path
import time

import numpy as np

from twist_baseline.controller import FrozenPolicy
from .experiment import run
from .planner import (BRANCHES, NOMINAL, Envelope, Motion, Plan, Trace,
                      forecast, intercept, plan)
from .reachability import measurements, recovered
from .reference import Forehand
from .shuttle import Feed

ACTIONS = (NOMINAL, Forehand(-40), Forehand(40), Forehand(80),
           Forehand(wrist_roll_deg=-10), Forehand(wrist_roll_deg=10),
           Forehand(20, .9, 1.12, -5), Forehand(60, .95, 1.1, 5))
METHODS = ("fixed", "earliest", "scored")


def load_data(directory, split):
    """Keep only exploration diagnostics and the requested split's launch observations."""
    if split not in ("validation", "test"):
        raise ValueError("Use validation or test feeds")
    config = json.loads((directory/"config.json").read_text())
    if config["grip_deg"] != 96:
        raise ValueError("Expected Phase 4B 96 degree grip")
    training, feeds, seen = [], {}, set()
    with (directory/"trials.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["split"] not in ("exploration", split):
                continue
            launch = Feed(float(row["release_s"]),
                          tuple(float(row["launch_"+k]) for k in "xyz"),
                          tuple(float(row["launch_v"+k]) for k in "xyz"))
            if row["split"] == "exploration":
                seen.add(launch)
                training.append(dict(split="exploration", warnings=row["warnings"],
                                     **{k: row[k]=="True" for k in ("fall", "recovered", "contact")},
                                     **{k: float(row[k]) if row[k] else None for k in
                                        ("contact_s", "racket_speed_m_s", "saturation_fraction")}))
            elif feeds.setdefault(row["feed_id"], launch) != launch:
                raise ValueError("Inconsistent paired feed")
    if not feeds or seen.intersection(feeds.values()):
        raise ValueError("Missing or overlapping evaluation feeds")
    return Envelope.fit(training), feeds


def calibrate(output, weights):
    """No evaluation feeds, impacts or labels enter these dry runs."""
    traces = []
    for i, action in enumerate(ACTIONS):
        for branch in BRANCHES:
            motion = Motion(branch, action)
            path = output/f"action-{i}-{branch:.2f}"
            if action == NOMINAL and branch != BRANCHES[0]:
                # Both branches follow the same unmodified script.
                traces.append(replace(traces[0], motion=motion))
                continue
            metrics = run(path, "swing", swing_reference=motion, weights=weights)
            metrics["recovered"] = recovered(metrics)
            if not metrics["recovered"]:
                if action == NOMINAL:
                    raise RuntimeError("Nominal dry swing failed recovery")
                continue
            with np.load(path/"reference.npz") as ref, np.load(path/"actual.npz") as actual:
                traces.append(Trace.measured(motion, ref, actual, metrics))
    return traces


def evaluate(feed, method, traces, limits, weights):
    if method == "fixed":
        trace = next(t for t in traces if t.motion.swing == NOMINAL)
        # This forecast is a diagnostic only. The scripted baseline makes no decision.
        decision = Plan("scripted", trace.motion, intercept(forecast(feed), trace), 0)
        latency = 0.
    else:
        start = time.perf_counter()
        decision = plan(feed, traces, limits, method)
        latency = (time.perf_counter()-start)*1000
    samples = []
    result = run(None, "contact", feed=feed, weights=weights, swing_reference=decision.motion,
                 shuttle_samples=samples)
    hit, c = result["hit"], decision.candidate
    matched = bool(hit and c is not None)
    # Compare a fixed-horizon prediction only with untouched incoming flight.
    target = feed.release+.1
    actual = next((row[1:4] for row in samples if abs(row[0]-target)<1e-9), None)
    error = None
    if actual is not None and (not hit or hit["time"] > target):
        error = float(np.linalg.norm(forecast(feed, .1)[-1, 1:4]-actual))
    action = decision.motion.swing
    return dict(method=method, status=decision.status, planner_ms=latency,
                branch_s=decision.motion.branch, candidates=decision.feasible_count,
                **{k: getattr(action, k, None) for k in vars(NOMINAL)},
                predicted_contact_s=c.time if c else None,
                lag_ms=c.trace.lag*1000 if c else None,
                prediction_error_100ms_m=error,
                contact_error_m=float(np.linalg.norm(c.point-hit["point"])) if matched else None,
                contact_error_ms=abs(c.time-hit["time"])*1000 if matched else None,
                **measurements(result))


def summarize(rows):
    def mean(key):
        values = [r[key] for r in rows if r[key] is not None]
        return float(np.mean(values)) if values else None

    return dict(feeds=len(rows), contact_rate=mean("contact"), legal_return_rate=mean("legal_return"),
                mean_miss_m=mean("min_miss_m"), falls=sum(r["fall"] for r in rows),
                recovered=sum(r["recovered"] for r in rows),
                declined=sum(r["status"]=="no_feasible_interception" for r in rows),
                mean_prediction_error_100ms_m=mean("prediction_error_100ms_m"),
                matched_hits=sum(r["contact_error_m"] is not None for r in rows),
                mean_contact_error_m=mean("contact_error_m"), mean_contact_error_ms=mean("contact_error_ms"),
                mean_planner_ms=mean("planner_ms"),
                p95_planner_ms=float(np.percentile([r["planner_ms"] for r in rows], 95)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", type=Path, default=Path("runs/phase4b/map"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    limits, feeds = load_data(args.map, args.split)
    if args.limit is not None and args.limit < 1:
        parser.error("Limit must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    weights = FrozenPolicy()
    traces = calibrate(args.output/"dry", weights)
    metadata = dict(split=args.split, source=str(args.map), limits=vars(limits),
                    traces=[dict(branch=t.motion.branch, **vars(t.motion.swing), lag_s=t.lag,
                                 tilt=t.tilt, saturation=t.saturation, recovered=t.recovered) for t in traces])
    (args.output/"calibration.json").write_text(json.dumps(metadata, indent=2)+"\n")
    rows = []
    with (args.output/"trials.csv").open("w", newline="") as stream:
        for name, feed in list(feeds.items())[:args.limit]:
            for method in METHODS:
                row = dict(feed_id=name, **evaluate(feed, method, traces, limits, weights))
                if not rows:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
                rows.append(row)
    summary = {m: summarize([r for r in rows if r["method"]==m]) for m in METHODS}
    (args.output/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
