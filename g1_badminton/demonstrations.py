"""Generate offline forehand demonstrations without loading evaluation episodes."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import mujoco
import numpy as np
import torch

from twist_baseline.controller import CHECKPOINT_SHA256, ROOT, FrozenPolicy
from .experiment import run
from .interception import ACTIONS
from .planner import BRANCHES, Envelope, Motion, Trace, branch_time, forecast, plan
from .reachability import ARRIVAL, checkpoint, latin, launch, measurements, quality
from .reference import BOUNDS, Forehand
from .scene import XML

METHODS = ("adaptive", "random")
FILES = ("config.json", "summary.json", "progress.jsonl",
         "train_success.jsonl", "train_failure.jsonl", "validation_success.jsonl", "validation_failure.jsonl")


def encode(record):
    return json.dumps(record, sort_keys=True, allow_nan=False, separators=(",", ":"))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def scenarios(seed, feeds):
    """Independent Latin designs, assigned before any optimization."""
    if feeds < 2 or seed < 0:
        raise ValueError("At least two feeds and a nonnegative seed required")
    validation = max(1, round(.2*feeds))
    jobs = []
    for index, (split, n) in enumerate((("train", feeds-validation), ("validation", validation))):
        rng = np.random.default_rng([seed, 404, index])
        for i, state in enumerate(latin(rng, n, ARRIVAL)):
            state[-1] = round(state[-1], 3)
            jobs.append((split, f"{split}-{i:05}", launch(state)))
    if len({j[2] for j in jobs}) != feeds:
        raise ValueError("Duplicate feed")
    return jobs


def calibration(directory):
    # Read only the exploration-derived envelope and feed-free robot traces.
    metadata = json.loads((directory/"calibration.json").read_text())
    limits = Envelope(**metadata["limits"])
    traces = []
    hashes = {}
    clock = poses = None
    for item in metadata["traces"]:
        swing = Forehand(**{k: item[k] for k in BOUNDS})
        i = ACTIONS.index(swing)
        branch = item["branch"]
        name = f"action-{i}-{branch if i else BRANCHES[0]:.2f}"
        path = directory/"dry"/name/"actual.npz"
        hashes[name] = digest(path.read_bytes())
        with np.load(path) as data:
            if not i:
                clock, poses = data["time"], data["qpos"]
            traces.append(Trace(Motion(branch, swing), data["time"], data["face_center"],
                                data["face_rotation"][:, :, 2], data["face_twist"],
                                item["lag_s"], item["saturation"], item["tilt"], item["recovered"]))
    if clock is None:
        raise ValueError("Missing nominal prefix")
    fingerprint = digest(encode([vars(limits), metadata["traces"], hashes]).encode())
    return traces, limits, clock, poses, fingerprint


def observe(feed, bank):
    traces, limits, clock, poses, _ = bank
    decision = plan(feed, traces, limits)
    c = decision.candidate
    # All actions share the measured nominal robot history up to this sample.
    i = np.searchsorted(clock, feed.release, side="right")-1
    if i < 0 or branch_time(feed.release) is None:
        raise ValueError("Outside calibrated observation window")
    predicted = dict(status=decision.status, candidates=decision.feasible_count,
                     shuttle_100ms=forecast(feed, .1)[-1, 1:].tolist(),
                     contact_s=c.time if c else None, point=c.point.tolist() if c else None,
                     speed_m_s=c.speed if c else None, radius_m=c.radius if c else None,
                     outgoing=c.outgoing.tolist() if c else None)
    observation = dict(time_s=feed.release, position=list(feed.position), velocity=list(feed.velocity),
                       robot_time_s=clock[i], qpos=poses[i].tolist(), branch_s=decision.motion.branch,
                       predicted=predicted)
    return observation, decision.motion.swing or Forehand()


def propose(method, rng, prior, history):
    lo, hi = np.array(list(BOUNDS.values())).T
    if method == "random" or len(history) == 1:
        return Forehand(*rng.uniform(lo, hi))
    if not history:
        return prior
    best = min(history, key=lambda row: quality(row["outcome"]))
    center = [best["action"][k] for k in BOUNDS]
    scale = max(.045, .22*.8**(len(history)-2))
    return Forehand(*np.clip(rng.normal(center, scale*(hi-lo)), lo, hi))


def successful(outcome):
    return outcome["legal_return"] and outcome["recovered"]


def rollout(feed, motion, weights, *, diagnostics=False):
    result = run(None, "contact", feed=feed, swing_reference=motion, weights=weights)
    outcome = measurements(result)
    if diagnostics:
        outcome.update(closest=result["closest"], outgoing=result["hit"]["outgoing"] if result["hit"] else None,
                       landing_region=result["landing"]["region"] if result["landing"] else None)
    outcome.update(max_tilt_deg=result["max_tilt_deg"], min_pelvis_m=result["min_pelvis_m"],
                   contact_point=result["hit"]["point"] if result["hit"] else None)
    return outcome


def export(output, rows):
    summary = {}
    for split in ("train", "validation"):
        subset = [r for r in rows if r["split"] == split]
        summary[split] = {}
        for method in METHODS:
            trials = [r for r in subset if r["method"] == method]
            hits = [r for r in trials if r["success"]]
            summary[split][method] = dict(trials=len(trials), successes=len(hits),
                                         feeds=len({r["feed_id"] for r in trials}),
                                         solved=len({r["feed_id"] for r in hits}))
        for success, label in ((True, "success"), (False, "failure")):
            path = output/f"{split}_{label}.jsonl"
            path.write_text("".join(encode(r)+"\n" for r in subset if r["success"] == success))
    (output/"summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    hashes = {f: digest((output/f).read_bytes()) for f in FILES}
    (output/"checksums.json").write_text(json.dumps(hashes, indent=2)+"\n")
    return summary


def verify(output):
    hashes = json.loads((output/"checksums.json").read_text())
    if hashes != {f: digest((output/f).read_bytes()) for f in FILES}:
        raise ValueError("Dataset checksum mismatch")
    config = json.loads((output/"config.json").read_text())
    counts = Counter()
    feeds = {key: (split, feed) for split, key, feed in scenarios(config["seed"], config["feeds"])}
    for split in ("train", "validation"):
        for label in ("success", "failure"):
            with (output/f"{split}_{label}.jsonl").open() as stream:
                for line in stream:
                    row = json.loads(line)
                    expected, feed = feeds[row["feed_id"]]
                    obs = row["observation"]
                    Forehand(**row["action"])
                    if (expected != split or row["split"] != split or row["success"] != (label=="success")
                            or successful(row["outcome"]) != row["success"]
                            or obs["time_s"] != feed.release or obs["robot_time_s"] > feed.release
                            or obs["position"] != list(feed.position) or obs["velocity"] != list(feed.velocity)
                            or obs["branch_s"] != branch_time(feed.release)):
                        raise ValueError("Invalid demonstration")
                    counts[row["feed_id"], row["method"], row["attempt"]] += 1
    expected = Counter((key, method, i) for key in feeds for method in METHODS for i in range(config["budget"]))
    if counts != expected:
        raise ValueError("Incomplete or duplicate trials")


def generate(output, directory, seed, feeds, budget, resume=False):
    if budget < 3:
        raise ValueError("Use at least three attempts per method")
    jobs = scenarios(seed, feeds)
    bank = calibration(directory)
    config = dict(version=1, seed=seed, feeds=feeds, budget=budget, trials=feeds*budget*len(METHODS),
                  calibration_sha256=bank[-1], grip_deg=96, controller="TWIST CPU",
                  upstream=json.loads((ROOT/"assets/provenance.json").read_text())["commit"],
                  checkpoint_sha256=CHECKPOINT_SHA256, xml_sha256=digest(XML.read_bytes()),
                  numpy=np.__version__, torch=torch.__version__, mujoco=mujoco.__version__,
                  swing={k:list(v) for k,v in BOUNDS.items()}, arrival={k:list(v) for k,v in ARRIVAL.items()})
    saved = checkpoint(output, config, resume)
    rows = []
    weights = None
    with (output/"progress.jsonl").open("a") as journal:
        for index, (split, key, feed) in enumerate(jobs):
            observation, prior = observe(feed, bank)
            for m, method in enumerate(METHODS):
                rng = np.random.default_rng([seed, 405, index, m])
                history = []
                for attempt in range(budget):
                    action = propose(method, rng, prior, history)
                    spec = dict(split=split, feed_id=key, method=method, attempt=attempt,
                                observation=observation, action=vars(action))
                    if len(rows) < len(saved):
                        item = saved[len(rows)]
                        row = item["row"]
                        if (digest(encode(row).encode()) != item["sha256"]
                                or any(row[k] != v for k, v in spec.items())):
                            raise ValueError("Inconsistent checkpoint")
                    else:
                        if weights is None:
                            weights = FrozenPolicy()
                        outcome = rollout(feed, Motion(observation["branch_s"], action), weights)
                        row = dict(**spec, outcome=outcome, success=successful(outcome))
                        journal.write(encode(dict(row=row, sha256=digest(encode(row).encode())))+"\n")
                        journal.flush()
                    history.append(row)
                    rows.append(row)
    summary = export(output, rows)
    verify(output)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, default=Path("runs/phase4c/smoke"))
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--feeds", type=int, default=5)
    parser.add_argument("--budget", type=int, default=3, help="Attempts per method per feed")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        verify(args.output)
        print("Dataset verified")
        return
    start = time.perf_counter()
    summary = generate(args.output, args.calibration, args.seed, args.feeds, args.budget, args.resume)
    print(json.dumps(summary, indent=2))
    print(f"Verified in {time.perf_counter()-start:.2f} s including generation")


if __name__ == "__main__":
    main()
