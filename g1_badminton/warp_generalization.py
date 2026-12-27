"""Paired development evaluation on a reusable, validation-only launch manifest."""
from contextlib import closing
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from twist_baseline.controller import CHECKPOINT_SHA256
from .cloning import FEATURES, features
from .curriculum import split_of
from .demonstrations import digest, encode, scenarios
from .generalization import difficulty, fresh_feeds
from .reachability import ARRIVAL, latin, launch
from .shuttle import Feed
from .warp_cloning import network, records, supervised, validate
from .warp_search import panel

METHODS = ("fixed", "random4", "random6", "nearest", "planner", "bc4", "bc6")


def load_bc6(checkpoint, metadata, device, config, labels, x):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    settings = state["settings"]
    if (settings != metadata["settings"] or settings["features"] != list(FEATURES)
            or settings["panel"] != config["panel"] or metadata["search"]["checkpoint"] != CHECKPOINT_SHA256
            or settings["train_ids"] != sorted(labels["train"])
            or settings["validation_ids"] != sorted(labels["validation"])):
        raise ValueError("BC6 metadata or demonstration split mismatch")
    mean, scale = state["mean"].numpy(), state["scale"].numpy()
    for value, expected in ((mean, x.mean(0)), (scale, x.std(0).clip(min=1e-6))):
        if value.shape != (7,) or not np.isfinite(value).all() or not np.allclose(value, expected):
            raise ValueError("BC6 training normalization mismatch")
    if np.any(scale <= 0) or any(not torch.isfinite(v).all() for v in state["best"].values()):
        raise ValueError("Invalid BC6 scale or weights")
    model = network(settings["hidden"])
    model.load_state_dict(state["best"])
    return model.eval().to(device), mean, scale


def exclusions(root, known):
    """Include unsolved launches and earlier development panels at policy precision."""
    blocked = {tuple(features(feed)) for feed in known}
    for path in root.glob("phase4b/*/progress.jsonl"):
        for row in records(path):
            if row["split"] == "test":
                break
            blocked.add(tuple(features(launch([row[k] for k in ARRIVAL]))))
    for path in root.glob("phase4[dfg]/*/config.json"):
        config = json.loads(path.read_text())
        if path.parent.parent.name == "phase4d":
            blocked.update(tuple(features(feed)) for _, _, feed in scenarios(config["seed"], config["feeds"]))
        elif path.parent.parent.name == "phase4f":
            feeds, _ = fresh_feeds(config["feeds"], config["seed"], set())
            blocked.update(tuple(features(feed)) for feed in feeds.values())
        else:
            states = latin(np.random.default_rng([config["seed"], 407]), config["feeds"], ARRIVAL)
            for state in states:
                state[-1] = round(state[-1], 3)
                blocked.add(tuple(features(launch(state))))
    for path in root.glob("phase5a/*/summary.json"):
        for row in json.loads(path.read_text())["feeds"]:
            blocked.add(tuple(features(Feed(**row))))
    for path in root.glob("phase5d1*/*/config.json"):
        exported = path.parent/"feeds.jsonl"
        if exported.exists():
            for row in records(exported):
                blocked.add(tuple(np.asarray(row["observation"], dtype=np.float32)))
            continue
        config = json.loads(path.read_text())
        blocked.update(tuple(features(feed)) for _, feed in panel(config["seed"], config["feeds"]))
    for pattern in ("phase5b/*/episodes.jsonl", "phase5c*/*/progress.jsonl"):
        for path in root.glob(pattern):
            for row in records(path):
                if isinstance(row.get("feed"), dict):
                    blocked.add(tuple(features(Feed(**row["feed"]))))
    for path in (root.parent/"dev1024_feeds.jsonl", root.parent/"adaptive_search_feeds.jsonl"):
        if path.exists():
            for row in records(path):
                blocked.add(tuple(np.asarray(row["observation"], dtype=np.float32)))
    return blocked


def generate(count, seed, blocked):
    """Rejection sample only the curriculum validation bucket."""
    if count < 1 or seed < 0:
        raise ValueError("Expected positive feed count and nonnegative seed")
    seen = set()
    entries = []
    size = min(1024, count*6)
    for block in range(100 + count*10//size):
        block_seed = np.random.SeedSequence([seed, 54301, block]).generate_state(1).item()
        feeds, states = fresh_feeds(size, block_seed, set())
        for key, feed in feeds.items():
            obs = tuple(features(feed))
            if split_of(feed) != "validation" or obs in seen or obs in blocked:
                continue
            seen.add(obs)
            observation = [feed.release, *feed.position, *feed.velocity]
            entries.append(dict(feed_id=f"dev-{len(entries):06}", observation=observation,
                                arrival=states[key], region=difficulty(states[key])))
            if len(entries) == count:
                return dict(version=1, split="development-validation", seed=seed, features=list(FEATURES),
                            feeds=entries)
    raise ValueError("Insufficient distinct development launches")


def load_manifest(manifest, blocked):
    if (manifest["version"] != 1 or manifest["split"] != "development-validation"
            or manifest["features"] != list(FEATURES) or not manifest["feeds"]
            or type(manifest["seed"]) is not int or manifest["seed"] < 0):
        raise ValueError("Expected a development validation manifest")
    feeds = {}
    seen = set()
    for index, row in enumerate(manifest["feeds"]):
        state = row["arrival"]
        values = [state[k] for k in ARRIVAL]
        if any(not low <= v <= high for v, (low, high) in zip(values, ARRIVAL.values(), strict=True)):
            raise ValueError("Invalid arrival")
        feed = launch(values)
        obs = tuple(features(feed))
        key = row["feed_id"]
        if (key != f"dev-{index:06}" or obs in blocked or obs in seen or split_of(feed) != "validation"
                or row["region"] != difficulty(state)
                or row["observation"] != [feed.release, *feed.position, *feed.velocity]):
            raise ValueError(f"Duplicate, overlapping or invalid development feed {key}")
        feeds[key] = feed
        seen.add(obs)
    return feeds


def check_actions(jobs, regions):
    for feed, row in jobs:
        action = row["action"]
        row["region"] = regions[row["feed_id"]]
        row["action_violation"] = False
        if action is not None:
            a = np.asarray(action)
            row["action_violation"] = bool(a.shape != (6,) or not np.isfinite(a).all() or (abs(a) > 1).any())
            if row["action_violation"]:
                row["action"] = [v if np.isfinite(v) else None for v in a.ravel().tolist()]
        elif row["method"] != "planner":
            row["action_violation"] = True
        yield feed, row


def failed(row):
    if row["action_violation"]:
        return True
    o = row["outcome"]
    return (not o["finite"] or o["warnings"] != 0 or not o["valid"] or o["truncated"]
            or row["reward"] is None or o["min_miss_m"] is None)


def statistics(rows):
    valid = [r for r in rows if not failed(r)]
    misses = [r["outcome"]["min_miss_m"] for r in valid if not r["outcome"]["contact"]]
    actions = [r["action"] for r in rows if r["action"] is not None and not r["action_violation"]]
    stats = dict(feeds=len(rows), numerical_failures=sum(failed(r) and not r["action_violation"] for r in rows),
                 action_violations=sum(r["action_violation"] for r in rows),
                 withdrawals=sum(r["action"] is None and not r["action_violation"] for r in rows),
                 action_min=np.min(actions, axis=0).tolist() if actions else None,
                 action_max=np.max(actions, axis=0).tolist() if actions else None,
                 mean_reward=float(np.mean([r["reward"] for r in valid])) if valid else None,
                 misses=len(misses), miss_distance_m={f"p{q}": float(np.percentile(misses, q)) if misses else None
                                                    for q in (10, 25, 50, 75, 90, 95)},
                 legal_and_recovered=sum(r["success"] for r in valid))
    for field in ("legal_return", "contact", "recovered"):
        stats[field] = sum(r["outcome"][field] for r in valid)
        stats[field+"_rate"] = stats[field]/len(rows)
    return stats


def report(groups, regions):
    indexed = {}
    for name in METHODS:
        rows = groups[name]
        indexed[name] = {row["feed_id"]: row for row in rows}
        if len(rows) != len(regions) or indexed[name].keys() != regions.keys():
            raise ValueError(f"Missing or duplicate attempts for {name}")
    paired = {}
    for name in METHODS:
        if name == "bc6":
            continue
        pairs = [(a, indexed[name][key]) for key, a in indexed["bc6"].items()
                 if not failed(a) and not failed(indexed[name][key])]
        diff = [a["reward"]-b["reward"] for a, b in pairs]
        results = dict(complete_pairs=len(pairs), excluded_pairs=len(regions)-len(pairs),
                       mean_reward_delta=float(np.mean(diff)) if pairs else None)
        for field in ("legal_return", "contact", "recovered"):
            counts = dict(bc6_only=0, baseline_only=0, both=0, neither=0)
            for a, b in pairs:
                ours, other = a["outcome"][field], b["outcome"][field]
                if ours == other:
                    key = "both" if ours else "neither"
                else:
                    key = "bc6_only" if ours else "baseline_only"
                counts[key] += 1
            results[field] = counts
        paired[name] = results
    regional = {region: {name: statistics([row for row in rows if regions[row["feed_id"]] == region])
                         for name, rows in groups.items()} for region in sorted(set(regions.values()))}
    return dict(feeds=len(regions), attempts=len(regions)*len(METHODS), action_bounds=[-1, 1],
                methods={name: statistics(rows) for name, rows in groups.items()},
                regions=regional, bc6_vs=paired)


def benchmark(args):
    from .warp_clone_benchmark import WarpForehandEnv, baselines, compare, decisions

    torch.set_num_threads(1)
    config = json.loads((args.dataset/"config.json").read_text())
    if config["checkpoint"] != CHECKPOINT_SHA256:
        raise ValueError("TWIST checkpoint mismatch")
    feeds, labels = validate(args.dataset)
    training = supervised(feeds["train"], labels["train"])
    path = args.metadata or args.evaluate_only.parent.parent/"metadata.json"
    metadata = json.loads(path.read_text())
    policy = load_bc6(args.evaluate_only, metadata, args.device, config, labels, training[0])
    known = set(feeds["train"].values()) | set(feeds["validation"].values())
    bank, previous = baselines(args, config, known)
    blocked = exclusions(Path("runs"), known)
    manifest = (json.loads(args.manifest.read_text()) if args.manifest else
                generate(args.feeds or 1024, args.seed, blocked))
    valid = load_manifest(manifest, blocked)
    regions = {r["feed_id"]: r["region"] for r in manifest["feeds"]}
    args.output.mkdir(parents=True)
    content = encode(manifest)+"\n"
    (args.output/"manifest.json").write_text(content)
    jobs = decisions(valid, training, {args.device: policy}, bank, previous, manifest["seed"], fresh=True)
    start = perf_counter()
    with closing(WarpForehandEnv(args.worlds, reward="shaped")) as env:
        groups = compare(env, check_actions(jobs, regions), args.output, fresh=True)
    summary = report(groups, regions)
    summary.update(seed=manifest["seed"], manifest_sha256=digest(content.encode()), split=manifest["split"],
                   excluded_observations=len(blocked), overlap=0, device=args.device, worlds=args.worlds,
                   bc6=digest(args.evaluate_only.read_bytes()), bc4=config["policy"], panel=config["panel"],
                   calibration=config["calibration"], checkpoint=CHECKPOINT_SHA256,
                   evaluation_s=perf_counter()-start)
    (args.output/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    return summary
