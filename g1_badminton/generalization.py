"""Development-only evaluation of stationary forehands on paired, fresh feeds."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path

from . import clone_benchmark as benchmark  # sets worker thread limits before torch
import numpy as np
import torch

from .cloning import FEATURES, dataset, features, matrices, network
from .demonstrations import calibration, digest, encode, rollout
from .reachability import ARRIVAL, checkpoint, launch
from .reference import BOUNDS


def load_policy(path, data_dir, data):
    state = torch.load(path, map_location="cpu", weights_only=True)
    settings = state["settings"]
    if (settings["dataset"] != digest((data_dir/"checksums.json").read_bytes())
            or settings["features"] != list(FEATURES)
            or settings["bounds"] != {k:list(v) for k,v in BOUNDS.items()}):
        raise ValueError("Incompatible policy or demonstration set")
    mean, scale = state["mean"].numpy(), state["scale"].numpy()
    x = data[0]
    np.testing.assert_allclose(mean, x.mean(axis=0))
    np.testing.assert_allclose(scale, x.std(axis=0).clip(min=1e-6))
    model = network()
    model.load_state_dict(state["best"])
    return model.eval(), mean, scale


def fresh_feeds(n, seed, excluded):
    lo, hi = np.array(list(ARRIVAL.values())).T
    rng = np.random.default_rng([seed, 406])
    feeds, states = {}, {}
    for i, state in enumerate(rng.uniform(lo, hi, (n, len(lo)))):
        state[-1] = round(state[-1], 3)
        key = f"dev-{i:05}"
        feeds[key] = launch(state)
        states[key] = dict(zip(ARRIVAL, state))
    if len(set(feeds.values())) != n or set(feeds.values()).intersection(excluded):
        raise ValueError("Repeated scenario")
    return feeds, states


def novelty(feeds, x, scale):
    # Cutoff uses only successful training scenarios.
    z = x.astype(float)/scale
    distances = np.linalg.norm(z[:, None]-z[None, :], axis=2)
    np.fill_diagonal(distances, np.inf)
    cutoff = float(np.percentile(distances.min(axis=1), 90))
    return cutoff, {k:float(np.linalg.norm(features(f)/scale-z, axis=1).min()) for k,f in feeds.items()}


def difficulty(state):
    # Offset from nominal arrival, before observing any method outcomes.
    r = np.linalg.norm([(state["y_m"]+.774)/.15, (state["z_m"]-.862)/.135,
                        (state["arrival_s"]-2.60)/.12])
    return "central" if r < .8 else "middle" if r < 1.1 else "outer"


def simulate(job):
    return rollout(*job, benchmark.weights, diagnostics=True)


def flatten(result):
    row = result.copy()
    near = row.pop("closest")
    row["closest_s"] = near["time"] if near else None
    for prefix, vector in (("closest_normal", near["normal"] if near else None),
                           ("outgoing_v", row.pop("outgoing")), ("contact_point", row.pop("contact_point"))):
        row.update({f"{prefix}_{a}": v for a,v in zip("xyz", vector or [None]*3)})
    return row


def run(args):
    torch.set_num_threads(1)
    train, labels, valid, _ = dataset(args.dataset)
    data = matrices(train, labels)
    policy = load_policy(args.checkpoint, args.dataset, data)
    bank = calibration(args.calibration)
    if bank[-1] != json.loads((args.dataset/"config.json").read_text())["calibration_sha256"]:
        raise ValueError("Calibration mismatch")
    feeds, states = fresh_feeds(args.feeds, args.seed, set(train.values()) | set(valid.values()))
    cutoff, distances = novelty(feeds, data[0], policy[2])
    config = dict(version=1, seed=args.seed, feeds=args.feeds, trials=args.feeds*5,
                  checkpoint=digest(args.checkpoint.read_bytes()), calibration=bank[-1],
                  dataset=digest((args.dataset/"checksums.json").read_bytes()), novelty_threshold=cutoff)
    saved = checkpoint(args.output, config, args.resume)
    rows, pending = [], []
    for info, (feed, motion) in benchmark.decisions(feeds, {}, {"cpu": policy}, data, bank, args.seed):
        key = info["feed_id"]
        action = info["action"]
        spec = dict(feed_id=key, method=info["method"], **states[key],
                    release_s=feed.release, branch_s=motion.branch, abstain=action is None,
                    difficulty=difficulty(states[key]), demo_distance=distances[key],
                    beyond_demo_p90=distances[key]>cutoff,
                    **{k:action[k] if action else None for k in BOUNDS})
        for prefix, vector in (("launch", feed.position), ("launch_v", feed.velocity)):
            spec.update({f"{prefix}_{a}":v for a,v in zip("xyz", vector)})
        if len(rows) < len(saved):
            record = saved[len(rows)]
            row = record["row"]
            if digest(encode(row).encode()) != record["sha256"] or any(row[k]!=v for k,v in spec.items()):
                raise ValueError("Checkpoint corruption or changed decisions")
            rows.append(row)
        else:
            pending.append((spec, (feed, motion)))
    if pending:
        with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn"),
                                 initializer=benchmark.setup_worker, initargs=("cpu",)) as pool, \
                (args.output/"progress.jsonl").open("a") as log:
            for (spec, _), outcome in zip(pending, pool.map(simulate, (job for _,job in pending)), strict=True):
                row = dict(**spec, **flatten(outcome))
                log.write(encode(dict(row=row, sha256=digest(encode(row).encode())))+"\n")
                log.flush()
                rows.append(row)
    from .generalization_report import report
    report(args.output, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("runs/phase4d/large"))
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/phase4e/full/cpu/best.pt"))
    parser.add_argument("--calibration", type=Path, default=Path("runs/phase4c/smoke"))
    parser.add_argument("--feeds", type=int, default=10)
    parser.add_argument("--seed", type=int, default=46)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.feeds, args.workers) < 1 or args.seed < 0:
        parser.error("Use positive counts and a nonnegative seed")
    run(args)


if __name__ == "__main__":
    main()
