"""Phase 5D.2A paired six-action cloning benchmark on the dev1024 panel."""
import argparse
from contextlib import closing
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from twist_baseline.controller import CHECKPOINT_SHA256
from .clone_benchmark import devices
from .cloning import FEATURES, dataset, matrices, nearest, predict
from .demonstrations import calibration, digest, encode
from .env_baselines import bc_action, fixed_action, planner_action, random_action
from .generalization import load_policy
from .warp_cloning import supervised, train, validate
from .warp_search import WarpForehandEnv, evaluate


def baselines(args, config, excluded=None):
    bank = calibration(args.calibration)
    if bank[-1] != config["calibration"] or digest(args.policy.read_bytes()) != config["policy"]:
        raise ValueError("Planner or previous BC mismatch with search")
    feeds, labels, valid, _ = dataset(args.previous_dataset)
    if excluded is not None:
        excluded.update(feeds.values())
        excluded.update(valid.values())
    return bank, load_policy(args.policy, args.previous_dataset, matrices(feeds, labels))


def decisions(valid, training, models, bank, previous, seed, *, fresh=False):
    x, y = training
    scale = x.std(axis=0).clip(min=1e-6)
    rng = np.random.default_rng(seed)
    adapters = dict(fixed=fixed_action, random=lambda obs: random_action(obs, rng),
                    nearest=lambda obs: nearest(obs.astype(np.float32), x, y, scale),
                    planner=lambda obs: planner_action(obs, bank),
                    bc4=lambda obs: bc_action(obs, previous))
    if fresh:
        rng6 = np.random.default_rng([seed, 543])
        adapters["random4"] = adapters.pop("random")
        adapters["random6"] = lambda obs: rng6.uniform(-1., 1., 6)
    for device, policy in models.items():
        name = "bc6" if fresh else f"bc6_{device}"
        adapters[name] = lambda obs, d=device, p=policy: predict(
            p[0], d, obs.astype(np.float32)[None], p[1], p[2])[0]
    for key, feed in sorted(valid.items()):
        obs = np.array([feed.release, *feed.position, *feed.velocity])
        for method, adapter in adapters.items():
            start = perf_counter()
            action = adapter(obs)
            latency = (perf_counter()-start)*1e6
            yield feed, dict(feed_id=key, method=method, action=None if action is None else action.tolist(),
                             inference_us=latency)


def summarize(rows):
    errors = [r["outcome"]["landing_error_m"] for r in rows if r["outcome"]["landing_error_m"] is not None]
    latency = [r["inference_us"] for r in rows]
    stats = dict(feeds=len(rows), mean_reward=float(np.mean([r["reward"] for r in rows])),
                 landings=len(errors), mean_landing_error_m=float(np.mean(errors)) if errors else None,
                 median_inference_us=float(np.median(latency)), p95_inference_us=float(np.percentile(latency, 95)),
                 withdrawals=sum(r["action"] is None for r in rows),
                 legal_and_recovered=sum(r["success"] for r in rows))
    for field in ("legal_return", "contact", "recovered"):
        stats[field] = sum(r["outcome"][field] for r in rows)
        stats[field+"_rate"] = stats[field]/len(rows)
    return stats


def compare(env, decisions, output, *, fresh=False):
    groups = {}
    batch = []
    with (output/"rollouts.jsonl").open("w") as stream:
        def replay():
            if fresh:
                evaluate(env, batch, allow_failures=True)
            else:
                evaluate(env, batch)
            for _, row in batch:
                stream.write(encode(row)+"\n")
                groups.setdefault(row["method"], []).append(row)
            batch.clear()

        for task in decisions:
            _, row = task
            if fresh and row["action_violation"]:
                row.update(outcome=None, reward=None, success=False)
                stream.write(encode(row)+"\n")
                groups.setdefault(row["method"], []).append(row)
                continue
            batch.append(task)
            if len(batch) == env.nworld:
                replay()
        if batch:
            replay()
    if fresh:
        return groups
    return {name: summarize(rows) for name, rows in groups.items()}


def run(args):
    torch.set_num_threads(1)
    targets = devices(args.device)
    config = json.loads((args.dataset/"config.json").read_text())
    if config["checkpoint"] != CHECKPOINT_SHA256:
        raise ValueError("TWIST checkpoint mismatch")
    feeds, labels = validate(args.dataset)
    data = (*supervised(feeds["train"], labels["train"]),
            *supervised(feeds["validation"], labels["validation"]))
    settings = dict(seed=args.seed, hidden=args.hidden, epochs=args.epochs, patience=args.patience,
                    batch=args.batch, lr=args.lr, weight_decay=args.weight_decay,
                    features=list(FEATURES), dataset=str(args.dataset), panel=config["panel"],
                    train_ids=sorted(labels["train"]), validation_ids=sorted(labels["validation"]))
    args.output.mkdir(parents=True)
    metadata = dict(settings=settings, search=config, torch=str(torch.__version__), numpy=np.__version__,
                    devices=targets, worlds=args.worlds, train_only=args.train_only,
                    validation_feeds=sorted(feeds["validation"])[:args.limit])
    (args.output/"metadata.json").write_text(json.dumps(metadata, indent=2)+"\n")
    models = {}
    summary = {"training": {}}
    for device in targets:
        models[device], summary["training"][device] = train(args.output/device, device, data, settings)
    if not args.train_only:
        bank, previous = baselines(args, config)
        valid = {key: feeds["validation"][key] for key in metadata["validation_feeds"]}
        jobs = decisions(valid, data[:2], models, bank, previous, args.seed)
        start = perf_counter()
        with closing(WarpForehandEnv(args.worlds, reward="shaped")) as env:
            summary["evaluation"] = compare(env, jobs, args.output)
        summary["evaluation_s"] = perf_counter()-start
    (args.output/"summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("runs/phase5d1c2/dev1024"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--evaluate-only", type=Path, metavar="BC6", help="Fresh development evaluation using best.pt")
    parser.add_argument("--metadata", type=Path, help="BC6 metadata.json (defaults to the run directory)")
    parser.add_argument("--manifest", type=Path, help="Replay a saved development manifest including its seed")
    parser.add_argument("--feeds", type=int, help="Fresh development panel size (default 1024)")
    parser.add_argument("--device", choices=["cpu", "cuda", "both"], default="cpu",
                        help="Training and BC inference device. Warp evaluation requires CUDA.")
    parser.add_argument("--seed", type=int, default=54201)
    parser.add_argument("--hidden", nargs="+", type=int, default=[64, 64])
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--worlds", type=int, default=256)
    parser.add_argument("--limit", type=int, help="Limit validation rollouts for smoke runs")
    parser.add_argument("--train-only", action="store_true", help="Skip CUDA Warp evaluation")
    parser.add_argument("--calibration", type=Path, default=Path("runs/phase4c/smoke"))
    parser.add_argument("--previous-dataset", type=Path, default=Path("runs/phase4d/large"))
    parser.add_argument("--policy", type=Path, default=Path("runs/phase4e/full/cpu/best.pt"))
    args = parser.parse_args()
    if (min(args.epochs, args.patience, args.batch, args.worlds, *args.hidden) < 1 or args.seed < 0
            or args.lr <= 0 or args.weight_decay < 0 or args.limit is not None and args.limit < 1):
        parser.error("Require positive sizes and learning rate, nonnegative seed and weight decay")
    if args.evaluate_only:
        if args.train_only or args.limit or args.device == "both" or args.manifest and args.feeds:
            parser.error("Evaluation needs one device and either --feeds or --manifest")
        if args.feeds is not None and args.feeds < 1:
            parser.error("Expected positive feed count")
    elif args.manifest or args.metadata or args.feeds is not None:
        parser.error("Manifest, metadata and fresh feeds require --evaluate-only")
    if not args.train_only and not torch.cuda.is_available():
        parser.error("Warp evaluation requires CUDA. Use --train-only for CPU training alone.")
    if args.evaluate_only:
        from .warp_generalization import benchmark
        result = benchmark(args)
    else:
        result = run(args)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
