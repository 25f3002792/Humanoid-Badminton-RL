"""Train bounded policies and compare them on paired validation rollouts."""
import os

# Set before NumPy, MuJoCo or Torch import, including spawned workers.
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np
import torch

from twist_baseline.controller import FrozenPolicy
from .cloning import (FEATURES, LOW, HIGH, dataset, decode, encode, features, matrices,
                      nearest, predict, train)
from .demonstrations import calibration, digest, encode as json_line, rollout
from .planner import Motion, branch_time, plan
from .reference import BOUNDS, Forehand


def devices(name):
    if name == "auto":
        return ["cuda" if torch.cuda.is_available() else "cpu"]
    if name in ("cuda", "both") and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA unavailable")
    return ["cpu", "cuda"] if name == "both" else [name]


def decisions(valid, labels, models, data, bank, seed):
    train_x, train_y = data[:2]
    scale = train_x.std(axis=0).clip(min=1e-6)
    for i, (key, feed) in enumerate(valid.items()):
        branch = branch_time(feed.release)
        rng = np.random.default_rng([seed, i])
        for name in ("fixed", "random", "nearest", "scored", *models):
            start = time.perf_counter()
            if name == "fixed":
                action = Forehand()
            elif name == "random":
                action = Forehand(*rng.uniform(LOW, HIGH))
            elif name == "nearest":
                action = decode(nearest(features(feed), train_x, train_y, scale))
            elif name == "scored":
                action = plan(feed, bank[0], bank[1]).motion.swing
            else:
                model, mean, std = models[name]
                action = decode(predict(model, name, features(feed)[None], mean, std)[0])
            latency = (time.perf_counter()-start)*1000
            error = None
            if key in labels and action is not None:
                error = float(np.mean((encode(action)-encode(labels[key]))**2))
            info = dict(method=name, feed_id=key, inference_ms=latency, action_mse=error,
                        action=vars(action) if action else None, branch_s=branch)
            yield info, (feed, Motion(branch, action))


def setup_worker(device):
    global weights
    torch.set_num_threads(1)
    weights = FrozenPolicy(device=device)


def simulate(job):
    return rollout(*job, weights)


def warmup(barrier):
    # One task must reach the barrier per process before timed work.
    barrier.wait(timeout=180)


def evaluate(jobs, workers, twist_device, compare):
    counts = [1, 2, 4] if compare else []
    size = max([workers, *counts])
    if twist_device == "cuda" and size != 1:
        raise ValueError("Use one CUDA TWIST worker to limit independent GPU contexts")
    results = {}
    with ExitStack() as stack:
        if size == 1:
            setup_worker(twist_device)
            def batch(items):
                return list(map(simulate, items))
        else:
            ctx = mp.get_context("spawn")
            manager = stack.enter_context(ctx.Manager())
            pool = stack.enter_context(ProcessPoolExecutor(size, mp_context=ctx,
                                       initializer=setup_worker, initargs=(twist_device,)))
            list(pool.map(warmup, [manager.Barrier(size)]*size))
            def batch(items):
                return list(pool.map(simulate, items))

        def timed(items, n):
            start = time.perf_counter()
            out = []
            for i in range(0, len(items), n):
                out.extend(batch(items[i:i+n]))
            seconds = time.perf_counter()-start
            return out, dict(episodes=len(items), seconds=seconds, episodes_s=len(items)/seconds)

        sample = jobs[:4]
        reference = None
        for count in counts:
            outcomes, results[count] = timed(sample, count)
            if reference is not None and outcomes != reference:
                raise RuntimeError("Rollouts changed with concurrency")
            reference = outcomes
        outcomes, overall = timed(jobs[len(sample):] if compare else jobs, workers)
        return (reference or [])+outcomes, dict(concurrency=results, remaining=overall)


def summarize(rows):
    result = {}
    for name in dict.fromkeys(r["method"] for r in rows):
        group = [r for r in rows if r["method"] == name]
        errors = [r["action_mse"] for r in group if r["action_mse"] is not None]
        result[name] = dict(feeds=len(group), contacts=sum(r["contact"] for r in group),
                            contact_rate=float(np.mean([r["contact"] for r in group])),
                            legal_return_rate=float(np.mean([r["legal_return"] for r in group])),
                            legal=sum(r["legal_return"] for r in group), falls=sum(r["fall"] for r in group),
                            recovered=sum(r["recovered"] for r in group),
                            labelled_predictions=len(errors),
                            normalized_rmse=float(np.sqrt(np.mean(errors))) if errors else None,
                            mean_inference_ms=float(np.mean([r["inference_ms"] for r in group])))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("runs/phase4d/large"))
    parser.add_argument("--calibration", type=Path, default=Path("runs/phase4c/smoke"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda", "both", "auto"], default="auto")
    parser.add_argument("--twist-device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--benchmark-workers", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--seed", type=int, default=45)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.limit if args.limit is not None else 1)<1 or args.seed<0:
        parser.error("Use positive budgets and a nonnegative seed")
    if args.twist_device == "cuda" and (args.workers != 1 or args.benchmark_workers):
        parser.error("Use one worker with CUDA TWIST")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    targets = devices(args.device)
    train_feeds, train_y, valid, valid_y = dataset(args.dataset)
    data = (*matrices(train_feeds, train_y), *matrices(valid, valid_y))
    bank = calibration(args.calibration)
    if bank[-1] != json.loads((args.dataset/"config.json").read_text())["calibration_sha256"]:
        raise ValueError("Mismatched calibration")
    settings = dict(seed=args.seed, epochs=args.epochs, patience=args.patience, lr=.003,
                    dataset=digest((args.dataset/"checksums.json").read_bytes()),
                    features=list(FEATURES), bounds={k:list(v) for k,v in BOUNDS.items()})
    args.output.mkdir(parents=True, exist_ok=args.resume)
    config = dict(settings=settings, devices=targets, workers=args.workers, twist=args.twist_device,
                  limit=args.limit, benchmark_workers=args.benchmark_workers,
                  train_labels=len(train_y), train_unsolved=len(train_feeds)-len(train_y),
                  validation_labels=len(valid_y), validation_unsolved=len(valid)-len(valid_y))
    manifest = args.output/"config.json"
    if args.resume and json.loads(manifest.read_text()) != config:
        raise ValueError("Resume configuration mismatch")
    manifest.write_text(json.dumps(config, indent=2)+"\n")
    models = {d:train(args.output/d, d, data, settings, args.resume) for d in targets}
    selected = dict(list(valid.items())[:args.limit])
    info, jobs = zip(*decisions(selected, valid_y, models, data, bank, args.seed))
    outcomes, throughput = evaluate(jobs, args.workers, args.twist_device, args.benchmark_workers)
    rows = [dict(**meta, **result) for meta, result in zip(info, outcomes, strict=True)]
    (args.output/"rollouts.jsonl").write_text("".join(json_line(r)+"\n" for r in rows))
    summary = dict(methods=summarize(rows), throughput=throughput)
    (args.output/"summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
