"""Evaluate both reward functions on the same physical validation outcomes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path

from . import env_smoke as baselines  # one CPU thread per worker
import numpy as np

from .curriculum import Curriculum, STAGES
from .env import ForehandEnv
from .env_baselines import bc_action, fixed_action, planner_action, random_action
from .rewards import SparseReward

METHODS = ("fixed", "random", "bc", "planner")


def compare(job):
    stage, index, feed, seed = job
    rng = np.random.default_rng([seed, 503, STAGES.index(stage), index])
    adapters = (fixed_action, lambda obs: random_action(obs, rng),
                lambda obs: bc_action(obs, baselines.policy),
                lambda obs: planner_action(obs, baselines.bank))
    rows = []
    with ForehandEnv(weights=baselines.benchmark.weights, reward="shaped") as env:
        for method, adapter in zip(METHODS, adapters, strict=True):
            obs, _ = env.reset(options={"feed":feed})
            action = adapter(obs)
            _, shaped, done, truncated, info = env.withdraw() if action is None else env.step(action)
            if not done or truncated:
                raise RuntimeError("Expected a complete rollout")
            rows.append(dict(stage=stage, index=index, method=method, feed=vars(feed),
                             sparse=SparseReward()(info), shaped=shaped, **info))
    return rows


def summarize(rows):
    return {m:dict(n=len(group), **{k:float(np.mean([r[k] for r in group]))
                  for k in ("sparse", "shaped", "contact", "legal_return", "recovered", "fall", "abstained")})
            for m in METHODS if (group := [r for r in rows if r["method"] == m])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-stage", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=51)
    args = parser.parse_args()
    if args.per_stage < 1 or args.workers < 1 or args.seed < 0:
        parser.error("Expected positive counts and a nonnegative seed")
    panel = Curriculum(validation_seed=args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    jobs = ((s, i, panel.validation_feed(s, i), args.seed) for s in STAGES for i in range(args.per_stage))
    rows = []
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn"),
                             initializer=baselines.setup) as pool, (args.output/"episodes.jsonl").open("w") as log:
        for batch in pool.map(compare, jobs):
            for row in batch:
                log.write(json.dumps(row, allow_nan=False)+"\n")
            log.flush()
            rows.extend(batch)
    summary = dict(seed=args.seed, per_stage=args.per_stage, episodes=len(rows), methods=summarize(rows),
                   stages={s:summarize([r for r in rows if r["stage"] == s]) for s in STAGES})
    (args.output/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    for method, values in summary["methods"].items():
        print(f"{method}  sparse {values['sparse']:.3f}  shaped {values['shaped']:.3f}")


if __name__ == "__main__":
    main()
