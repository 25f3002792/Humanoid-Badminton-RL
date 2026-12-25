"""Four-process headless Gym throughput and direct physical parity check."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import time

from . import clone_benchmark as benchmark  # set BLAS thread limits before torch
import numpy as np

from .cloning import dataset, matrices
from .demo import contact_feed
from .demonstrations import calibration
from .env import ForehandEnv
from .env_baselines import fixed_action, random_action, bc_action, planner_action
from .experiment import run
from .generalization import fresh_feeds, load_policy
from .planner import Motion, branch_time
from .reachability import measurements
from .reference import Forehand
from .spatial import SpatialForehand


def setup(barrier=None):
    global data, policy, bank
    benchmark.setup_worker("cpu")
    directory = Path("runs/phase4d/large")
    feeds, labels, _, _ = dataset(directory)
    data = matrices(feeds, labels)
    policy = load_policy(Path("runs/phase4e/full/cpu/best.pt"), directory, data)
    bank = calibration(Path("runs/phase4c/smoke"))
    if bank[-1] != json.loads((directory/"config.json").read_text())["calibration_sha256"]:
        raise ValueError("Calibration mismatch")
    if barrier is not None:
        barrier.wait(timeout=240)


def compare(job):
    i, feed, seed = job
    # decisions() numbers feeds from zero. Give each independent call its own seed.
    seed += i
    actions = dict(fixed=fixed_action,
                   random=lambda obs: random_action(obs, np.random.default_rng([seed, 0])),
                   cpu=lambda obs: bc_action(obs, policy),
                   scored=lambda obs: planner_action(obs, bank),
                   spatial=lambda obs: np.array([.5, 0., 0., .5, -.75, .25]))
    env = ForehandEnv(weights=benchmark.weights)
    rows = {}
    start = time.perf_counter()
    try:
        for method, adapter in actions.items():
            obs, _ = env.reset(options={"feed":feed})
            action = adapter(obs)
            terminal, reward, done, truncated, info = env.withdraw() if action is None else env.step(action)
            if not done or truncated or not env.observation_space.contains(terminal):
                raise RuntimeError("Invalid episode completion")
            rows[method] = dict(feed=i, method=method, reward=reward, **info)
    finally:
        env.close()
    end = time.perf_counter()
    direct = {meta["method"]:motion for meta, (_, motion) in benchmark.decisions(
        {i:feed}, {}, {"cpu":policy}, data, bank, seed)
        if meta["method"] in actions}
    direct["spatial"] = Motion(branch_time(feed.release),
                               SpatialForehand(Forehand(60,1,1,5), -.0375, .015))
    for method, row in rows.items():
        motion = direct[method]
        expected = measurements(run(None, "contact", feed=feed, weights=benchmark.weights,
                                    swing_reference=motion))
        diff = [k for k in expected if row[k] != expected[k]]
        if diff or row["abstained"] != (motion.swing is None):
            raise RuntimeError(f"Feed {i} {method} parity failure: {diff}")
    return start, end, list(rows.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=50)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    fresh, _ = fresh_feeds(2, args.seed, set())
    feeds = [contact_feed("nominal"), contact_feed("wide"), *fresh.values()]
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(4)
    with ProcessPoolExecutor(4, mp_context=ctx, initializer=setup, initargs=(barrier,)) as pool:
        results = list(pool.map(compare, [(i, f, args.seed) for i, f in enumerate(feeds)]))
    seconds = max(end for _, end, _ in results) - min(start for start, _, _ in results)
    rows = [row for _, _, group in results for row in group]
    summary = dict(seed=args.seed, workers=4, feeds=[vars(f) for f in feeds], episodes=len(rows),
                   seconds=seconds, episodes_s=len(rows)/seconds, matched=len(rows),
                   falls=sum(r["fall"] for r in rows), recovered=sum(r["recovered"] for r in rows))
    (args.output/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    (args.output/"episodes.jsonl").write_text("".join(json.dumps(row, allow_nan=False)+"\n" for row in rows))
    print(f"{len(rows)} matches, {len(rows)/seconds:.3f} Gym episodes/s")


if __name__ == "__main__":
    main()
