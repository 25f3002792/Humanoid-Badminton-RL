"""Six-action demonstration search on fresh full-distribution CUDA feeds."""
import argparse
from contextlib import closing
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from twist_baseline.controller import CHECKPOINT_SHA256
from .cloning import dataset, matrices
from .curriculum import Curriculum
from .demonstrations import calibration, digest, encode, successful
from .env_baselines import bc_action, planner_action
from .generalization import load_policy
from .planner import forecast
from .reachability import checkpoint_rows
from .rewards import ShapedReward
from .spatial import LIMITS
from .warp_env import WarpForehandEnv

METHODS = ("random", "sobol", "hybrid")
ROUND = 16


def panel(seed, count):
    schedule = Curriculum(start="full", validation_seed=seed)
    validation = max(1, round(.2*count))
    jobs = []
    for index in range(count):
        if index < validation:
            feed = schedule.validation_feed("full", index)
            split = "validation"
        else:
            feed = schedule.sample(np.random.default_rng([seed, 5101, index]))
            split = "train"
        jobs.append((f"{split}-{index:06}", feed))
    if len(set(feed for _, feed in jobs)) != count:
        raise ValueError("Duplicate launches")
    return jobs


def rank(row):
    outcome = row["outcome"]
    error = outcome["landing_error_m"]
    return (row["success"], outcome["recovered"], outcome["legal_return"],
            outcome["contact"], row["reward"], -error if error is not None else -np.inf)


def initial_population(feed, obs, size, rng, bank, policy):
    priors = [("fixed", np.zeros(6))]
    if bank is not None:
        action = planner_action(obs, bank)
        if action is not None:
            priors.append(("planner", action))
    if policy is not None:
        priors.append(("bc", bc_action(obs, policy)))
    # Phase 4G release-only spatial heuristic at nominal impact.
    path = forecast(feed)
    target = np.array([np.interp(2.60, path[:, 0], path[:, k]) for k in (2, 3)])
    direction = (target - [-.774, .862])/LIMITS
    direction /= max(1., np.abs(direction).sum())
    sources = priors[:size]
    for i in range(size-len(sources)):
        name, center = priors[(i//2) % len(priors)]
        action = rng.uniform(-1, 1, 6)
        if i % 2 == 0:
            action[:4] = rng.normal(center[:4], .2)
            name = f"{name}_local"
        else:
            name = "uniform"
        if i % 4 == 2:
            action[4:] = direction
            name += "_forecast"
        sources.append((name, action.clip(-1, 1)))
    return sources


def proposals(feed, obs, seed, index, stages, bank, policy):
    """Advance only after all outcomes from the previous generation are available."""
    hybrid = np.random.default_rng([seed, 5104, index])

    def candidates(method, stage, offset, sources):
        for attempt, (source, action) in enumerate(sources, offset):
            yield dict(method=method, stage=stage, attempt=attempt, source=source,
                       action=action.tolist())

    history = []
    for stage, size in enumerate(stages):
        if stage == 0:
            sources = initial_population(feed, obs, size, hybrid, bank, policy)
        else:
            elites = sorted(history, key=rank, reverse=True)[:max(2, len(history)//8)]
            values = np.array([row["action"] for row in elites])
            scale = np.maximum(values.std(axis=0), .12 if stage == 1 else .045)
            samples = hybrid.normal(values.mean(axis=0), scale, (size, 6))
            sources = [("cem", a) for a in samples.clip(-1, 1)]
        outcomes = yield list(candidates("hybrid", stage, len(history), sources))
        history.extend(outcomes)
    budget = sum(stages)
    random = np.random.default_rng([seed, 5102, index])
    uniform = random.uniform(-1, 1, (budget, 6))
    yield list(candidates("random", 0, 0, (("uniform", a) for a in uniform)))
    sobol_seed = int(np.random.SeedSequence([seed, 5103, index]).generate_state(1)[0])
    engine = torch.quasirandom.SobolEngine(6, scramble=True, seed=sobol_seed)
    points = engine.draw(budget, dtype=torch.float64).numpy()*2-1
    yield list(candidates("sobol", 0, 0, (("sobol", a) for a in points)))


def failure_population(history, size, rng):
    contacts = [r for r in history if r["outcome"]["contact"]]
    if contacts:
        anchors = sorted(contacts, key=rank, reverse=True)[:4]
        source = "amplitude_wrist"
        scale = [.04, .04, .22, .32, .04, .04]
    else:
        near = [r for r in history if r["outcome"]["min_miss_m"] is not None
                and r["outcome"]["min_miss_m"] < ShapedReward.near_radius_m]
        anchors = sorted(near, key=lambda r: r["outcome"]["min_miss_m"])[:4]
        source = "timing_spatial"
        scale = [.23, .06, .04, .04, .35, .35]
    # Retain global draws even when the closest approach is a poor local optimum.
    actions = rng.uniform(-1, 1, (size, 6))
    local = 3*size//4 if anchors else 0
    for i in range(local):
        center = anchors[i % len(anchors)]["action"]
        actions[i] = rng.normal(center, scale).clip(-1, 1)
    return [(source if i < local else "uniform", a) for i, a in enumerate(actions)]


def adaptive(feed, obs, seed, index, limit, bank, policy):
    rng = np.random.default_rng([seed, 5105, index])
    history = []
    while len(history) < limit:
        size = min(ROUND, limit-len(history))
        hits = [r for r in history if r["success"]]
        if hits:
            elites = sorted(hits, key=rank, reverse=True)[:max(2, len(hits)//4)]
            values = np.array([r["action"] for r in elites])
            samples = rng.normal(values.mean(0), values.std(0).clip(min=.045), (size, 6))
            sources = [("cem", a) for a in samples.clip(-1, 1)]
        elif not history:
            sources = initial_population(feed, obs, size, rng, bank, policy)
        elif len(history) < 64:
            sources = [("uniform", a) for a in rng.uniform(-1, 1, (size, 6))]
        else:
            sources = failure_population(history, size, rng)
        rows = [dict(method="adaptive", stage=len(history)//ROUND, attempt=len(history)+i,
                     source=name, action=action.tolist()) for i, (name, action) in enumerate(sources)]
        results = yield rows
        history.extend(results)
        if hits:
            return


def evaluate(env, tasks, *, allow_failures=False):
    """Pad the last graph replay and discard every padding result."""
    n = len(tasks)
    padded = tasks + [tasks[-1]]*(env.nworld-n)
    env.reset(options={"feed": [feed for feed, _ in padded]})
    actions = [row["action"] for _, row in padded]
    abstain = [action is None for action in actions]
    if any(abstain):
        swings = np.array([np.zeros(6) if action is None else action for action in actions])
        _, reward, _, _, info = env.step(swings, abstain=abstain)
    else:
        _, reward, _, _, info = env.step(np.array(actions))
    fields = {k: v for k, v in info.items() if isinstance(v, torch.Tensor) and v.ndim == 1}
    fields["reward"] = reward
    keys = list(fields)
    results = torch.stack([v.double() for v in fields.values()], 1)[:n].cpu().numpy()
    for (_, row), result in zip(tasks, results, strict=True):
        outcome = {}
        for key, value in zip(keys, result, strict=True):
            if fields[key].dtype == torch.bool:
                outcome[key] = bool(value)
            else:
                outcome[key] = float(value) if np.isfinite(value) else None
        score = outcome.pop("reward")
        if not allow_failures and (not outcome["valid"] or outcome["truncated"] or score is None):
            raise RuntimeError("Incomplete Warp rollout")
        row.update(outcome=outcome, reward=score, success=successful(outcome))


def search_group(env, jobs, start, args, bank, policy, method=None):
    records, streams = [], []
    for index, (key, feed) in enumerate(jobs, start):
        obs = [feed.release, *feed.position, *feed.velocity]
        records.append(dict(feed_id=key, split=key.split("-")[0], observation=obs, candidates=[]))
        if method == "adaptive":
            streams.append(adaptive(feed, obs, args.seed, index, args.max_budget, bank, policy))
        else:
            streams.append(proposals(feed, obs, args.seed, index, args.stages, bank, policy))
    active = [(record, feed, stream, next(stream))
              for record, (_, feed), stream in zip(records, jobs, streams, strict=True)]
    batches = 0
    while active:
        tasks = []
        for record, feed, _, rows in active:
            record["candidates"].extend(rows)
            tasks.extend((feed, row) for row in rows)
        for offset in range(0, len(tasks), env.nworld):
            evaluate(env, tasks[offset:offset+env.nworld])
            batches += 1
        pending = []
        for record, feed, stream, rows in active:
            if method == "hybrid" and rows[0]["stage"] == len(args.stages)-1:
                continue
            try:
                pending.append((record, feed, stream, stream.send(rows)))
            except StopIteration:
                pass
        active = pending
    return records, batches


def feed_metrics(metadata, method, rows, limit):
    first = next((r["attempt"]+1 for r in rows if r["success"]), None)
    expected = limit
    if method == "adaptive" and first is not None:
        expected = min(limit, ((first-1)//ROUND+2)*ROUND)
    if [r["attempt"] for r in rows] != list(range(expected)):
        raise ValueError("Incomplete search")
    winner = max(rows, key=rank)
    return dict(**metadata, method=method, budget=len(rows), first_success=first,
                expert_reward=winner["reward"] if first else None,
                expert_landing_error_m=winner["outcome"]["landing_error_m"] if first else None,
                best_reward=winner["reward"])


def method_stats(feeds, rewards, seconds=None):
    experts = [r for r in feeds if r["first_success"] is not None]
    count = len(rewards)
    stats = dict(feeds=len(feeds), solved=len(experts), candidates=count,
                 mean_budget=count/len(feeds), coverage=len(experts)/len(feeds),
                 mean_reward=sum(rewards)/count,
                 mean_best_reward=sum(r["best_reward"] for r in feeds)/len(feeds),
                 mean_expert_reward=np.mean([r["expert_reward"] for r in experts]) if experts else None,
                 median_first_success=np.median([r["first_success"] for r in experts]) if experts else None)
    if seconds:
        stats.update(seconds=seconds, candidates_s=count/seconds, feeds_s=len(feeds)/seconds)
    return stats


def export(output, groups, budgets):
    summary = {}
    metrics = []
    rewards = {}
    times = {method: 0. for method in budgets}
    seconds = peak_torch = peak_device = 0.
    count = batches = 0
    with (output/"candidates.jsonl").open("w") as trials, (output/"successes.jsonl").open("w") as hits, (
            output/"experts.jsonl").open("w") as experts, (output/"feeds.jsonl").open("w") as report:
        for group in groups:
            seconds += group["seconds"]
            count += len(group["records"])
            batches += group["batches"]
            peak_torch = max(peak_torch, group["peak_torch_mib"])
            peak_device = max(peak_device, group["device_used_mib"])
            for method, elapsed in group.get("method_seconds", {}).items():
                times[method] += elapsed
            for record in group["records"]:
                metadata = {k: v for k, v in record.items() if k != "candidates"}
                split = summary.setdefault(record["split"], {})
                best = None
                for method, limit in budgets.items():
                    rows = [r for r in record["candidates"] if r["method"] == method]
                    entry = feed_metrics(metadata, method, rows, limit)
                    metrics.append(entry)
                    report.write(encode(entry)+"\n")
                    stats = split.setdefault(method, dict(successes=0))
                    values = rewards.setdefault((record["split"], method), [])
                    for row in rows:
                        line = encode(dict(**metadata, **row))+"\n"
                        trials.write(line)
                        values.append(row["reward"])
                        if row["success"]:
                            hits.write(line)
                            stats["successes"] += 1
                            if best is None or rank(row) > rank(best):
                                best = row
                if best:
                    experts.write(encode(dict(**metadata, **best))+"\n")
                split["experts"] = split.get("experts", 0) + int(best is not None)
    totals = {}
    for method in budgets:
        values = []
        for name, split in summary.items():
            stats = split[method]
            subset = [r for r in metrics if r["method"] == method and r["split"] == name]
            stats.update(method_stats(subset, rewards[name, method]))
            stats["success_rate"] = stats["successes"]/stats["candidates"]
            values.extend(rewards[name, method])
        totals[method] = method_stats([r for r in metrics if r["method"] == method], values, times[method])
        totals[method]["successes"] = sum(split[method]["successes"] for split in summary.values())
        totals[method]["success_rate"] = totals[method]["successes"]/len(values)
    candidates = sum(r["budget"] for r in metrics)
    summary.update(feeds=count, candidates=candidates, methods=totals, seconds=seconds,
                   candidates_s=candidates/seconds, feeds_s=count/seconds,
                   batches=batches, peak_torch_mib=peak_torch, sampled_device_used_mib=peak_device)
    (output/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    return summary


def run(args):
    bank = calibration(args.calibration) if args.calibration else None
    policy = None
    if args.policy is not None:
        train, labels, _, _ = dataset(args.dataset)
        policy = load_policy(args.policy, args.dataset, matrices(train, labels))
    jobs = panel(args.seed, args.feeds)
    methods = {"original": METHODS, "adaptive": ("adaptive",), "paired": ("adaptive", "hybrid"),
               "hybrid": ("hybrid",)}[args.mode]
    budgets = {m: args.max_budget if m == "adaptive" else sum(args.stages) for m in methods}
    width = max(1, args.batch // max(args.stages))
    if "adaptive" in methods:
        width = max(1, 2*args.batch//ROUND)
    launches = [(key, vars(feed)) for key, feed in jobs]
    config = dict(version=1, seed=args.seed, feeds=args.feeds, stages=args.stages,
                  batch=args.batch, trials=(args.feeds+width-1)//width,
                  checkpoint=CHECKPOINT_SHA256, calibration=bank[-1] if bank is not None else None,
                  policy=digest(args.policy.read_bytes()) if policy is not None else None,
                  methods=list(methods), reward="shaped", torch=torch.__version__, numpy=np.__version__,
                  panel=digest(encode(launches).encode()))
    if "adaptive" in methods:
        config.update(version=2, max_budget=args.max_budget)
    elif args.mode == "hybrid":
        config.update(version=3, mode=args.mode)
    completed = 0
    for i, group in enumerate(checkpoint_rows(args.output, config, args.resume)):
        expected = jobs[i*width:(i+1)*width]
        if ([r["feed_id"] for r in group["records"]] != [key for key, _ in expected]
                or group["sha256"] != digest(encode(group["records"]).encode())):
            raise ValueError("Invalid progress record")
        completed += 1
    if completed < config["trials"]:
        torch.cuda.reset_peak_memory_stats()
        with closing(WarpForehandEnv(args.batch, reward="shaped")) as env, (
                args.output/"progress.jsonl").open("a") as log:
            for i in range(completed, config["trials"]):
                start = perf_counter()
                offset = i*width
                chunk = jobs[offset:offset+width]
                times = {}
                if args.mode == "original":
                    records, batches = search_group(env, chunk, offset, args, bank, policy)
                else:
                    records = []
                    batches = 0
                    for method in methods:
                        before = perf_counter()
                        results, steps = search_group(env, chunk, offset, args, bank, policy, method)
                        times[method] = perf_counter()-before
                        batches += steps
                        if not records:
                            records = results
                        else:
                            for record, result in zip(records, results, strict=True):
                                record["candidates"].extend(result["candidates"])
                free, total = torch.cuda.mem_get_info()
                group = dict(records=records, seconds=perf_counter()-start, batches=batches, method_seconds=times,
                             peak_torch_mib=torch.cuda.max_memory_allocated()/2**20,
                             device_used_mib=(total-free)/2**20, sha256=digest(encode(records).encode()))
                log.write(encode(group)+"\n")
                log.flush()
                print(f"{offset+len(records)}/{args.feeds} feeds saved", flush=True)
    return export(args.output, checkpoint_rows(args.output, config, True), budgets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--feeds", type=int, default=256)
    parser.add_argument("--seed", type=int, default=54101)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--mode", choices=("original", "adaptive", "paired", "hybrid"), default="original",
                        help="Paired runs adaptive and fixed-budget hybrid on the same releases")
    parser.add_argument("--max-budget", type=int, default=256, help="Adaptive cap including refinement")
    parser.add_argument("--stages", type=int, nargs=3, default=[64, 32, 32],
                        metavar=("INITIAL", "REFINE", "FINAL"))
    parser.add_argument("--calibration", type=Path, default=Path("runs/phase4c/smoke"))
    parser.add_argument("--dataset", type=Path, default=Path("runs/phase4d/large"))
    parser.add_argument("--policy", type=Path, default=Path("runs/phase4e/full/cpu/best.pt"))
    parser.add_argument("--no-planner", dest="calibration", action="store_const", const=None)
    parser.add_argument("--no-bc", dest="policy", action="store_const", const=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.mode in ("adaptive", "paired") and args.max_budget < 32:
        parser.error("Adaptive search requires room for 16 initial and 16 refinement candidates")
    if args.feeds < 2 or args.seed < 0 or min(args.batch, *args.stages) < 1:
        parser.error("Require at least two feeds, nonnegative seed and positive batch and stage sizes")
    print(json.dumps(run(args), indent=2))


if __name__ == "__main__":
    main()
