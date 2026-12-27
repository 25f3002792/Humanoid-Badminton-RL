"""Paired development rollouts. Run with python -m g1_badminton.task_parity."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import json
import multiprocessing
from pathlib import Path

import mujoco
import numpy as np
import torch

from .curriculum import Curriculum, STAGES
from .env import ForehandEnv
from .generalization_report import category
from .reachability import checkpoint
from .reference import BOUNDS
from .shuttle import Feed

ACTION_KEYS = (*BOUNDS, "lateral_m", "vertical_m")
OBS_KEYS = ("time", "x", "y", "z", "vx", "vy", "vz")
LABELS = ("contact", "net_event", "net_clear", "landing_region", "legal_landing",
          "legal_return", "fall", "recovered", "terminated", "truncated", "outcome")
CONTACT = ("contact_s", "contact_x_m", "racket_speed_m_s", "surface_speed_m_s",
           "normal_x", "normal_y", "normal_z")
LANDING = ("landing_s", "landing_x_m", "landing_y_m", "landing_error_m")
RECOVERY = ("recovery_min_height_m", "recovery_max_tilt_deg", "recovery_xy_excursion_m")
METRICS = (*CONTACT, *LANDING, *RECOVERY, "net_s", "clearance_m", "min_miss_m",
           "seconds", "stroke_slip_m_s", "saturation_fraction", "branch_s")


@dataclass(frozen=True)
class Case:
    index: int
    stage: str
    kind: str
    feed: Feed
    action: tuple
    seconds: float


def design(seed, count):
    """Index-local streams keep pairs independent of scheduling and batch size."""
    random_stage = 0
    for i in range(count):
        # Keep the three outcome probes on the fixed launch. Rotate the other
        # stages through the remaining slots, including the time limit.
        slot = i % 10
        probe = {0: "nominal", 5: "net_failure", 6: "miss"}.get(slot)
        if probe:
            stage = STAGES[0]
        else:
            stage = STAGES[1 + random_stage % (len(STAGES)-1)]
            random_stage += 1
        feeds, actions = np.random.SeedSequence([seed, i]).spawn(2)
        feed = Curriculum(start=stage).sample(np.random.default_rng(feeds))
        rng = np.random.default_rng(actions)
        kind = probe or {2: "boundary", 4: "boundary", 9: "short_limit"}.get(slot, "randomized")
        if kind == "randomized" or kind == "short_limit":
            action = rng.uniform(-1, 1, 6)
        elif kind == "boundary":
            action = rng.choice([-1., 1.], 6)
        else:
            action = np.zeros(6)
            if kind == "net_failure":
                action[0] = .5
            elif kind == "miss":
                action[0] = 1.
        yield Case(i, stage, kind, feed, tuple(action), 2.5 if kind == "short_limit" else 6.)


def init_cpu():
    global environments
    torch.set_num_threads(1)
    environments = {s: ForehandEnv(max_seconds=s, reward="shaped") for s in (2.5, 6.)}


def cpu_step(case):
    env = environments[case.seconds]
    obs, _ = env.reset(options={"feed": case.feed})
    final, reward, terminated, truncated, info = env.step(case.action)
    # A ground crossing stops the scalar shuttle at its interpolated event time.
    info["landing_s"] = final[0] if info["landing_region"] else None
    info["action"] = [info["action"][key] for key in ACTION_KEYS]
    return record(obs, final, reward, terminated, truncated, info)


def record(initial, final, reward, terminated, truncated, info):
    bad = []

    def number(key, value):
        if value is None:
            return None
        if not np.isfinite(value):
            bad.append(key)
            return None
        return float(value)

    values = {key: number(key, info[key]) for key in METRICS}
    for name, vector, keys in (("initial", initial, OBS_KEYS), ("final", final, OBS_KEYS),
                               ("action", info["action"], ACTION_KEYS)):
        for key, x in zip(keys, vector, strict=True):
            values[f"{name}.{key}"] = number(f"{name}.{key}", x)
    values["reward"] = number("reward", reward)
    for key, x in info["reward_components"].items():
        values["reward."+key] = number("reward."+key, x)
    result = dict(values=values, nonfinite=bad, warnings=info["warnings"],
                  terminated=bool(terminated), truncated=bool(truncated),
                  landing_region=info["landing_region"], net_event=info["net_s"] is not None)
    for key in ("contact", "net_clear", "legal_landing", "legal_return", "fall", "recovered"):
        result[key] = bool(info[key])
    result["outcome"] = "truncated" if truncated else category(dict(info, abstain=False))
    return result


def gpu_record(initial, final, reward, terminated, truncated, info):
    from .warp_shuttle import NO_LANDING, OWN, OPPONENT, OUT

    region = {NO_LANDING: None, OWN: "own", OPPONENT: "opponent", OUT: "out"}
    info["landing_region"] = region[info["landing_region"]]
    if not info["valid"]:
        raise RuntimeError("Inactive row in paired batch")
    # Only the documented +inf sentinels are missing measurements.
    if not info["contact"] and info["contact_s"] == np.inf:
        info.update(dict.fromkeys(CONTACT))
    if info["net_s"] == np.inf:
        info.update(net_s=None, clearance_m=None)
    if info["landing_region"] is None and info["landing_s"] == info["landing_error_m"] == np.inf:
        info.update(dict.fromkeys(LANDING))
    if info["seconds"] < 5 and info["recovery_min_height_m"] == np.inf:
        info.update(dict.fromkeys(RECOVERY))
    if info["min_miss_m"] == np.inf and info["seconds"] <= initial[0]:
        info["min_miss_m"] = None
    row = record(initial, final, reward, terminated, truncated, info)
    if not info["finite"]:
        row["nonfinite"].append("robot")
    return row


def gpu_batch(env, cases):
    # Duplicate only the last input for unused graph slots. Exclude padding from statistics.
    batch = cases + [cases[-1]]*(env.nworld-len(cases))
    options = {"feed": [c.feed for c in batch]}
    initial, _ = env.reset(options=options)
    actions = torch.tensor([c.action for c in batch], device=env.device, dtype=torch.float64)
    final, reward, terminated, truncated, info = env.step(actions)
    terms = info.pop("reward_components")
    columns = {k: v.tolist() for k, v in info.items()}
    components = {k: v.tolist() for k, v in terms.items()}
    env.reset(options=options)
    exact = all(torch.equal(field, saved) for field, saved in
                zip(env._robot_state(), env._prefix, strict=True))
    rows = []
    for i, args in enumerate(zip(initial.tolist(), final.tolist(), reward.tolist(),
                                 terminated.tolist(), truncated.tolist(), strict=True)):
        fields = {k: v[i] for k, v in columns.items()}
        fields["reward_components"] = {k: v[i] for k, v in components.items()}
        row = gpu_record(*args, fields)
        if i < len(cases):
            rows.append(row)
        elif row["warnings"] or row["nonfinite"]:
            raise RuntimeError(f"Invalid padded world {i}: {row}")
    return rows, exact


def compare(case, cpu, gpu, exact):
    a, b = cpu["values"], gpu["values"]
    errors = {}
    missing = []
    for key in sorted(a.keys() | b.keys()):
        if key not in a or key not in b or (a[key] is None) != (b[key] is None):
            missing.append(key)
        elif a[key] is not None:
            errors[key] = abs(a[key]-b[key])
    mismatches = [key for key in LABELS if cpu[key] != gpu[key]]
    inputs_ok = (all(errors.get("initial."+k) == 0 for k in OBS_KEYS)
                 and errors.get("branch_s") == 0
                 and all(errors.get("action."+k, np.inf) <= 1e-14 for k in ACTION_KEYS))
    return dict(**asdict(case), cpu=cpu, gpu=gpu, checkpoint_exact=exact,
                inputs_ok=inputs_ok, mismatches=mismatches, missing=missing, errors=errors)


def statistics(rows):
    metrics = {}
    for key in sorted(set().union(*(r["errors"] for r in rows))):
        pairs = [(r["errors"][key], r["index"]) for r in rows if key in r["errors"]]
        errors = [v for v, _ in pairs]
        p50, p95, p99 = np.percentile(errors, [50, 95, 99])
        worst, index = max(pairs)
        metrics[key] = dict(n=len(pairs), mae=float(np.mean(errors)), p50=p50, p95=p95,
                            p99=p99, max=worst, worst_index=index)
    n = len(rows)
    agreement = {k: sum(k not in r["mismatches"] for r in rows)/n for k in LABELS}
    outcomes = {side: dict(Counter(r[side]["outcome"] for r in rows)) for side in ("cpu", "gpu")}
    rewards = {side: [r[side]["values"]["reward"] for r in rows] for side in outcomes}
    confusion = Counter(f"{r['cpu']['outcome']} -> {r['gpu']['outcome']}" for r in rows)
    return dict(n=n, outcomes=outcomes, agreement=agreement, confusion=dict(confusion),
                joint_agreement=sum(not r["mismatches"] for r in rows)/n,
                mean_reward={k: np.mean(v) if None not in v else None for k, v in rewards.items()},
                absolute_errors=metrics)


def summarize(rows):
    overall = statistics(rows)
    nonfinite = sum(len(r[s]["nonfinite"]) for r in rows for s in ("cpu", "gpu"))
    overflows = sum(bool(r["gpu"]["warnings"]) for r in rows)
    reward = overall["absolute_errors"].get("reward", {})
    nominal = [r["errors"] for r in rows if r["kind"] == "nominal"]
    checks = dict(outcome_agreement=overall["agreement"]["outcome"] >= .99,
                  reward_mae=reward.get("n") == len(rows) and reward["mae"] <= .05,
                  nominal_trajectory=all(e.get("reward", np.inf) < .01 and
                                         all(e.get("final."+k, np.inf) <= .005 for k in OBS_KEYS)
                                         for e in nominal),
                  finite=nonfinite == 0, no_overflow=overflows == 0,
                  checkpoint_exact=all(r["checkpoint_exact"] for r in rows),
                  inputs=all(r["inputs_ok"] for r in rows))
    return dict(overall=overall, nonfinite=nonfinite, overflow_worlds=overflows,
                checks=checks, passed=all(checks.values()),
                mismatched_indices=[r["index"] for r in rows if r["mismatches"] or r["missing"]],
                stages={stage: statistics([r for r in rows if r["stage"] == stage])
                        for stage in STAGES if any(r["stage"] == stage for r in rows)},
                cases=dict(Counter(r["kind"] for r in rows)))


def run(output, episodes, seed, workers, batch, resume=False):
    from .warp_env import WarpForehandEnv

    config = dict(version=1, trials=episodes, seed=seed, batch=batch, reward="shaped",
                  numpy=np.__version__, torch=torch.__version__, mujoco=mujoco.__version__)
    jobs = sorted(design(seed, episodes), key=lambda c: -c.seconds)
    rows = checkpoint(output, config, resume)
    for row, case in zip(rows, jobs):
        if any(row[k] != v for k, v in json.loads(json.dumps(asdict(case))).items()):
            raise ValueError("Saved pair differs from seeded design")
    print(f"{len(rows)}/{episodes} paired episodes complete", flush=True)
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=init_cpu) as pool, (output/"progress.jsonl").open("a") as log:
        for seconds in (6., 2.5):
            pending = [c for c in jobs[len(rows):] if c.seconds == seconds]
            if not pending:
                continue
            width = min(batch, len(pending))
            env = None
            try:
                for start in range(0, len(pending), width):
                    cases = pending[start:start+width]
                    futures = [pool.submit(cpu_step, c) for c in cases]
                    if env is None:
                        env = WarpForehandEnv(width, reward="shaped", max_seconds=seconds)
                    gpu, exact = gpu_batch(env, cases)
                    for case, future, result in zip(cases, futures, gpu, strict=True):
                        row = compare(case, future.result(), result, exact)
                        log.write(json.dumps(row, allow_nan=False)+"\n")
                        log.flush()
                        rows.append(row)
                        print(f"{len(rows)}/{episodes} id={case.index} {case.stage} {case.kind} "
                              f"{row['cpu']['outcome']}/{result['outcome']} "
                              f"reward error={row['errors'].get('reward')}", flush=True)
            finally:
                if env is not None:
                    env.close()
    report = summarize(rows)
    temp = output/"summary.tmp"
    temp.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    temp.replace(output/"summary.json")
    print(report["checks"], flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=256)
    parser.add_argument("--seed", type=int, default=540401)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.episodes, args.batch, args.workers) < 1 or args.seed < 0:
        parser.error("Use positive counts and a nonnegative development seed")
    if not Path("runs").resolve() in args.output.resolve().parents:
        parser.error("Choose a fresh directory under runs/")
    if not run(**vars(args))["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
