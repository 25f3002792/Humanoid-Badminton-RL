# Phase 5A stationary G1 Gymnasium environment

`g1_badminton.env.ForehandEnv` is a **contextual bandit**. A policy observes
one release, selects one bounded swing, and receives one reward after the
physical rollout. Each reset starts an independent episode. The generic
badminton environment is unchanged.

```python
from g1_badminton.env import ForehandEnv, EventReward
from g1_badminton.env_baselines import fixed_action

with ForehandEnv(arrival_ranges={"y_m": (-.85, -.70)},
                 reward=EventReward(contact=.1, legal_return=1., fall=-1.)) as env:
    obs, _ = env.reset(seed=50)
    last, reward, terminated, truncated, info = env.step(fixed_action(obs))
```

## Phase 5C.4D batched CUDA decisions

```python
import torch
from g1_badminton.curriculum import Curriculum
from g1_badminton.warp_env import WarpForehandEnv

env = WarpForehandEnv(nworld=256, curriculum=Curriculum(), reward="shaped")
try:
    launch, _ = env.reset(seed=51)
    action = torch.zeros((env.nworld, 6), device=env.device)
    final, reward, terminated, truncated, info = env.step(action)
finally:
    env.close()
```

Each decision accepts a full batch of six normalized coordinates per world.
Both observations have shape `[nworld, 7]` in scalar feature order.
Rewards and boolean termination and truncation flags have shape `[nworld]`.
`info["action"]` contains decoded parameters in action order.
`info["reward_components"]` maps term names to CUDA vectors.
Absent event times and unsampled minimum distances use positive infinity.
The integer landing codes are defined in `warp_shuttle.py`.

Use `reset(mask=boolean_vector)` to restart selected rows. The next step
consumes all pending decisions, including any previously pending rows.
Use `info["valid"]` to select their results. Inactive rows retain their last
observation and receive zero reward and two false completion flags. Reset
before acting again. Pass a single `Feed` or a full list in world order via
`options={"feed": feeds}` for evaluation. Training resets read the current
curriculum stage. Host RNG streams and curriculum split checks run at reset.
Physics, references, event recording and scoring run on the device.

## Decision boundary

The headless simulator runs the nominal preparation at reset and pauses at
the release tick. Robot physics, tracker history, PD target and shuttle state
stay in that episode until step. The action first affects the reference after
the Phase 4C branch at 2.40 or 2.52 s, allowing at least 50 ms from release.
The physical racket stays mounted at 96°. Each worker owns its simulator.
Only the immutable policy weights may be reused across resets.

The seven float64 observation values are in the same order as Phase 4E.
The BC adapter casts to float32 before applying the checkpoint normalization.

| Index | Decision-time quantity | Units |
|---|---|---|
| 0 | Release time since robot reset | s |
| 1–3 | Shuttle center x, y, z | m |
| 4–6 | Shuttle velocity vx, vy, vz | m/s |

These are world coordinates. Court center is at the origin, +x points toward
the opponent, +y across the width, +z upward. Reset info is empty. No
arrival-plane descriptors, predictions, future events or labels are inputs.
The final observation is the last simulated shuttle sample in the same units,
with its own timestamp. Flight can stop before robot recovery finishes.

Default feeds independently sample the Phase 4B arrival box. Pass
`arrival_ranges` with any subset of `y_m`, `z_m`, `vx_m_s`, `vy_m_s`,
`vz_m_s`, `arrival_s` to narrow those ranges or set equal endpoints for a
constant. For exact replay use `reset(options={"feed": feed})` with a
`g1_badminton.shuttle.Feed` released on a 1 ms tick in [2.23, 2.47] s.
Seeding resets the feed RNG. Seed the action space or random adapter
separately when sampling actions.

## Action and reward

The six continuous components are in [−1, 1]. Invalid shapes, nonfinite
values and out-of-range actions raise `ValueError`.

| Index | Quantity | Physical mapping |
|---|---|---|
| 0 | Timing offset | 120 × action ms, positive delays |
| 1 | Duration multiplier | 1 + 0.15 × action |
| 2 | Amplitude multiplier | 1 + 0.15 × action |
| 3 | Wrist-roll bias | 10 × action degrees |
| 4 | Lateral target | 0.05 × action / d m |
| 5 | Vertical target | 0.06 × action / d m |

Here d = max(1, |action[4]| + |action[5]|). These are local reference
targets subject to the [Phase 4G budget](swing_feasibility.md#phase-4g-spatial-corrections).
Zeroing the last two components preserves the four-action primitive.
All-zero action is the original fixed forehand.

Default reward adds 0.1 for contact, 1 for a legal return and −1 for a fall.
A legal return requires a hit, a subsequent clear crossing and an opponent
singles landing. Info includes the projected action, contact time, minimum
disk gap, net clearance, landing coordinates and error to (2, 0) m,
recovery, falls, warnings and saturation fraction. Missing events use None.
A fall or six-second completion terminates. An optional `max_seconds` in
[2.5, 6] on 20 ms boundaries truncates an unfinished episode at an earlier
external cutoff. Truncated episodes cannot claim completed recovery.
Reset discards an unfinished episode. Close releases the suspended simulation
and policy reference. Further decisions require a reset and a closed instance
cannot be reused.

The simulator pause and the high-level action decoder are separate.
Future sequential control could add decision ticks to the same simulator
iterator while retaining tracker state. Phase 5A only pauses once.

## Baseline parity

`env_baselines` provides `fixed_action(obs)`, `random_action(obs, rng)`,
`bc_action(obs, policy)` and `planner_action(obs, bank)`. Random follows
the historical four-dimensional distribution. The full six-dimensional
space can be sampled with `env.action_space.sample()`. The scored planner
returns None for abstention. Use `env.withdraw()` for this baseline-only
transition. All six-dimensional Box actions remain swings.

The smoke runner uses the existing CPU checkpoint, verified dataset and dry
calibration. Four spawned CPU workers handle nominal, wide and two fresh
development feeds. Each compares those four adapters and one nonzero spatial
action with direct physical replay. Throughput includes reset, inference,
simulation and recovery, excluding worker setup and reference replays.

```bash
.venv-twist/bin/python -m g1_badminton.env_smoke --seed 50 --output runs/phase5a/replay
.venv-twist/bin/python -m pytest -q tests tests_controller
```

Use a fresh output directory. The runner writes `summary.json` and
`episodes.jsonl` after all comparisons pass.

In the seed 50 smoke run, all 20 Gym episodes matched the direct runner's
event, tracking-at-contact, landing and stability measurements exactly.
Two scored decisions were withdrawals. All episodes recovered without falls.
The timed Gym workload took 17.40 s across four workers (1.15 episodes/s).
The four feeds exercise integration and give little evidence about policy quality.

## Phase 5B reward modes

Pass `reward="sparse"` or `reward="shaped"` to `ForehandEnv`. The Phase 5A
`EventReward` remains the default. Every mode returns signed contributions in
`info["reward_components"]` that sum to the step reward. Selection does not
change physics, the observation, the action projection or episode length.

Sparse pays 1 for a legal return and 0 otherwise. This benchmark deliberately
does not distinguish recovery. Baseline withdrawal gets no positive credit
even for an incidental hit. Physical events remain in info.

| Shaped component | Once per episode |
|---|---|
| Contact | +2 for a recorded swept hit on the player's side |
| Clearance | +3 for a valid clear crossing strictly after that hit |
| Landing | +10 for the simulator's legal return after clearance |
| Near miss | Up to +0.5, decreasing linearly to zero at 0.10 m disk gap |
| Recovery | +1 for measured recovery after a valid contact |
| Fault | −1 once for a post-hit net fault or out landing |
| Fall | −20 even if earlier events earned points |
| Slip | −0.10 × min(1, peak loaded slip speed / 0.35 m/s) |
| Saturation | −0.10 × min(1, saturated actuator fraction / 0.05) |

Slip uses the higher peak of either foot over 2.30–2.90 s to exclude initial
settling. The Phase 4G expanded search averaged 0.085 m/s peak stroke slip
and 3.07% saturation. The penalty scales leave headroom above those means.
`ShapedReward(near_radius_m=.1, slip_cap=.1, saturation_cap=.1)` permits
nonnegative penalty caps up to 0.2 each. The remaining weights are fixed.

At default caps a recovered legal return earns at least 15.8, compared with
at most 6 for an unsuccessful stroke. Even a legal shot followed by a fall
scores at most −5. No-hit proximity can never award contact, clearance or
recovery. Missing distances, withdrawals, falls and truncated rollouts get
no proximity credit. Truncation retains observed events without awarding
recovery. Own-side landings are unsuccessful but have no separate out fault.
A safe hit into the net can still earn positive shaping. Use legal rates for
advancement and policy comparisons, since optimizing shaping alone could
favor reliable contacts over risky legal attempts.

## Training curriculum and fixed validation

`g1_badminton.curriculum.Curriculum` controls training resets. The nominal
stage repeats the known Phase 3 reachable launch. Other stages sample
independent uniforms around uninterrupted arrival at x = −1.894 m. The
center is (y, z, vx, vy, vz, time) = (−0.774, 0.862, −1.8, 0, −1, 2.60).
Widths below are half-ranges in m, m/s and seconds. Arrival is rounded to
1 ms, then integrated backward 250 ms for the launch. Only launch observations
reach the policy.

| Stage | y | z | vx | vy | vz | time |
|---|---:|---:|---:|---:|---:|---:|
| nominal validation | .005 | .005 | 0 | 0 | 0 | .005 |
| central | .050 | .045 | .12 | .08 | .12 | .035 |
| timing_velocity | .050 | .045 | .50 | .35 | .45 | .120 |
| expanded | .100 | .090 | .50 | .35 | .45 | .120 |
| full | .150 | .730–1.000 absolute | .50 | .35 | .45 | .120 |

The central box stays inside the Phase 4F central region, where the saved
500-feed BC evaluation returned 107/120 versus 14/179 outer feeds.
Phase 4G's expanded search returned only 15/166 feeds beyond the ±0.10 m
lateral band with support and recovery. The curriculum varies speed and
timing before opening that band. These ranges and promotion targets are
initial design choices. No learning experiment has validated them.

The exact nominal launch belongs to training only. The validation panel
uses small perturbations there. Other draws are rejection sampled by a
stable hash of release, position and velocity into train, validation and
reserved buckets. The same launch cannot move between buckets with a seed
or stage change. No reserved or historical final test feeds are evaluated.
Each validation launch depends only on validation seed, stage and index.
Training overrides like `ranges={"central": {"y_m": (-.80, -.75)}}` affect
only intermediate training stages. Very narrow overrides must contain
training launches. Replay feeds are disabled on a curriculum-bound environment.

```python
from g1_badminton.curriculum import Advancement, Curriculum
from g1_badminton.env import ForehandEnv
from g1_badminton.env_baselines import fixed_action

rule = Advancement(window=40, minimum=20, legal_rates=(.90, .80, .65, .45),
                   min_recovery=.95, max_fall=0.)
schedule = Curriculum(rule=rule, validation_seed=51)
with ForehandEnv(curriculum=schedule, reward="shaped") as train_env, ForehandEnv(reward="sparse") as evaluation:
    context, _ = train_env.reset(seed=10)
    stage = schedule.stage
    for index in range(rule.window):
        feed = schedule.validation_feed(stage, index)
        obs, _ = evaluation.reset(options={"feed": feed})
        _, _, _, _, info = evaluation.step(fixed_action(obs))
        if schedule.record_validation(stage, index, feed, info):
            break
```

Promotion uses the latest complete outcomes on distinct current-stage
validation feeds. Repeating an index replaces its previous result. All
thresholds must pass together. Truncated evaluations and stale stage reports
are rejected. A promotion clears the window and affects the next training
reset. Full is terminal. Training rewards never trigger advancement.
Keep one coordinator for parallel training and give workers the current
stage on reset. For longitudinal reporting always compare the same panel
at each stage, including full.

## Paired evaluation

The runner scores each physical rollout twice. Saved Phase 5A episodes
lack the timed net and stroke-slip fields required for exact shaping.
Fresh outputs include the per-event scores and stage summaries.

```bash
py=.venv-twist/bin/python
$py -m g1_badminton.reward_eval --seed 51 --per-stage 2 --workers 4 --output runs/phase5b/replay
# Larger fixed panel, 500 feeds and 2,000 physical episodes
$py -m g1_badminton.reward_eval --seed 51 --per-stage 100 --workers 4 --output runs/phase5b/validation500
$py -m pytest -q tests tests_controller
```

The two-feed-per-stage smoke run gave mean sparse/shaped scores of
0.50/8.618 fixed, 0.20/4.276 random, 0.90/14.342 BC and 0.90/14.327 planner.
All 40 episodes recovered. This stage-balanced integration check cannot
estimate full-distribution success or the effect of reward choice on learning.

## Phase 5D.1A CUDA demonstration search

Run the paired 256-feed pilot from the checkout. The second command continues
an interrupted run or rebuilds exports from completed groups.

```bash
py=~/.venvs/badminton-warp/bin/python
$py -m g1_badminton.warp_search --feeds 256 --seed 54102 --batch 1024 --output runs/phase5d1a/pilot-54102
$py -m g1_badminton.warp_search --feeds 256 --seed 54102 --batch 1024 --output runs/phase5d1a/pilot-54102 --resume
```

Each full-distribution launch uses the curriculum hash partition. The pilot
contains 205 training and 51 validation launches. Filter by `split` before
using labels. Reserved launches are excluded. All methods receive the same
feeds and 128 decisions each, totalling 98,304 scored candidates. Random
samples all six coordinates uniformly. Sobol uses an independent scramble
per feed. Hybrid starts with 64 proposals including nominal, available planner
and cloned actions, forecast offsets, local perturbations and uniform draws.
Two cross-entropy updates sample 32 actions each from the best eighth of
the cumulative history (minimum two elites when available). Use `--stages`
to change all three counts. The comparison budgets follow their sum.

Default inputs are the Phase 4C smoke calibration, Phase 4D large dataset
and Phase 4E full CPU checkpoint. Use `--no-planner` or `--no-bc` if those
assets are unavailable. Resume requires matching proposal inputs and settings.
The environment caches preparation once across all methods. Each flushed
`progress.jsonl` line commits one feed group (16 feeds by default).

`candidates.jsonl` records seven release values, six normalized actions,
proposal provenance, shaped reward and scalar outcomes. Missing event
measurements use null. `successes.jsonl` keeps every legal, recovered return.
`experts.jsonl` selects one per solved feed across methods by shaped reward,
then smaller landing error. `summary.json` reports per-split coverage,
candidate success and mean rewards. Search timing includes first preparation,
proposal generation, resets and rollouts. It excludes model loading, journal
writes and export. Memory includes peak Torch allocation and device-wide
usage sampled after each group.

## Phase 5D.1B.2 adaptive pilot

```bash
~/.venvs/badminton-warp/bin/python -m g1_badminton.warp_search --mode paired --feeds 256 --seed 54123 --batch 1024 --max-budget 256 --output runs/phase5d1b2/paired-54123
```

Append `--resume` to continue with identical settings. Paired mode replays
the same launch panel for adaptive and the original 64/32/32 hybrid. Use
`--mode adaptive` for adaptive alone. Omitting the mode retains the Phase 5D.1A
comparison. Each adaptive feed has its own seeded stream. At batch 1024,
128 feeds share a checkpoint group. Completed feeds leave the active batch.

Adaptive starts with 16 prior, local forecast and uniform proposals.
Unsolved feeds draw another 16 global actions per round through attempt 64.
After that, contact failures focus on amplitude and wrist roll, and near
misses within 10 cm focus on timing and spatial offsets. Both reserve a
quarter of each full round for uniform exploration. Persistent wide misses
use all six coordinates globally. The first successful round triggers a
single 16-action CEM round fitted to successful elites. The cap includes
refinement and can shorten or exhaust it.

Join `feeds.jsonl` by feed_id across methods for actual budgets, one-based
first success (null for misses), expert reward and landing error. Candidate
attempt indices remain zero-based. The methods section of `summary.json`
aggregates coverage, success, reward quality, budget and scored throughput.
The first method includes shared preparation time. Padding consumes time
and contributes zero scored attempts. Compare coverage alongside cost.

## Phase 5D.1C.1 hybrid-only collection

Run each command from the checkout with a fresh output directory. These
independent seeds produce separate full-distribution panels. The default
64/32/32 stages score 128 actions per feed, including early successes.

```bash
py=~/.venvs/badminton-warp/bin/python
$py -m g1_badminton.warp_search --mode hybrid --feeds 1024 --seed 54132 --batch 1024 --output runs/phase5d1c1/hybrid-1024-54132
$py -m g1_badminton.warp_search --mode hybrid --feeds 10000 --seed 54133 --batch 1024 --output runs/phase5d1c1/hybrid-10000-54133
```

Expect 131,072 and 1,280,000 candidates respectively. Append `--resume`
to the matching command to reuse complete 16-feed groups. The runner checks
`config.json` before reopening the journal. Keep the journal for recovery.
Export streams groups from disk into `candidates.jsonl`, `successes.jsonl`,
`experts.jsonl` and `feeds.jsonl`. Check `summary.json` for unique solved feeds,
coverage, mean expert reward, candidate throughput, peak Torch allocation
and sampled device usage. Use the split field to select training records.
