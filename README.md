# Full-body humanoid badminton: working research starter

Built for Naman's goal: a full humanoid playing badminton, developed on an RTX 3050 laptop.

**Status:** runnable MuJoCo + Gymnasium environment, PPO training, evaluation, and tests.
It is not a trained badminton player. The implemented tasks are balance, local shuttle
contact, and a single return. Walking to distant shots, opponents, rallies, vision and
real-hardware transfer are future work. No successful-learning claim is made.

![Initial simulated environment](docs/environment_preview.png)

## Scripted G1 badminton swing

The frozen TWIST controller executed a stationary forehand with an 85 g racket.
Two predetermined feeds produced in-court returns at the tested 96° grip
setting. A wider feed missed. Run the nominal experiment from this WSL checkout
with a fresh output directory.

```bash
.venv-twist/bin/python -m g1_badminton.demo contact --grip-roll 96 --output runs/my-g1-return
```

Add `--viewer` for interactive playback or `--video` for MP4. See the
[swing feasibility report](docs/swing_feasibility.md) for all six demo modes,
trajectory files, failure cases and the limits of this scripted result.

The [G1 Gymnasium environment](docs/forehand_env.md) exposes one stationary
swing decision per feed with six bounded actions and frozen TWIST execution.

## Pretrained Unitree G1 controller

The G1 research path runs the pinned TWIST checkpoint directly in MuJoCo.
From this WSL checkout with the assets installed, run a headless demonstration
using a fresh output directory.

```bash
.venv-twist/bin/python -m twist_baseline.demo --mode stand --seconds 15 --output runs/twist/my-stand
```

The [controller contract](docs/controller_contract.md) covers integration and
reference coordinates. See the [laptop benchmark](docs/controller_benchmark.md),
[regression results](VALIDATION.md) and [G1 roadmap](ROADMAP.md). The training
instructions below apply to the separate generic humanoid.

## Get running

Use Python 3.10 or newer (tested on Python 3.12). Extract this directory and open a terminal here.
On Windows, native Python is fine; WSL also works if graphics support is configured.

```bash
python -m venv .venv
```

Activate on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Or on Linux/WSL:

```bash
source .venv/bin/activate
```

Then:

```bash
python -m pip install -e ".[train,test]"
python -m pytest -q
python -m badminton_humanoid.check --steps 2000
python -m badminton_humanoid.evaluate --task balance --baseline zero --episodes 3 --render
```

The zero-action robot falling is expected: PD joint targets alone do not balance its
floating base. The viewer is an actual simulation, not a learned demonstration.
For headless Linux rendering, set `MUJOCO_GL=egl` before importing MuJoCo if EGL is available.
Training itself needs no display. On macOS, the passive viewer may require `mjpython`.

## Training path

Start with a small pipeline check:

```bash
python -m badminton_humanoid.train --task balance --steps 2048 --envs 1 --rollout 256 --out runs/my_smoke
python -m badminton_humanoid.evaluate --model runs/my_smoke --episodes 10
```

Then a first balance experiment:

```bash
python -m badminton_humanoid.train --task balance --steps 1000000 --envs 2 --out runs/balance_v1
python -m badminton_humanoid.evaluate --model runs/balance_v1 --episodes 100 --json results/balance_v1.json
```

One million steps is an experimental budget, **not a promise of convergence**. Use measured
steps/second to estimate wall time. Compare 1, 2 and 4 environments; try `--subprocess`
only after measuring. A CPU MLP PPO baseline is deliberate: the standard MuJoCo backend
runs on CPU and this small policy may run faster there. `--device cuda` only moves the
policy; it does not turn this simulator into GPU simulation. No laptop VRAM size is assumed.

Advance only after the prior task works on held-out seeds:

```bash
python -m badminton_humanoid.train --task intercept --resume runs/balance_v1 --steps 1000000 --out runs/intercept_v1
python -m badminton_humanoid.evaluate --model runs/intercept_v1 --episodes 100
python -m badminton_humanoid.train --task return --resume runs/intercept_v1 --steps 1000000 --out runs/return_v1
python -m badminton_humanoid.evaluate --model runs/return_v1 --episodes 100 --render
```

Always move `policy.zip`, `vecnormalize.pkl`, and `config.json` together. Evaluation freezes
normalization and reports raw rewards. Checkpoints preserve both policy and normalization;
continuing under a new task keeps the same observation/action layout and includes a task ID.
Output directories must be empty to avoid overwriting experiments. Ctrl+C saves the current pair.

Add `--randomize` for drag, restitution, and slight initial joint noise, and gradually widen
`--feed-spread` (metres, currently capped at 0.25 for the local feeder). Randomization is opt-in: establish a controlled baseline first.
Keep a separate experiment seed and evaluate on seeds 10000 onward. Repeat promising runs
with at least three training seeds. Learning may need better initialization, motion imitation,
or a stronger controller; fine-tuning a balance policy alone may forget balance.

## What the environment contains

| Component | Implemented specification |
|---|---|
| Robot | Gymnasium generic humanoid, floating base, 17 original actuators + 4 ankle axes + 2 racket wrist axes = 23 actions |
| Action | Continuous values in [-1, 1], converted to bounded joint-angle targets; torque-limited PD control |
| Observation | 113 float32 values: root/joint positions and velocities, racket pose/velocity, shuttle position/velocity, target, previous action, task/episode flags, drag/restitution, shaping/contact state |
| Physics | MuJoCo robot at 500 Hz; policy acts at 50 Hz (10 substeps) |
| Shuttle | Point mass, gravity plus quadratic drag, RK4 integration |
| Contact | Moving racket disk crossing; restitution in surface frame; angular surface velocity included |
| Court | Singles bounds x = [-6.7, 6.7], y = [-2.59, 2.59] metres; net at x = 0, constant 1.524 m height |
| Feed | Short, local feeder shot on the robot's side, designed to pass near the initial racket after 0.32 s; not an opponent serve |
| Episode | At most 6 s; fall, miss/out, net fault, double hit, scene escape, or task completion ends the task |
| Renderer | MuJoCo interactive viewer or RGB frame; shuttle and target markers |

World axes: x across the net toward the opponent, y across court width, z upward.
The robot begins at x = -2.4 m. The target is near x = +3 m.
The observation uses true simulation state. Camera perception is a separate later problem.

Shuttle acceleration is:

`a = [0, 0, -9.81] - k * ||v - wind|| * (v - wind)`

`k = 0.22 /m` and restitution `0.8` are **uncalibrated starting assumptions**. Wind is zero
in the environment. The standalone integrator accepts wind for later experiments.

| Task | Main reward | Success |
|---|---|---|
| balance | Up to +0.02/step for upright stance, minus drift/control costs; -5 for falling | Survive the 6 s horizon |
| intercept | Bounded progress toward shuttle, +5 for first contact; fall/miss costs | One racket contact |
| return | +1 first contact, +2 net clearance, +10 in-court landing, up to +5 placement bonus | Contact, clear net within width, and land in opponent half |

Control and action-change costs apply throughout. Progress uses the closest distance so far
and cannot be repeatedly collected by oscillation. Returning has no alive bonus.
Events are ordered within a substep; a visual near miss does not count as a hit. The total
reward is a training signal; **hit rate, net clearance, legal-return rate, landing error and
fall rate** determine progress. Balance timeouts use Gymnasium truncation, falls termination.

## Full project plan

The proposed gates below are project goals, not achieved results.

| Stage | Work | Suggested gate before expanding |
|---|---|---|
| 0. Physics and feasibility | Validate flight against measured shuttle tracks; vary timestep; inspect contact; implement a reference swing | Known scripted trajectories score correctly and a reference swing can return a feed |
| 1. Balance | Learn stable stance with racket mass; then add pushes and arm motion | Survive 6 s in >=95/100 held-out episodes |
| 2. Local contact | Start narrow, slow feeds; transfer balance and learn wrist/arm timing | >=80% contact with low fall rate |
| 3. Single return | Increase racket speed and learn face angle and target landing | >=60% legal returns over held-out feeds; report landing error |
| 4. Footwork | Add velocity-command locomotion task, interception-point prediction, recovery stance | Stable movement to reachable interception points |
| 5. Integrated player | High-level shot/interception goal over low-level movement and swing controllers | Returns across a wider feed distribution |
| 6. Rallies | Scripted opponent, rally reset/state machine, then mixed opponents/self-play | Sustained rallies and win rate against fixed baselines |
| 7. Perception and transfer | Camera tracking, state estimation, sensor delay/noise; hardware-specific robot model | Separate vision and hardware validation results |

For stages 4–6, use a hierarchy: a slower planner chooses where to intercept and where to
send the shuttle; a faster body/swing controller executes those goals. The current PPO is a
**flat baseline**, not an implementation of that hierarchy. Reusing an existing locomotion
policy requires matching robot model, joints, control rates and action semantics; a checkpoint
for a different humanoid is not drop-in compatible. Motion imitation is a sensible next step
if exploration stalls. A cloud/GPU-parallel simulator becomes worth evaluating after the
task and metrics are correct, not just because training is slow.

## Known limits that matter

- The generic humanoid is not a validated model of a commercial robot. Added ankles, wrists,
  racket inertia and PD gains need calibration. No humanlike movement is guaranteed.
- Shuttle orientation, feather deformation, tumbling, string compliance and spin are omitted.
  A disk/point collision is approximate for rapid rotation. Run timestep sensitivity tests.
- Impact is one-way: the shuttle changes velocity; the robot does not receive reaction impulse.
  Shuttle contacts with the robot body or shaft are not modeled. These must be added before
  claiming match-rule fidelity or hardware transfer.
- A 25 ms contact debounce avoids repeated numerical impacts; very rapid double contacts
  inside this window are not resolved. Net has constant height; around-post shots are rejected.
- No opponent, serving, score-to-21 rules, doubles, full rally logic, or camera pipeline yet.
- The local feed is easy curriculum geometry, not a broad distribution of playable badminton
  shots. Enlarge it only after verifying reachable feeds and avoiding below-ground starts.
- Tests establish software behavior, not the physical accuracy of a shuttle or successful RL.
- State-space bounds are intentionally unbounded and normalized in training; Gymnasium emits
  advisory warnings about infinite bounds. Invalid/nonfinite actions are rejected.

## Files

- `badminton_humanoid/env.py`: observation, PD control, task rewards and event logic.
- `badminton_humanoid/model.py`: in-memory adaptation of the installed humanoid model.
- `badminton_humanoid/physics.py`: testable shuttle integration and contact helpers.
- `badminton_humanoid/train.py`: PPO, continuation, paired checkpoints.
- `badminton_humanoid/evaluate.py`: held-out evaluation and zero/random baselines.
- `badminton_humanoid/check.py`: API and local simulation-throughput check.
- `tests/`: physics, scoring, seeding, finite rollouts and lifecycle tests.
- `VALIDATION.md`: actual checks run for this delivery and their limitations.

## References

- [Gymnasium custom environment interface](https://gymnasium.farama.org/introduction/create_custom_env/)
- [MuJoCo overview](https://mujoco.readthedocs.io/en/stable/overview.html)
- [Stable-Baselines3 PPO guidance](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html)
- [A Study of Shuttlecock's Trajectory in Badminton](https://pubmed.ncbi.nlm.nih.gov/24149609/), motivation for quadratic drag; the coefficient here is not fitted from this paper.
- [Gymnasium humanoid source asset](https://github.com/Farama-Foundation/Gymnasium/blob/main/gymnasium/envs/mujoco/assets/humanoid.xml)
