# Phase 3 G1 racket feasibility

**36 tests passed** in 27.25 s on the WSL laptop, including all 26 prior tests,
CUDA parity and ten new G1 court cases. The six Gymnasium observation-bound
warnings are the existing advisories. Original standing (15 s) and mocap (20 s)
trajectory CSVs matched Phase 1 byte for byte. All 97 pinned manifest files
matched SHA-256, including the frozen checkpoint.

The 6 s nominal return reproduced every archived reference, robot and shuttle sample
in the isolated WSLg viewer and offscreen video runs. The verified MP4 contains
300 frames at 640 × 480 and 50 fps.

The court-only simulator at the original world poses reproduced the original
root XYZ and all 25 joint angles at every recorded frame exactly. Own-half
paired tests passed with and without the payload. With the 96° grip, two feeds
cleared the net and landed in the opponent's singles court. One missed.
The [experiment report](docs/swing_feasibility.md) gives the measurements,
all failed grip/feed combinations, commands and physical assumptions. The
[run records](docs/validation/phase3/experiments.json) include per-episode latency.

# Phase 2 G1 controller validation

On 23 December 2026 the WSL laptop reproduced the Phase 1 Linux standing and
motion trajectories byte for byte, both headless and in the real-time viewer.
The 15 s standing run completed 750 policy updates and the 20 s clip completed
1,000. All four runs finished without a fall or MuJoCo warning.

| Physical metric, identical across phases | Standing | Motion |
|---|---:|---:|
| Minimum pelvis height (m) | 0.780224 | 0.750450 |
| Maximum body tilt (degrees) | 5.38795 | 11.99792 |
| Mean body-joint tracking RMSE (rad) | 0.062851 | 0.102214 |
| Root-height RMSE (m) | 0.011496 | 0.015292 |
| Saturated actuator-ticks (%) | 5.4592 | 9.8762 |

| Mean / P95 controller + simulation time (ms per frame) | Standing | Motion |
|---|---:|---:|
| Phase 1 real-time viewer | 5.23 / 7.60 | 4.29 / 5.84 |
| Phase 2 real-time viewer | 4.29 / 6.28 | 3.55 / 4.65 |
| Phase 2 headless | 2.40 / 2.78 | 2.05 / 2.46 |

These latencies time Controller.step separately from rendering and pacing.
Timing varies with host load. See the [four demo records](docs/validation/phase2-demos.json)
and [isolated benchmark](docs/controller_benchmark.md).

## Equivalence and isolation

The final GPU-enabled combined run passed all **26 tests** in 18.69 s (19 original
and seven new cases). Gymnasium emitted the six existing observation-bound warnings.

The original 19 tests include a 25-update comparison executing the pinned sim
loop with service, viewer and clock stubs. It compares final qpos (absolute
tolerance 1e-10), raw actions and history (1e-7). The original motion test
executes the pinned MotionLib and high-level builder on CPU at nine times
(maximum absolute difference below 2e-4). It substitutes CPU for the upstream
hardcoded CUDA device and supplies Torch implementations of quaternion helpers.

New intermediate tests feed identical nonstanding state, populated history,
previous output and nonzero wrists into the adapter and a reference calculation.
The latter reads gain/default assignments from the vendored constructor, uses
its state extractor, quaternion conversion and wrist helpers, assembles the
documented slices, and calls the checkpoint directly. Absolute tolerances are
1e-7 for observation, action and targets, 1e-5 N·m for clipped PD, and exact
float32 history/saturation counts. The common checkpoint is the oracle for
adapter wiring. This comparison cannot validate the learned policy itself.

Two independently simulated environments share one evaluation module and replay
the same seeded clip offset exactly after reset. Invalid references (length,
rank, NaN, infinity) leave physics, history and action intact.
The CUDA-specific test compares 20 identical CPU-rollout inputs, repeats each
CUDA inference exactly, and bounds CPU/CUDA absolute action error by 2e-5.
Long CUDA trajectories and simultaneous multithreaded stepping are outside the
tested scope. Full pinned asset manifest verification matched all 97 hashes.

## Reproduction

Run in the project directory with the supplied assets. CUDA tests require WSL
GPU passthrough, and the viewer requires WSLg. A timestamped directory keeps
previous demo runs available for comparison.

```bash
.venv-twist/bin/python -m pytest -q tests tests_controller
run=runs/twist/replay-$(date +%s)
for mode in stand motion; do
    seconds=15
    if [ "$mode" = motion ]; then seconds=20; fi
    .venv-twist/bin/python -m twist_baseline.demo --mode "$mode" --seconds "$seconds" --output "$run/headless-$mode"
    .venv-twist/bin/python -m twist_baseline.demo --mode "$mode" --seconds "$seconds" --viewer --realtime --output "$run/viewer-$mode"
done
sha256sum assets/twist_general_motion_tracker.pt
.venv-twist/bin/python -m twist_baseline.benchmark --device cpu
.venv-twist/bin/python -m twist_baseline.benchmark --device cuda
```

# Historical generic-humanoid validation

These results are from the provided execution environment, **not Naman's RTX 3050 laptop**.

## Software and interface

- Python 3.12; Gymnasium 1.4.0; MuJoCo 3.17.0; NumPy 2.3.5;
  PyTorch 2.16.0+cpu; Stable-Baselines3 2.9.2; pytest 9.2.0.
- Final test suite: **16 passed**.
- Gymnasium checker passed for balance, intercept and return, including seeded determinism.
- Actual action space: 23 continuous controls. Actual observation space: 113 floats.
- Tested: ballistic limit, drag, forward/backward feeder integration, fast swept collision,
  off-disk rejection, moving surface restitution, net/landing conditions, finite random
  episodes, fall/time-limit distinction, step-after-done handling, and finite action validation.
- A real `step()` with an injected incoming shuttle produced a racket contact and terminated
  the intercept task. A separately injected outgoing flight cleared the net and landed in
  court through the environment's normal integration/scoring path. **Neither is a trained swing.**
- Local feeder bounds tested over 25 seeds at the maximum supported feed spread.
- EGL rendering produced a 640 x 480 RGB preview, included in `docs/`.

## Training and evaluation smoke checks

- Ran PPO for 1,024 balance steps with one environment and 256-step rollouts.
- Saved and reloaded both the policy and observation normalization.
- Continued for 512 intercept steps, changing to two environments and 128-step rollouts.
- Evaluated each policy deterministically on seeds 10000–10009 with frozen normalization.

| Policy | Task | Episodes | Success rate | Mean episode duration |
|---|---|---:|---:|---:|
| Zero action / neutral PD | Balance | 10 | 0% | 1.7300 s |
| 1,024-step smoke policy | Balance | 10 | 0% | 1.6438 s |
| Continued smoke policy | Intercept | 10 | 0% | 0.8988 s |

The balance smoke policy did not improve on the zero-action baseline. All intercept
episodes missed. These tiny runs establish executable training, continuation and evaluation,
**not convergence or useful badminton performance**. Raw metrics are in
`docs/validation_metrics.json`. Smoke checkpoints are deliberately omitted from the archive:
they are not useful pretrained controllers.

Measured approximately 271 headless control steps/s for a single return environment with
zero actions over a 500-step sample; the final balance smoke run reported about 182 steps/s
including updates. These short, host-specific measurements are not laptop benchmarks or
reliable long-run estimates. Use the check script and real PPO logs on your machine.

## Still unverified

Learning convergence, robust locomotion, broad feed coverage, hierarchical control,
camera-based observations, shuttle aerodynamic calibration, spin/tumbling, body/shaft
contacts, physical robot transfer, opponents and rally play. No substantial training run
or multi-seed learning benchmark has been performed.

Gymnasium emits advisory infinite-observation-bound warnings, expected here because
VecNormalize handles state scaling. The host also emits an unrelated pytest plugin
deprecation warning. No test failures occurred.
