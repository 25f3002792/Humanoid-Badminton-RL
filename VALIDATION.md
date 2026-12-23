# Validation performed on 23 December 2026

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
