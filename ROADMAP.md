# G1 badminton research roadmap

1. **Baseline.** The supplied standing pose and mocap clip run under the frozen TWIST checkpoint.
2. **Controller adapter.** The in-process tracker, parity tests and laptop measurements establish a reproducible starting point. See [validation](VALIDATION.md).
3. **Racket integration and swing feasibility.** Establish a racket mass/inertia and attachment model, repeat the existing balance and clip regressions, then retarget a continuous swing with coordinated support, root and arm motion. Measure racket pose/speed, foot slip, tracking error, falls and torque saturation before adding a shuttle.
4. **Badminton decisions.** Once feasible swing trajectories exist, connect high-level interception goals to the reference generator and evaluate held-out feeds.
