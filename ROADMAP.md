# G1 badminton research roadmap

1. **Baseline.** The supplied standing pose and mocap clip run under the frozen TWIST checkpoint.
2. **Controller adapter.** The in-process tracker, parity tests and laptop measurements establish a reproducible starting point. See [validation](VALIDATION.md).
3. **Racket and swing feasibility established in simulation.** The frozen tracker completed the loaded baseline and a stationary forehand. Two of three predetermined feeds produced legal simulated returns with a 96° grip rotation. The wide feed missed. See the [measured conditions](docs/swing_feasibility.md).
4. **Go for a bounded interception experiment.** Measure the reachable timing and feed-position window on held-out feeds, starting with this fixed grip and swing. Compare rescheduled swings with the fixed-time baseline. Assess sensitivity to aerodynamic drag, face angle and restitution before expanding the policy's action space.
