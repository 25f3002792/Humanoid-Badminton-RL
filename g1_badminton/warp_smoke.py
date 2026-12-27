"""Compare open-loop G1 Newton trajectories in CPU MuJoCo and CUDA Warp."""
import argparse
import json
from pathlib import Path

import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp

from .warp_physics import CAPACITIES, WarpPhysics


def compare(worlds=2, steps=10, seed=0, *, commands=None, trace=None):
    if steps < 1:
        raise ValueError("Expected positive steps")
    sim = WarpPhysics(worlds)
    model = sim.cpu_model
    if commands is not None and commands.shape != (steps, worlds, model.nu):
        raise ValueError("Expected commands shaped (steps, worlds, nu)")
    if trace is not None:
        trace.start(sim)
    cpu = [mujoco.MjData(model) for _ in range(worlds)]
    # Promote the exact float32 starting state and commands to CPU doubles.
    for data, pos, vel in zip(cpu, sim.qpos.cpu().numpy(), sim.qvel.cpu().numpy()):
        data.qpos[:] = pos
        data.qvel[:] = vel
        mujoco.mj_forward(model, data)

    rng = np.random.default_rng(seed)
    errors = dict(qpos=0., qvel=0.)
    finite = dict(cpu=True, warp=True)
    flags = sim.overflow.cpu().numpy().copy()
    for step in range(steps):
        torque = (rng.uniform(-2, 2, (worlds, model.nu)).astype(np.float32)
                  if commands is None else commands[step])
        sim.step(torque)
        for data, row in zip(cpu, torque):
            data.ctrl[:] = row
            mujoco.mj_step(model, data)
        flags |= sim.overflow.cpu().numpy()
        if trace is not None:
            reference_state, actual_state = {}, {}
        for key in errors:
            reference = np.stack([getattr(d, key) for d in cpu])
            actual = getattr(sim, key).cpu().numpy()
            if trace is not None:
                reference_state[key] = reference
                actual_state[key] = actual
            finite["cpu"] &= bool(np.isfinite(reference).all())
            finite["warp"] &= bool(np.isfinite(actual).all())
            if all(finite.values()):
                errors[key] = max(errors[key], float(np.abs(reference - actual).max()))
        if trace is not None:
            trace.record(sim, cpu, torque, reference_state, actual_state)
        if not all(finite.values()):
            errors = dict(qpos=None, qvel=None)
            break

    warnings = {bit.name: int(np.count_nonzero(flags & int(bit)))
                for bit in mjw.OverflowType if (flags & int(bit)).any()}
    if trace is not None and all(finite.values()):
        trace.check_reset(sim)
    return dict(mujoco=mujoco.__version__, warp=wp.__version__, worlds=worlds,
                steps=steps, seed=seed, capacities=CAPACITIES, max_abs_error=errors,
                finite=finite, overflow_worlds=warnings,
                cpu_warnings=sum(int(d.warning.number.sum()) for d in cpu))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worlds", type=int, default=2)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    report = compare(args.worlds, args.steps, args.seed)
    summary = json.dumps(report, indent=2, allow_nan=False)
    (args.output / "summary.json").write_text(summary + "\n")
    print(summary)
    if not all(report["finite"].values()) or report["overflow_worlds"] or report["cpu_warnings"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
