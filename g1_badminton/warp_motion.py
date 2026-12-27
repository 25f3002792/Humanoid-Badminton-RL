"""Compare dry, racket-loaded court tracking against independent CPU Newton loops."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from twist_baseline.controller import BODY, WRISTS, Controller, FrozenPolicy
from twist_baseline.motion import Motion
from .experiment import kinematics, support, tilt
from .reachability import recovered
from .reference import Forehand, place
from .scene import face
from .spatial import SpatialForehand
from .warp_controller import WarpController
from .warp_standing import ATOL

# Absolute component errors for identical qpos/qvel, independent of rollout drift.
FK_ATOL = dict(center_m=1e-5, rotation=1e-5, velocity_m_s=1e-4)


def sources(mode, worlds):
    if worlds < 1:
        raise ValueError("Expected positive worlds")
    if mode == "motion":
        return [Motion().frame] * worlds
    if mode == "swing":
        return [SpatialForehand()] * worlds
    if mode != "heterogeneous" or worlds < 2:
        raise ValueError("Heterogeneous swings require at least two worlds")
    return [SpatialForehand(Forehand(80*u, 1+.08*u, 1-.1*u, 8*u), .02*u, -.03*u)
            for u in np.linspace(-1., 1., worlds)]


def samples(source, motion, frames):
    anchor = source(0)[1][:2]
    origin = (-3., 0.) if motion else (-2., 0.)
    refs, poses = zip(*(place(source(k*.02), origin, 0., anchor) for k in range(frames+1)))
    return np.asarray(poses[0], np.float32), np.asarray(refs[1:], np.float32), np.array(poses[1:])


def cpu_face(model, scratch, pos, vel):
    kinematics(model, scratch, pos, vel)
    f = face(model, scratch)
    return np.r_[f.center, f.rotation.ravel(), f.velocity]


def summarize(pos, refs, racket, desired, slip, counts, warnings, swinging):
    n = len(pos)
    finite = all(np.isfinite(x).all() for x in (pos, racket, slip))
    result = dict(seconds=n*.02, finite=finite, warnings=warnings, recovered=None, fall=None)
    if not n or not finite:
        return result
    angles = tilt(pos.T)
    joints = pos[:, 7:][:, BODY]-refs[:, 8:][:, BODY]
    # Frobenius inner product equals trace(R_desired.T @ R_actual).
    trace = (racket[:, 3:12]*desired[:, 3:12]).sum(axis=1)
    rotation = np.degrees(np.arccos(np.clip((trace-1)/2, -1, 1)))
    result.update(fall=bool((pos[:, 2] < .4).any() or (angles > 75).any()),
                  min_pelvis_m=pos[:, 2].min(), max_tilt_deg=angles.max(),
                  joint_rmse_rad=np.sqrt(np.mean(joints**2)),
                  mean_joint_rmse_rad=np.sqrt(np.mean(joints**2, axis=1)).mean(),
                  root_height_rmse_m=np.sqrt(np.mean((pos[:, 2]-refs[:, 0])**2)),
                  saturation_fraction=float(np.sum(counts))/(500*n),
                  face_center_rmse_m=np.sqrt(np.mean(np.sum((racket[:, :3]-desired[:, :3])**2, axis=1))),
                  face_orientation_rmse_deg=np.sqrt(np.mean(rotation**2)),
                  peak_face_speed_m_s=np.linalg.norm(racket[:, 12:], axis=1).max(),
                  max_loaded_contact_slip_m_s=slip.max(axis=0).tolist())
    if swinging and n >= 300:
        tail = pos[249:]
        result.update(recovery_min_height_m=tail[:, 2].min(),
                      recovery_max_tilt_deg=angles[249:].max(),
                      recovery_xy_excursion_m=np.linalg.norm(tail[:, :2]-tail[0, :2], axis=1).max())
        result["recovered"] = recovered(result)
    return result


def cpu_run(cpu, initial, refs, desired, swinging):
    cpu.reset(initial)
    model, data = cpu.model, cpu.data
    scratch = mujoco.MjData(model)
    feet = [model.body(f"{side}_ankle_roll_link").id for side in ("left", "right")]
    floor = model.geom("floor").id
    pos, racket, slip, counts = [], [], [], []
    for ref in refs:
        try:
            counts.append(cpu.step(ref))
        except RuntimeError as exc:
            if str(exc) != "Nonfinite simulation state":
                raise
            return dict(finite=False, fall=None, recovered=None, warnings=[str(exc)])
        pos.append(data.qpos.copy())
        racket.append(cpu_face(model, scratch, data.qpos, data.qvel))
        slip.append(support(model, data, feet, floor)[0])
    warnings = [mujoco.mjtWarning(i).name for i, w in enumerate(data.warning) if w.number]
    return summarize(np.array(pos), refs, np.array(racket), desired, np.array(slip),
                     counts, warnings, swinging)


def probe(cpu, gpu, initial, programs):
    """Test distinct mid-stroke commands on shared inputs even in two-frame smokes."""
    refs = np.array([source(2.6)[0] for source in programs], np.float32)
    tracker = gpu.tracker
    tracker.reference.copy_(torch.as_tensor(refs, device=gpu.sim.device))
    obs = tracker.observation(gpu.qpos, gpu.qvel, gpu.orientation, gpu.gyro)
    target = tracker.targets(obs).cpu().numpy()
    expected = []
    for pose, ref in zip(initial, refs):
        cpu.reset(pose)
        expected.append(cpu.tracker.targets(cpu.data, ref))
    error = float(np.max(np.abs(target-expected)))
    distinct = len(np.unique(refs, axis=0))
    passed = (error <= ATOL["target"] and np.array_equal(target[:, WRISTS], refs[:, WRISTS+8])
              and len(np.unique(target, axis=0)) == distinct)
    tracker.reset()
    return dict(distinct=distinct, max_target_error_rad=error if np.isfinite(error) else None,
                passed=passed)


def compare(mode, seconds=.04, worlds=1):
    import mujoco_warp as mjw
    from .warp_physics import WarpPhysics

    if mujoco.__version__ != "4.2.0":
        raise RuntimeError("Use the dedicated MuJoCo 4.2.0 Warp environment")
    frames = round(seconds*50)
    if frames < 1 or not np.isclose(frames, seconds*50, rtol=0):
        raise ValueError("Expected positive multiples of .02 seconds")
    programs = sources(mode, worlds)
    motion = mode == "motion"
    initial, refs, poses = map(np.stack, zip(*(samples(p, motion, frames) for p in programs)))
    sim = WarpPhysics(worlds, court=True)
    sim.reset(initial)
    model = sim.cpu_model
    gpu = WarpController(sim, FrozenPolicy(device=sim.device))
    cpu = Controller(model=model, solver="Newton")
    check = probe(cpu, gpu, initial, programs)
    if mode == "heterogeneous" and check["distinct"] != worlds:
        check["passed"] = False
    commands = torch.as_tensor(refs, device=sim.device)
    finite = torch.ones(worlds, device=sim.device, dtype=torch.bool)
    flags = sim.overflow.clone()
    rows = []
    routed = torch.ones_like(finite)
    for command in commands.unbind(1):
        gpu.tracker.reference.copy_(command)
        count, valid, overflow = gpu.step()
        # Check consumed observation history and direct wrist passthrough per row.
        history = gpu.tracker.history[:, -1]
        routed &= (history[:, :27] == command[:, :27]).all(-1)
        routed &= (history[:, 27:31] == command[:, 28:32]).all(-1)
        routed &= (gpu.tracker.target[:, WRISTS] == command[:, WRISTS+8]).all(-1)
        flags |= overflow
        finite &= valid
        slip = sim.loaded_slip()
        rows.append(torch.cat((gpu.qpos, gpu.qvel, sim.racket(), slip, count[:, None]), dim=1))
    records = torch.stack(rows, 1).cpu().numpy().astype(float)
    scratch = mujoco.MjData(model)
    results = []
    passed = check["passed"]
    routing = routed.tolist()
    for i, (row, ok, bits) in enumerate(zip(records, finite.tolist(), flags.tolist())):
        warnings = [bit.name for bit in mjw.OverflowType if bits & int(bit)]
        desired = np.array([cpu_face(model, scratch, q, np.zeros(31)) for q in poses[i]])
        baseline = cpu_run(cpu, initial[i], refs[i], desired, not motion)
        pos, vel, racket, slip, counts = np.split(row, [32, 63, 78, 80], axis=1)
        warp = summarize(pos, refs[i], racket, desired, slip, counts, warnings, not motion)
        warp["finite"] &= ok
        errors = None
        if warp["finite"]:
            replay = np.array([cpu_face(model, scratch, q, v) for q, v in zip(pos, vel)])
            errors = dict(zip(FK_ATOL, [float(e.max()) for e in
                                       np.split(np.abs(racket-replay), [3, 12], axis=1)]))
        healthy = all(r["finite"] and not r["warnings"] and not r["fall"]
                      and r["recovered"] is not False for r in (baseline, warp))
        passed &= routing[i] and healthy and all(errors[k] <= tol for k, tol in FK_ATOL.items())
        delta = {}
        if warp["finite"] and baseline["finite"]:
            for key, value in warp.items():
                if key not in ("seconds", "finite", "warnings", "fall", "recovered"):
                    delta[key] = (np.asarray(value)-baseline[key]).tolist()
        results.append(dict(world=i, reference_matched=routing[i], warp_minus_cpu=delta,
                            parameters=None if motion else asdict(programs[i]),
                            cpu=baseline, warp=warp, fk_max_abs=errors))
    return dict(mode=mode, seconds=seconds, worlds=worlds, solver="Newton", mujoco=mujoco.__version__,
                grip_deg=96, reference_probe=check, fk_atol=FK_ATOL, checks_passed=passed, results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("motion", "swing", "heterogeneous"), required=True)
    parser.add_argument("--worlds", type=int, default=1)
    parser.add_argument("--seconds", type=float, default=.04)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    report = compare(args.mode, args.seconds, args.worlds)
    path = args.output / "summary.json"
    path.write_text(json.dumps(report, allow_nan=False, separators=(",", ":"))+"\n")
    print(path)
    if not report["checks_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
