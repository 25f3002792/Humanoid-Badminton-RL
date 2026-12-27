"""Run a deterministic G1 experiment, logging reference FK separately from dynamic state."""
from copy import copy
from pathlib import Path
import json
import time

import mujoco
import numpy as np

from twist_baseline.controller import BODY, Controller, pd_control
from twist_baseline.motion import Motion
from .reference import Forehand, place, standing
from .scene import Grip, face, make_model
from .shuttle import Shuttle


def kinematics(model, data, qpos, qvel):
    data.qpos[:] = qpos
    data.qvel[:] = qvel
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    mujoco.mj_comVel(model, data)


def support(model, data, feet, floor):
    """Horizontal speed at each loaded sole contact, sampled at the final PD tick."""
    speeds = [[], []]
    for index, contact in enumerate(data.contact[:data.ncon]):
        a,b = contact.geom
        if floor not in (a,b) or contact.efc_address < 0:
            continue
        body = model.geom_bodyid[b if a == floor else a]
        if body in feet:
            force = np.empty(6)
            mujoco.mj_contactForce(model, data, index, force)
            if force[0] <= 1:
                continue
            velocity = np.empty(6)
            mujoco.mj_objectVelocity(model,data,mujoco.mjtObj.mjOBJ_XBODY,body,velocity,0)
            speed = velocity[3:] + np.cross(velocity[:3],contact.pos-data.xpos[body])
            speeds[feet.index(body)].append(np.linalg.norm(speed[:2]))
    return [max(s,default=0) for s in speeds], [bool(s) for s in speeds]


def run(output, mode, *, racket=False, amplitude=1., origin=None, heading=0., feed=None,
        seconds=None, grip=None, display=None, weights=None, timing_offset_ms=0.,
        duration_multiplier=1., wrist_roll_deg=0., swing_reference=None, shuttle_samples=None,
        solver=None):
    """Return episode metrics. Pass output=None to skip per-episode files in batch runs."""
    if mode not in ("stand", "motion", "swing", "contact", "flight"):
        raise ValueError("Unknown court experiment")
    if (mode in ("contact","flight")) != (feed is not None):
        raise ValueError("Contact and flight experiments require a predetermined feed")
    swing = Forehand(timing_offset_ms, duration_multiplier, amplitude, wrist_roll_deg)
    swinging = mode in ("swing", "contact")
    if swing_reference is not None and (not swinging or swing != Forehand()):
        raise ValueError("Supply a custom swing reference alone in swing or contact mode")
    if not swinging and swing != Forehand():
        raise ValueError("Swing parameters require swing or contact mode")
    if grip is None:
        grip = Grip.rolled(96) if swinging else Grip()
    if output is not None:
        output = Path(output)
        output.mkdir(parents=True, exist_ok=False)
    return next(_episode(output, mode, swing, grip, racket=racket, origin=origin, heading=heading,
                         feed=feed, seconds=seconds, display=display, weights=weights,
                         swing_reference=swing_reference, shuttle_samples=shuttle_samples, solver=solver))


def contact_episode(feed, weights, seconds=6.):
    """Yield the observed launch, then accept a causal reference and yield final metrics.

    The suspended frame owns all physics and tracker state. Close it on early reset.
    """
    return _episode(None, "contact", Forehand(), Grip.rolled(96), feed=feed, weights=weights,
                    seconds=seconds, pause_at_release=True)


def _episode(output, mode, swing, grip, *, racket=False, origin=None, heading=0., feed=None,
             seconds=None, display=None, weights=None, swing_reference=None, shuttle_samples=None,
             pause_at_release=False, solver=None):
    swinging = mode in ("swing", "contact")
    release_tick = round(feed.release*1000) if pause_at_release else None
    loaded = racket or swinging
    model = make_model(grip if loaded else None)
    sim = Controller(weights=weights, model=model, solver=solver)
    data = sim.data
    motion = Motion() if mode == "motion" else None
    def source(t):
        if motion:
            return motion.frame(t)
        if swinging:
            return swing(t) if swing_reference is None else swing_reference(t)
        return standing()
    anchor = source(0)[1][:2].copy()
    if origin is None:
        origin = (-2.,0.) if mode in ("swing","contact","flight") else (-3.,0.)
    def sample(t):
        return place(source(t), origin, heading, anchor)
    sim.reset(sample(0)[1])
    duration = seconds if seconds is not None else dict(stand=15,motion=20,swing=6,contact=6,flight=3)[mode]
    if not np.isfinite(duration) or duration < .02:
        raise ValueError("Duration must be finite and at least one control frame")
    if display:
        display_model = copy(model)
        display_data = mujoco.MjData(display_model)
    actual, desired = mujoco.MjData(model), mujoco.MjData(model)
    feet = [model.body(f"{side}_ankle_roll_link").id for side in ("left","right")]
    floor = model.geom("floor").id
    shuttle = Shuttle(feed) if feed else None
    refs, states, times, qrefs, centers, orientations, velocities = [], [], [], [], [], [], []
    desired_centers, desired_rotations, foot_xy, slip, loaded_feet = [], [], [], [], []
    saturation = 0
    latencies = []
    fall = False
    previous = face(model,data) if loaded else None
    for k in range(round(duration/.02)):
        t = (k+1)*.02
        ref, pose = sample(t)
        start = time.perf_counter()
        target = sim.tracker.targets(data,ref)
        elapsed = time.perf_counter()-start
        active = shuttle is not None and not shuttle.stopped and t >= feed.release
        for tick in range(20):
            if pause_at_release and 20*k+tick == release_tick:
                # Any in-flight 20 ms PD command belongs to the shared nominal prefix.
                swing_reference = yield np.r_[feed.release, shuttle.p, shuttle.v]
            start = time.perf_counter()
            data.ctrl[:], count = pd_control(target, data)
            saturation += count
            mujoco.mj_step(model,data)
            elapsed += time.perf_counter()-start
            if active:
                current = None
                if loaded:
                    kinematics(model,actual,data.qpos,data.qvel)
                    current = face(model,actual)
                shuttle.advance((20*k+tick)*.001,.001,previous,current)
                previous = current
                if shuttle.samples:
                    data.mocap_pos[0] = shuttle.p
        latencies.append(elapsed*1000)
        if not np.isfinite(np.r_[data.qpos,data.qvel]).all():
            raise RuntimeError("Nonfinite robot state")
        times.append(t)
        states.append(data.qpos.copy())
        refs.append(ref)
        qrefs.append(pose)
        kinematics(model,actual,data.qpos,data.qvel)
        foot_xy.append(actual.xpos[feet,:2].copy())
        speeds, contacts = support(model,data,feet,floor)
        slip.append(speeds)
        loaded_feet.append(contacts)
        if loaded:
            previous = face(model,actual)
            centers.append(previous.center)
            orientations.append(previous.rotation)
            velocities.append(np.r_[previous.velocity,previous.omega])
            desired.qpos[:] = pose
            mujoco.mj_kinematics(model,desired)
            site = desired.site("face")
            desired_centers.append(site.xpos.copy())
            desired_rotations.append(site.xmat.reshape(3,3).copy())
        fall = data.qpos[2] < .4 or tilt(data.qpos) > 75
        if display:
            # Viewer launch/sync may call mj_forward. Isolate its sensors and solver state.
            display_data.time = data.time
            display_data.qpos[:] = data.qpos
            display_data.qvel[:] = data.qvel
            display_data.ctrl[:] = data.ctrl
            display_data.mocap_pos[:] = data.mocap_pos
            mujoco.mj_forward(display_model, display_data)
            display(display_model,display_data,t)
        if fall:
            break

    states, refs = np.array(states), np.array(refs)
    elapsed = len(times)
    errors = states[:,7:][:,BODY]-refs[:,8:][:,BODY]
    angles = tilt(states.T)
    warnings = [mujoco.mjtWarning(i).name for i,w in enumerate(data.warning) if w.number]
    result = dict(mode=mode, racket=loaded, amplitude=swing.amplitude, origin=list(origin),
                  heading_rad=heading, seconds=times[-1], fall=bool(fall), warnings=warnings,
                  min_pelvis_m=states[:,2].min(), max_tilt_deg=angles.max(),
                  mean_joint_rmse_rad=np.sqrt(np.mean(errors**2,axis=1)).mean(),
                  root_height_rmse_m=np.sqrt(np.mean((states[:,2]-refs[:,0])**2)),
                  saturation_fraction=saturation/(elapsed*500),
                  control_mean_ms=np.mean(latencies), control_p95_ms=np.percentile(latencies,95),
                  max_foot_xy_drift_m=np.linalg.norm(np.asarray(foot_xy)-foot_xy[0],axis=2).max(axis=0).tolist(),
                  max_loaded_contact_slip_m_s=np.max(slip,axis=0).tolist(),
                  supported_frame_fraction=np.mean(loaded_feet,axis=0).tolist())
    if solver is not None:
        result.update(solver=solver,
                      timestep_s=model.opt.timestep, iterations=model.opt.iterations,
                      tolerance=model.opt.tolerance)
    if output is not None:
        np.savez_compressed(output/"reference.npz",time=times,reference=refs,qpos=qrefs,
                            face_center=desired_centers,face_rotation=desired_rotations)
        np.savez_compressed(output/"actual.npz",time=times,qpos=states,face_center=centers,
                            face_rotation=orientations,face_twist=velocities,foot_xy=foot_xy,
                            sole_slip=slip,foot_loaded=loaded_feet)
    if loaded:
        error = np.asarray(centers)-desired_centers
        normals = np.asarray(orientations)[:,:,2]
        alignment = np.sum(normals*np.asarray(desired_rotations)[:,:,2],axis=1)
        result.update(face_center_rmse_m=np.sqrt(np.mean(np.sum(error**2,axis=1))),
                      mean_face_normal_error_deg=np.rad2deg(np.arccos(np.clip(alignment,-1,1))).mean(),
                      peak_face_speed_m_s=np.linalg.norm(np.array(velocities)[:,:3],axis=1).max())
    if swinging:
        if swing_reference is None:
            result.update(vars(swing))
        else:
            result.pop("amplitude")
            result["custom_reference"] = True
        recovery = np.array(times) >= 5
        if recovery.any():
            result.update(recovery_max_tilt_deg=angles[recovery].max(),
                          recovery_min_height_m=states[recovery,2].min(),
                          recovery_xy_excursion_m=np.linalg.norm(states[recovery,:2]-states[recovery,:2][0],axis=1).max())
    if loaded:
        result["grip"] = vars(grip)
    if shuttle:
        if pause_at_release:
            result["last_shuttle"] = shuttle.samples[-1].copy()
            stroke = (np.array(times) >= 2.30) & (np.array(times) <= 2.90)
            result["stroke_slip_m_s"] = float(np.max(np.asarray(slip)[stroke], initial=0.))
        if shuttle_samples is not None:
            shuttle_samples.extend(shuttle.samples)
        if output is not None:
            np.savetxt(output/"shuttle.csv",shuttle.samples,delimiter=",",header="time,x,y,z,vx,vy,vz",comments="")
        result.update(feed=vars(feed), min_miss_m=shuttle.min_miss_m, closest=shuttle.closest,
                      hit=shuttle.hit, net=shuttle.net, landing=shuttle.landing,
                      legal_return=bool(shuttle.hit and shuttle.net and shuttle.net["clear"]
                                        and shuttle.hit["point"][0] < 0 and shuttle.net["time"] > shuttle.hit["time"]
                                        and shuttle.landing and shuttle.landing["region"]=="opponent"))
    if output is not None:
        (output/"metrics.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    yield result


def tilt(qpos):
    return np.rad2deg(np.arccos(np.clip(1-2*(qpos[4]**2+qpos[5]**2),-1,1)))
