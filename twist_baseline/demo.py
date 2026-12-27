"""Run the frozen checkpoint in dynamic MuJoCo, with measurable pass/fail output."""
import argparse
from contextlib import ExitStack
import json
import platform
import time
from pathlib import Path

import mujoco
import numpy as np
import torch

from .controller import BODY, Controller, ROOT, SOLVERS, STAND, euler
from .motion import Motion


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["stand", "motion"], default="stand")
    parser.add_argument("--seconds", type=float, default=None)
    parser.add_argument("--solver", choices=SOLVERS)
    parser.add_argument("--viewer", action="store_true")
    parser.add_argument("--realtime", action="store_true")
    parser.add_argument("--output", type=Path, required=True, help="New output directory; never overwritten")
    parser.add_argument("--video", action="store_true", help="Optional imageio + imageio-ffmpeg")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output directory already exists; choose a new run name")
    if args.seconds is not None and (not np.isfinite(args.seconds) or args.seconds < 0.02):
        parser.error("--seconds must be finite and at least 0.02")
    args.output.mkdir(parents=True)
    setup_start = time.perf_counter()
    controller = Controller(solver=args.solver)
    motion = Motion() if args.mode == "motion" else None
    duration = args.seconds if args.seconds is not None else (motion.duration if motion else 30.0)
    if motion:
        controller.reset(motion.frame(0)[1])
    load_seconds = time.perf_counter()-setup_start
    rows, timings, failure, saturation = [], [], None, 0
    with ExitStack() as stack:
        viewer = None
        renderer = None
        writer = None
        if args.viewer:
            from mujoco import viewer as mjviewer
            viewer = stack.enter_context(mjviewer.launch_passive(controller.model, controller.data))
            viewer.cam.distance = 3.0
        if args.video:
            import imageio.v2 as imageio
            renderer = stack.enter_context(mujoco.Renderer(controller.model, height=480, width=640))
            writer = stack.enter_context(imageio.get_writer(str(args.output / "demo.mp4"), fps=50))
            camera = mujoco.MjvCamera()
            camera.distance, camera.azimuth, camera.elevation = 3.0, 135, -15
        start = time.perf_counter()
        for step in range(round(duration/0.02)):
            if viewer is not None and not viewer.is_running():
                failure = "viewer_closed_before_completion"
                break
            reference = motion.frame((step+1)*0.02)[0] if motion else STAND
            t0 = time.perf_counter()
            saturation += controller.step(reference)
            timings.append(time.perf_counter()-t0)
            data = controller.data
            rpy = euler(data.qpos[3:7])
            tilt = np.arccos(np.clip(1-2*(data.qpos[4]**2+data.qpos[5]**2), -1, 1))
            joint_rmse = np.sqrt(np.mean((data.qpos[7:][BODY]-reference[8:][BODY])**2))
            rows.append([data.time, *data.qpos[:3], tilt, joint_rmse,
                         data.qpos[2]-reference[0], *rpy, *data.qpos[7:]])
            if data.qpos[2] < 0.4 or tilt > np.deg2rad(75):
                failure = "fall_threshold_crossed"
                break
            if viewer is not None:
                viewer.cam.lookat[:] = data.qpos[:3]
                viewer.sync()
            if writer is not None:
                camera.lookat[:] = data.qpos[:3]
                renderer.update_scene(data, camera=camera)
                writer.append_data(renderer.render())
            if args.realtime or args.viewer:
                time.sleep(max(0, (step+1)*0.02-(time.perf_counter()-start)))
        wall = time.perf_counter()-start
    rows = np.asarray(rows)
    np.savetxt(args.output / "trajectory.csv", rows, delimiter=",",
               header="time,x,y,z,tilt,joint_rmse,height_error,roll,pitch,yaw,"+
               ",".join(f"joint_{i}" for i in range(25)), comments="")
    warnings = {mujoco.mjtWarning(i).name: int(w.number) for i, w in enumerate(controller.data.warning) if w.number}
    result = dict(mode=args.mode, success=failure is None and not warnings, failure=failure,
                  simulated_seconds=float(controller.data.time), requested_seconds=duration,
                  wall_seconds=wall, setup_seconds=load_seconds,
                  realtime_factor=float(controller.data.time/wall), control_steps=len(rows),
                  mean_control_compute_ms=float(np.mean(timings)*1000),
                  p95_control_compute_ms=float(np.percentile(timings, 95)*1000),
                  min_pelvis_height=float(rows[:, 3].min()), max_tilt_deg=float(np.rad2deg(rows[:, 4].max())),
                  mean_joint_rmse_rad=float(rows[:, 5].mean()),
                  root_height_rmse_m=float(np.sqrt(np.mean(rows[:, 6]**2))),
                  final_xy=rows[-1, 1:3].tolist(), saturation_fraction=saturation/(len(rows)*20*25),
                  mujoco_warnings=warnings, python=platform.python_version(),
                  torch=torch.__version__, mujoco=mujoco.__version__, numpy=np.__version__,
                  device="cpu", torch_threads=torch.get_num_threads(),
                  viewer=args.viewer, video=args.video, realtime=args.realtime)
    if args.solver is not None:
        result["solver"] = args.solver
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))
    if not result["success"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
