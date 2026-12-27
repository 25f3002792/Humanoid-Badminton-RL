"""Measured G1 court experiments. All launch states are fixed before reset."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import time

import mujoco
import numpy as np

from twist_baseline.controller import SOLVERS
from .experiment import run
from .reference import Forehand
from .shuttle import Feed
from .scene import Grip


def contact_feed(variation):
    offset = {"nominal": 0., "offset": .04, "wide": .35}[variation]
    return Feed(2.35, (-1.41834,-.77396+offset,.80759), (-2.01330,0.,1.48186))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["stand","motion","swing","contact","flight"])
    parser.add_argument("--racket", action="store_true")
    parser.add_argument("--amplitude", type=float, default=1.)
    parser.add_argument("--timing-offset-ms", type=float, default=0., help="Positive delays the swing")
    parser.add_argument("--duration-multiplier", type=float, default=1.)
    parser.add_argument("--wrist-roll-deg", type=float, default=0., help="Right wrist reference bias")
    parser.add_argument("--grip-roll", type=float, help="Physical shaft rotation in degrees (swing/contact default 96)")
    parser.add_argument("--xy", type=float, nargs=2)
    parser.add_argument("--heading", type=float, default=0., help="World yaw offset in radians")
    parser.add_argument("--variation", choices=["nominal","offset","wide"], default="nominal")
    parser.add_argument("--launch-position", type=float, nargs=3)
    parser.add_argument("--launch-velocity", type=float, nargs=3)
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--solver", choices=SOLVERS)
    parser.add_argument("--viewer", action="store_true")
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--camera", choices=["player","court"], default="player")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output directory")
    try:
        swing = Forehand(args.timing_offset_ms, args.duration_multiplier, args.amplitude, args.wrist_roll_deg)
    except ValueError as exc:
        parser.error(str(exc))
    if args.mode not in ("swing", "contact") and swing != Forehand():
        parser.error("Swing parameters require swing or contact mode")
    grip = None if args.grip_roll is None else Grip.rolled(args.grip_roll)
    feed = None
    if args.mode == "contact":
        feed = contact_feed(args.variation)
    elif args.mode == "flight":
        feed = Feed(0,(-2.,0.,1.3),(5.,0.,4.))
    if args.launch_position or args.launch_velocity:
        if feed is None:
            parser.error("Launch overrides require flight or contact mode")
        feed = Feed(feed.release,tuple(args.launch_position or feed.position),
                    tuple(args.launch_velocity or feed.velocity))
    with ExitStack() as stack:
        viewer = renderer = writer = camera = None
        start = None
        def draw(model, data, t):
            nonlocal viewer, renderer, writer, camera, start
            if start is None:
                if args.viewer:
                    from mujoco import viewer as mjviewer
                    viewer = stack.enter_context(mjviewer.launch_passive(model,data))
                if args.video:
                    import imageio.v2 as imageio
                    renderer = stack.enter_context(mujoco.Renderer(model,height=480,width=640))
                    writer = stack.enter_context(imageio.get_writer(str(args.output/"demo.mp4"),fps=50))
                camera = mujoco.MjvCamera()
                start = time.perf_counter()
            for cam in (camera, viewer.cam if viewer else None):
                if cam is None:
                    continue
                if args.camera == "court":
                    cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                    cam.fixedcamid = model.camera("court").id
                else:
                    cam.lookat[:] = data.qpos[:3]+np.array([.3,0,.1])
                    cam.azimuth, cam.elevation, cam.distance = 110,-14,3.5
            if renderer:
                renderer.update_scene(data,camera=camera)
                writer.append_data(renderer.render())
            if viewer:
                if not viewer.is_running():
                    raise SystemExit("Viewer closed before completion")
                viewer.sync()
                time.sleep(max(0,t-(time.perf_counter()-start)))
        result = run(args.output,args.mode,racket=args.racket,**vars(swing),
                     grip=grip,origin=args.xy,heading=args.heading,feed=feed,seconds=args.seconds,
                     display=draw if args.viewer or args.video else None, solver=args.solver)
    print(json.dumps(result,indent=2))
    if result["fall"] or result["warnings"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
