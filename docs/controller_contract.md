# TWIST controller contract

## Audit at 5c7a0c0

The Phase 1 adapter already loaded the SHA-checked TorchScript model in process,
validated joint and actuator order against the XML, sampled the supplied motion,
and ran torque-limited PD at every physics step. The headless demo separated the
viewer and clock from control. Three existing controller tests exercised standing
dynamics, wrist exclusion and history, and MotionLib reference parity.

The standing parity test supplied adapter constants, the adapter Euler helper and
a common reset pose to the upstream loop. It did not isolate errors in those
inputs, nonzero wrist targets or individual torque commands. Phase 1 kept wrist
targets at caller precision while upstream first converts the reference to float32.
The adapter resets facing +x (MuJoCo wxyz identity). Upstream writes [0,0,0,1]
directly to qpos (half-turn about z). Full trajectories from those two initial
headings need separate interpretation. Motion reset uses the clip pose and zero
velocity. The pinned deployment uses a Redis source and a wall clock, while the
adapter's demo samples exactly one tick ahead on simulation time.

History and inference were tied to an owned simulator, weights were reloaded for
every instance, and only the combined step exposed PD saturation. Stage timings,
device comparisons, isolated resets and independent nonstanding intermediate
comparisons were missing. Phase 1 Linux results are in docs/validation/linux-*.json.

## Pin and coordinate layout

The local asset manifest pins Yanjie Ze et al.'s TWIST at
`42d8c134739eee51f28d7cc0ff72a86728afb8dc`. The TorchScript SHA-256 is
`0ec24c54c1e1502f5c7bd27efb39ecc0630c06b5c01dc640a6d493d672fc515c`.
The loaded XML has a floating pelvis and 25 hinges, with nq=32, nv=31 and
nu=25. Every motor name matches its hinge and transmission destination.
Joint positions start at qpos[7], velocities at qvel[6]. The indices below
are zero-based motor indices, also the order of the 25 reference angles.

| Indices | Ordered joints | Kp (N·m/rad) | Kd (N·m·s/rad) | Absolute torque limit (N·m) |
|---|---|---|---|---|
| 0–5 left, 6–11 right | hip pitch, hip roll, hip yaw, knee, ankle pitch, ankle roll | 100,100,100,150,40,40 | 2,2,2,4,2,2 | 88,139,88,139,50,50 |
| 12–14 | waist yaw, roll, pitch | 150,150,150 | 4,4,4 | 88,50,50 |
| 15–19 left, 20–24 right | shoulder pitch, shoulder roll, shoulder yaw, elbow, wrist roll | 40,40,40,40,20 | 5,5,5,5,1 | 25 each |

## Motion references

Each 50 Hz sample is 33 finite float32 values in this order.

| Slice | Meaning |
|---|---|
| 0 | World-space root height in metres |
| 1:4 | World root roll, pitch, yaw (radians, XYZ roll/pitch/yaw convention) |
| 4:7 | Linear velocity in the instantaneous root frame, m/s |
| 7 | Root-frame angular velocity z component, rad/s |
| 8:33 | Absolute G1 joint angles, radians, in the table order |

The supplied clip stores world XYZ, unit xyzw root quaternion and 23 body
angles. MotionLib differences positions and relative quaternions at clip fps,
extends the last derivative and smooths with a 19-frame box filter. Sampling
interpolates position/joints linearly and orientation by upstream SLERP,
takes velocities at the lower frame, then inverse-rotates them by the sampled
orientation. Looping accumulates endpoint XY displacement. The supplied clip
inserts zero wrist roll. The reset qpos uses world XYZ followed by **wxyz** and
25 joint angles. The reference contains no world XY translation. The demo
initializes at t=0 and commands t=0.02 for its first physics interval.

A valid research reference represents one temporally coherent whole-body G1
trajectory. Height, attitude, velocities and leg/arm poses must describe the
same motion and frame. Retarget a badminton swing with feasible joint ranges,
continuous velocities, support-foot contacts and balance, then derive every
field from that trajectory. The numerical validator checks width and finiteness.
Dynamic feasibility, contact consistency and coverage by the training motions
require rollout evaluation. A hand pose or interception velocity alone leaves
the remaining reference fields undetermined.

## Policy tick

One 105-value current frame precedes ten prior 105-value frames in chronological
order, oldest first, yielding [1,1155] float32 for single-robot inference.
The adapter stores committed rows at policy-input precision. Upstream casts
its concatenated history to float32 immediately before inference.

| Current frame slice | Value |
|---|---|
| 0:31 | Reference with wrist entries 27 and 32 removed |
| 31:34 | Pelvis-site local gyro × 0.25 |
| 34:36 | Roll and pitch of the world orientation from the pelvis IMU framequat (wxyz) |
| 36:59 | Body angles minus 23 policy defaults |
| 59:82 | Body angular velocities × 0.05, with indices 4,5,10,11 zeroed |
| 82:105 | Previous raw 23 network outputs before action clipping |

The serialized network applies (obs − stored mean)/(stored std + 0.0001).
Its clamp bounds are infinite. Supply the scaled features above directly.
Body indices are 0–18 and 20–23. Policy defaults are
[-0.2,0,0,0.4,-0.2,0] on each leg, zero waist and
[0,±0.4,0,1.2] on the arms (left positive). The checkpoint returns
[B,23] for a batch of B observations. Body targets equal defaults plus
0.5 × clip(raw, −10, 10). Pass the two float32 reference wrist angles
directly to motors 19 and 24. Hold the 25 targets for 20 × 0.001 s.
Each tick uses float32 joint state in Kp(target − q) − Kd·dq and clips by
the table limits. Saturation counts actuator-ticks strictly exceeding a limit.

Standing reset sets world XYZ=[0,0,0.793], identity quaternion, leg and waist
defaults, arms [0,±0.2,0,1.2,0]. MuJoCo resets time, velocities and controls,
then runs forward kinematics. All ten history rows and the previous action
start at zero. The tracker uses no RNG. A caller implementing randomized
resets owns its generator and seed and passes the resulting qpos.

## In-process API

```python
from twist_baseline.controller import Controller, FrozenPolicy, STAND, pd_control

weights = FrozenPolicy()                 # verifies hash, eval mode, CPU by default
sim = Controller(weights=weights)        # independent physics and tracker
sim.reset()
obs = sim.tracker.observation(sim.data, STAND)  # pure preview
action = weights.infer(obs)              # diagnostic, no history update
target = sim.tracker.targets(sim.data, STAND)  # commits exactly one policy tick
torque, saturated = pd_control(target, sim.data)  # one tick, no physics mutation
```

For an externally owned compatible G1 model, instantiate `Tracker(weights)`
and call `reset()` at episode boundaries. Write torque to data.ctrl and call
mj_step, repeating PD at each physics tick. Alternatively `Controller.step(ref)`
performs the entire interval and returns the total saturated actuator-ticks.
Choose one consuming entry point per interval. The original
`Controller.observation(ref)` appends history for backward compatibility.
`tracker.last_action` and `tracker.history` expose live diagnostics. Copy
them for logging. `Motion.frame(seconds)` returns (reference, reset_qpos).

Share only read-only evaluation weights. Use one tracker and MjData per robot.
The loader sets the process's Torch intra-op thread count to one, preserving the
baseline timing configuration. Standalone Tracker users must supply the audited
qpos/qvel/IMU mapping. Controller checks the model on construction.
See [validation](../VALIDATION.md) for the scope and tolerances of parity tests.
