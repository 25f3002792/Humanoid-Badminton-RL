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

## CPU solver comparison

The controller uses the XML solver (PGS) by default. Passing `solver="Newton"`
or `solver="PGS"` to `Controller` or the court experiment selects the solver
on the runtime model before reset. Newton is an experimental departure from
upstream PGS. Both use the same iteration limit and timestep.

## Isolated Warp physics

In the separate MuJoCo 4.2 environment, `WarpPhysics(nworld)` uses Newton
and the pinned bare G1 XML. Its CUDA float32 `qpos`, `qvel` and `ctrl` views
share Warp storage. Use one Torch stream and clone views for snapshots.
`reset(qpos, qvel)` accepts shared vectors or one row per world and clears
controls. Defaults are standing pose and zero velocity. Each `step()` holds
the current 25 torques for 1 ms. `step(torques)` replaces them first.

`g1_badminton.warp_smoke` compares every step against CPU Newton using
the same float32 inputs. Errors are maxima across steps, worlds and
components. Overflow counts are distinct worlds per Warp flag.

## Batched Warp standing

`g1_badminton.warp_standing` uses the separate MuJoCo 4.2.0 environment.
It first replays 12 CPU Newton frames through the CUDA tracker with shared
IMU readings, joint states and prior actions. The absolute tolerances in
`ATOL` apply only to these shared inputs. Action tolerance propagates through
the 0.5 target scale and maximum gain of 150, allowing for float32 controls.
After clearing history, both loops start from the same float32 standing pose
and zero velocities. CUDA uses Warp IMU views, float32 policy inference and
float64 PD arithmetic with float32 torque writes. Each loop uses its own
actions and sensors. The summary samples standing metrics at 50 Hz using
the demo fall thresholds and checks state finiteness at 1 kHz.

`WarpController(sim, weights)` uses one frozen network. All live controller
views include a leading world dimension, even for one world. Write float32
references to `controller.tracker.reference` (N × 33) before `step()`.
The returned saturation counts, finite flags and overflow bits each have
N entries. `controller.reset(mask)` takes a CUDA bool vector of length N
and restores selected worlds to standing, clearing their tracker state
and targets. Omit the mask to reset all worlds. Keep all operations on the
same current Torch stream. Standalone `TensorTracker(weights)` retains
the unbatched API.

Run each size in a fresh process so allocator peaks apply to one run.
`peak_mib` reports separate Torch allocated, Torch reserved and Warp pool
high-water marks. They exclude CUDA context overhead and should not be
added. The JSON contains standing metrics for each world in row order.

```sh
out=runs/phase5c/batched/$(date +%Y%m%d-%H%M%S)
for n in 1 16 64 128 256; do
  ~/.venvs/badminton-warp/bin/python -m g1_badminton.warp_standing --worlds "$n" --seconds 15 --output "$out/$n" || break
done
```

## Dry court parity

`g1_badminton.warp_motion` uses the 96° racket for both motion and forehands.
Each CPU Newton loop starts from its Warp row's float32 placed pose at zero
time with zero velocity. Both consume the same 33 float32 values beginning
at 20 ms. The heterogeneous preset varies all four Forehand controls and
both Phase 4G offsets linearly across worlds. A separate 2.60 s command
probe compares targets against independent CPU trackers on reset states,
then clears history. Short runs exercise only the common forehand prefix
in physics. Each step checks the committed reference and both wrist targets.

`summary.json` pairs per-world metrics and Warp minus CPU differences.
Joint RMSE pools body joints and frames. Mean joint RMSE follows the court
runner's framewise convention. Face errors compare post-step poses with
reference FK at 50 Hz using center distance and full rotation angle.
Same-state FK checks compare Warp with CPU replay of each GPU state.
Slip uses the last physics tick's horizontal contact speed above 1 N,
left then right, before refreshing kinematics. Recovery uses the existing
5 s onward test for swings lasting at least 6 s and is null otherwise.
The runner records the entire requested horizon including any falls.
Exit status checks reference handling, FK, falls, recovery when applicable,
warnings, overflow and finiteness. Closed-loop metric differences are
reported without imposing unvalidated tolerances.

```sh
py=~/.venvs/badminton-warp/bin/python
out=runs/phase5c/dry/$(date +%Y%m%d-%H%M%S)
"$py" -m g1_badminton.warp_motion --mode motion --seconds 20 --output "$out/motion"
"$py" -m g1_badminton.warp_motion --mode swing --seconds 6 --output "$out/swing"
"$py" -m g1_badminton.warp_motion --mode heterogeneous --worlds 16 --seconds 6 --output "$out/mixed"
```

The full Phase 5C.3C.4 checks passed across 18 worlds. In the saved 20 s
locomotion run, Warp minus CPU peak loaded slip was +0.430 m/s on the left
and −0.298 m/s on the right. Recheck both feet against CPU Newton before
using Warp slip to rank future footwork policies.

## Phase 5C.3C.5 throughput

Run both backends in the same dedicated Warp environment. Each configuration
runs one fixed horizon per worker or world, with 15 s standing and 6 s dry
forehand. All rows use the same 96° court model and identical commands per
mode. The swing uses the positive endpoint of the heterogeneous parity preset.
Each CPU process owns a single-threaded tracker. Warp shares batched inference.

```sh
py=~/.venvs/badminton-warp/bin/python
out=runs/phase5c/throughput/$(date +%Y%m%d-%H%M%S)
"$py" -m g1_badminton.throughput --smoke --output "$out/smoke"
"$py" -m g1_badminton.throughput --output "$out/full"
```

Full runs sweep 1/2/4/6 workers and 1/16/32/64/128/256 worlds. Smoke runs
use the first two sizes and 40 ms per episode, covering only swing preparation.
Use `--cpu-only` for host diagnostics. In `summary.json`, initialization,
first frame (including lazy kernel loading or compilation) and ten warmup
frames precede a fresh reset. CPU reports the longest worker first frame and
warmup. Steady wall time spans earliest worker start to latest finish or a
CUDA-synchronized batch. It includes online commands per robot, transfers,
tracking, PD and physics. Episodes/s divides concurrent episodes by wall time.
Speedups use valid single-worker and fastest CPU frame rates within each mode.

Linux peak worker RSS sums include shared pages per process. Device peaks
cover the configuration lifetime in a fresh process. Torch allocated,
reserved and Warp pool figures are separate. CPU warnings count events,
Warp flags count affected worlds per type. Falls count each world once.

### Phase 5C.3C.6B.1 CUDA graph

Use `--profile --batch 256` for eager execution and add `--cuda-graph` for
replay. Use a fresh output directory for each run. The first eager frame
loads kernels. Capture time (`capture_s`) precedes warmup and the measured
reset. Capture errors stop the benchmark. Each replay reads the current
target and recomputes PD from live state on all 20 ticks. The profile
reports one `physics_graph` interval including tick diagnostics per frame.
Reference generation, transfers, policy inference and resets run outside
capture.

### Statistical CUDA graph validation

`graph_equivalence` writes a separate compact `summary.json`. The strict
`graph_parity` result retains its original component limits and verdict.
Use a fresh output directory for each invocation.

```bash
~/.venvs/badminton-warp/bin/python -m g1_badminton.graph_equivalence --batches 2 16 256 --seeds 11 23 47 --repetitions 20 --output runs/graph_equivalence/full
~/.venvs/badminton-warp/bin/python -m g1_badminton.graph_equivalence --batches 2 --seeds 11 --repetitions 1 --smoke --output runs/graph_equivalence/smoke-final
~/.venvs/badminton-warp/bin/python -m pytest -q tests_controller/test_graph_equivalence.py
```

Each seed and repetition schedules one paired block. Seeds randomize run
order and world assignment, while solver scheduling may still vary. Two
eager and two graph runs restore the same verified checkpoint and consume
identical references for 750 standing, 1,000 motion and 300 heterogeneous
forehand frames. The primary effect is graph minus eager. Each pair of
same-mode runs supplies a mean absolute repeat difference per metric.
Reference racket velocity uses consecutive desired centers 20 ms apart.
Slip is the peak loaded contact speed for each foot.

For each backend, compare 40 frames after selective reset with two
uninterrupted controls for continuing worlds and two fresh starts for
restarted worlds. Immediate state checks require exact equality. The
reset effect is the absolute selective-control difference minus the
absolute control-repeat difference, computed per matched world.

The following proposed absolute margins are fixed before evaluation.

| Metric | Margin |
|---|---:|
| Joint RMSE | 0.01 rad |
| Root height RMSE | 5 mm |
| Racket center, orientation and vector velocity RMSE | 20 mm, 2°, 0.15 m/s |
| Minimum pelvis height and maximum tilt | 10 mm, 2° |
| Saturation fraction | 0.005 |
| Peak slip per foot | 0.05 m/s |

Average worlds within each block. Require every paired 90% Student
interval strictly inside both margins (two one-sided tests at 5%).
The intervals assume independent blocks with approximately normal mean
effects. A fall or failed final-second forehand recovery anywhere fails
the case. With zero events the exact one-sided 95% upper bound on unsafe
block probability must be below 5%, requiring at least 59 blocks. Capture,
restore, reset, routing, diagnostic ownership, clock, finite-state and
overflow failures also fail validation. Exit codes are 0 for equivalent,
1 for failure and 2 for inconclusive, including healthy two-frame smokes.

Budget roughly 40–55 hours for all three batches on the laptop GPU.
Each batch runs 520,800 control frames including reset comparisons,
half eager. Saved eager throughput at 1, 16 and 256 worlds implies
about 37 hours using one world as a proxy for two. The estimate allows
additional time for replay, slip sampling, recording and checkpoint transfers.

### Provisional engineering approval for graph throughput

Batch 256 has provisional engineering approval for CUDA graph benchmarking.
In `graph_equivalence_production.json`, all 70 continuous comparisons met
their margins. We observed zero falls, recovery failures or unsafe blocks.
Capture preserved all 139 checked buffers. The formal behavioural verdict
remains **inconclusive**. Three independent blocks per case give a 63.16%
upper bound on unsafe block probability, above the 5% criterion. The
59-block minimum for zero events and all equivalence margins still apply.
Larger batches require their own validation.

The **dry throughput milestone is complete**. All three trials at each
size passed the benchmark health checks in `graph_throughput_results.json`.
The rates below divide total dry episodes by total timed seconds. Approval
stays provisional at 256 worlds. Scaling alone gives no equivalence verdict
for 512–2048 worlds.

| Worlds | Dry episodes/s |
|---:|---:|
| 256 | 63.02 |
| 512 | 82.33 |
| 1024 | 96.21 |
| 2048 | 106.85 |

Repeat the sweep in a fresh directory.

```sh
~/.venvs/badminton-warp/bin/python -m g1_badminton.graph_throughput --batches 256 512 1024 2048 --repetitions 3 --output runs/graph_throughput/$(date +%Y%m%d-%H%M%S)
```

Each trial resets all worlds and replays 300 heterogeneous dry forehand
frames. Synchronized timing includes device reference copies, inference,
graph replay and diagnostic recording. Reference preparation, reset, capture,
warmup and host health analysis run outside that interval. Peak MiB tracks
Torch and Warp allocator high-water marks separately in a fresh process per
batch. Each batch atomically updates `summary.json`, including failed attempts.
The sweep continues after allocation errors and exits nonzero for any error
or failed health check. A two-frame `--smoke` leaves recovery unassessed.

## Phase 5C.4A shuttle flight

Pass `BatchedShuttle(feeds, sim.device)` as the optional `shuttle` argument
to `WarpController` before warmup and capture. Each 50 Hz frame runs 20
shuttle ticks alongside physics. Standalone `step()` advances one millisecond.
Float64 RK4 uses gravity −9.81 m/s² and quadratic drag coefficient 0.22.
The first eligible tick starts at or after release within the CPU tolerance
of 1e-10 s. Ground and blocked net crossings freeze the interpolated position
and fractional-step velocity. The device bool vector `active` gates flight
while episode clocks continue. Controller reset restores selected launches,
clocks and enabled state. Use `shuttle.reset(feeds, mask=mask)` outside capture
to replace selected feeds from a full batch.

The six-world, 40-tick RTX 3050 Laptop smoke compared every tick against
`Shuttle.advance` with delayed releases, gating and selective reset. CUDA
graph position error (Euclidean metres) was zero at p50, 1.388e-17 at p95,
2.234e-17 at p99 and 2.776e-17 maximum. Velocity errors were zero throughout.

Phase 5C.4A regression recorded 107 passed and 10 skipped on CPU. The Warp
run passed 120 tests and had one missing-Matplotlib failure. After installation
the affected test passed on a targeted rerun.

## Phase 5C.4B swept racket contact

With `WarpPhysics(court=True)` and a shuttle, the controller samples the
simulated face at each end of every 1 ms step. The first sample comes from
forward kinematics at reset or the previous integrated state. Each subsequent
sample refreshes kinematics, subtree centres and velocities on the physics
stream. The face normal is the site's world-space local Z axis. Centre velocity
includes angular motion about the root subtree centre of mass.

`BatchedShuttle.step(before, after)` also accepts two standalone `RacketState`
batches. Like `Shuttle.advance`, it interpolates endpoint signed distances,
tests the closed disk, and uses the interpolated surface velocity for restitution.
Ground and blocked net crossings take priority on ties. After impact the
remaining interval uses the outgoing velocity and a fresh ground/net test.
Only the shuttle receives an impulse. The per-world `hit` flag prevents further
contacts until reset. Read `hit_time` (episode seconds), `hit_point`, `hit_normal`,
`surface`, `incoming` and `outgoing` on hit rows. Masked reset clears selected
records in place.

The CPU tensor smoke compared 16 worlds over three ticks to `Shuttle.advance`,
including a selective reset. Contact and stop flags agreed. Absolute tolerances
were 1e-11 for hit time, point, normal and velocities, 1e-11 m for final
position and 1e-10 m/s for final velocity.

On a CUDA host, allow roughly 5–15 seconds for the mixed collision smoke
and 30–120 seconds for controller replay with cached Warp kernels. Cold
compilation can take several minutes.

```sh
~/.venvs/badminton-warp/bin/python -m pytest -q tests_controller/test_warp_shuttle.py -k 'smoke or controller_replay' --tb=short
```

Run the following on a CUDA host. Allow roughly 15–60 seconds for shuttle
validation and several minutes for both regression suites with cached kernels.
These are estimates. The 32-world flight tests print progress every 500 ticks
and report pooled error percentiles and maxima. Verbose pytest reports each
regression as it finishes.

```sh
~/.venvs/badminton-warp/bin/python -m pytest -vs tests_controller/test_warp_shuttle.py
~/.venvs/badminton-warp/bin/python -m pytest -v tests tests_controller
```

## Phase 5C.4C shuttle scoring and replay

All nine targeted tests passed in 15.51 s on the RTX 3050 Laptop GPU
with cached kernels. Four CPU/CUDA pairs exercised short and full flight,
swept impacts and scoring. The ninth test replayed the captured controller
with different launches and selective reset. Scoring checks include the
order of contact and net crossing, the last recorded crossing, clearance,
landing region and legal return. Ties follow the scalar shuttle event order.

## Phase 5C.4D batched forehand

`WarpForehandEnv` uses the pinned frozen policy and the existing court
model with the Warp Newton solver. The provisional configuration is 256
worlds. Each row makes one decision. The first reset caches the common
2.22 s preparation, including the solver warm start, IMU, racket endpoints,
TWIST history, previous action and saturation counts. Later resets restore
selected rows in place so graph replay retains its original input addresses.

The scalar simulator suspends inside a PD interval at release. The batch
returns the same launch observation and defers the remaining shared frames
until step. The 1 ms clock gates flight independently. The 33-value reference
stays nominal through each row's 2.40 or 2.52 s branch. The graph replays
20 PD, robot and swept shuttle ticks per controller frame. The loaded-foot
speed reduction uses fixed contact capacity to avoid dynamic CUDA indexing.
The first fall freezes that row's outcome while the batch finishes. Recovery
uses the 5–6 s window and rejects solver overflow or nonfinite state.

The nominal zero-action test observed 256 legal returns and 256 recoveries
in 256 copies of the same feed. The mean shaped reward was 15.9347
(scalar 15.9352). All seven final observation coordinates agreed with the
scalar rollout within 0.005 in their native units. The test restored
128 rows exactly and checked replay within 1e-4. Parallel contact reductions
can vary slightly across runs. These checks cover nominal behaviour only.
See the [batch API](forehand_env.md#phase-5c4d-batched-cuda-decisions).

With cached kernels, allow about a minute for the targeted CUDA checks
and another minute for the sandbox regression. The combined GPU run passed
17 tests in 46.02 s, including 17.41 s for nominal rollout and selective
replay. The sandbox regression passed 114 tests and skipped 19 in 42.02 s.
Cold Warp compilation may add several minutes.

```sh
~/.venvs/badminton-warp/bin/python -m pytest -q tests_controller/test_warp_shuttle.py tests_controller/test_warp_env.py --tb=short --durations=4
~/.venvs/badminton-warp/bin/python -m pytest -q tests tests_controller --tb=short --disable-warnings
```

## Phase 5C.4E provisional engineering approval

The paired run passed with 256/256 joint classifications matching, reward
MAE 0.001783, exact checkpoint restoration, zero nonfinite values and zero
overflows. This provisionally approves the batched environment for engineering
benchmarks. Formal equivalence and larger validation are deferred.

## Phase 5C.5 full environment throughput

Use a fresh directory per command. The last command runs the entire matrix.
The two preceding commands run its halves independently.

```sh
py=~/.venvs/badminton-warp/bin/python
$py -m g1_badminton.env_throughput --smoke --output runs/phase5c5/smoke
$py -m g1_badminton.env_throughput --cpu-only --output runs/phase5c5/cpu
$py -m g1_badminton.env_throughput --gpu-only --output runs/phase5c5/gpu
$py -m g1_badminton.env_throughput --output runs/phase5c5/full
```

Allow roughly 6–12 minutes for CPU and 4–12 minutes for GPU with cached
kernels. These planning estimates extrapolate from the smoke run and prior
dry-court scaling. The largest batches may exhaust 4 GiB. Each configuration
uses fresh processes. Completed configurations, including failures, go to
`progress.jsonl` and an atomically replaced `summary.json`. After interruption,
repeat the same command with `--resume` to restart the unfinished configuration.

The default seed 55 produces 64 feed/action pairs from the mixed Phase 5C.4E
design. All use shaped rewards and a six-second limit, including the randomized
actions from short-limit probes. CPU pools of 1, 2, 4 and 6 workers divide
three copies of the panel. CUDA batches of 64, 128, 256, 512, 1024 and 2048
tile the same panel and run three reset/step cycles. Smoke uses five cases
covering all stages, one CPU worker, five CUDA worlds and two measured cycles.

Rates divide measured totals by synchronized wall time including reset,
action transfer, rollout and diagnostics. One decision completes each episode.
Scalar physics counts actual ticks through termination. Graph replay executes
3,780 ticks per world even when scoring stops early. The first 2,220 cached
ticks and graph capture are timed separately. Warmup includes a full decision
and lazy policy setup. Reset and rollout seconds sum across workers or batches.
CPU memory sums worker peak RSS. CUDA reports sampled device usage and separate
Torch and Warp allocator peaks, which can overlap. Nonfinite counts cover
episodes with invalid observations, rewards or robot state. Overflow counts
cover scalar capacity warnings and Warp overflow flags.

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
