# Can frozen TWIST execute a badminton forehand?

**Yes, for a stationary G1 and a local, timed feed in this simulator.** With the
85 g racket and a 96° rotation about its shaft, two of three predetermined feeds
produced a swept contact, net clearance and a landing in the opponent's singles
court. All three episodes completed recovery. There is one scripted swing,
one release time and no perception or online interception decision.

## Court and payload

World x runs toward the opponent, y across court width, z upward. The court
is 13.40 × 6.10 m, with 5.18 m singles width, 40 mm markings, a short service
line 1.98 m from the net and doubles long service line 0.76 m inside each
baseline. The posts sit on the doubles sidelines. The net spans 6.10 m and
has a 0.76 m fabric depth. The top rises linearly from 1.524 m at center to
1.55 m at each post. A landing target at (2,0) is visual only. The scene
retains the original MuJoCo plane, solver and friction. Court geoms cannot
alter robot contacts. Dimensions follow the [BWF Laws, §§1 and 4](https://www.badminton.no/contentassets/c0b5fd676d9a4a10bd7a14c673a7bad0/section-4.1---laws-of-badminton---26-april-2025-v5.0-1--1.pdf).

The actuated right wrist-roll link carries fixed pitch and yaw links, then
the fixed rubber hand. A jointless child of that hand carries the racket.
The grip origin is 45 mm along hand-local +x. Base wxyz is
(0.5, −0.5, 0.5, −0.5). Racket-local +x points along the shaft, +z is the
face normal, and the center is 0.490 m along +x from the grip origin. A grip
rotation is about this local shaft, applied before simulation.

| Component | Geometry | Mass |
|---|---|---:|
| Handle | 150 mm long, 13 mm radius, centered on grip | 35 g |
| Shaft | 315 mm long, 4 mm radius | 16 g |
| Rim | 24 cylindrical segments around a 100 mm radius circle, 4 mm tube radius | 30 g |
| String bed | 100 mm radius, 1 mm thick disk | 4 g |

The head center is 565 mm from the butt. The nominal envelope is approximately
669 × 208 mm including the rim. These are modeling assumptions for an adult
racket. Each geom contributes its specified mass once. MuJoCo computes a
center of mass 239.8 mm along +x from the grip and principal moments of
0.0046581, 0.0044998 and 0.0001616 kg·m². `scene.Grip` exposes translation,
quaternion, total mass and rim mass fraction. Varying that fraction shifts
mass toward or away from the head at fixed total weight. Racket geoms are
excluded from MuJoCo contacts. This models a rigid grasp without finger
forces, shaft flex, frame strikes, string deflection or racket/body collisions.

## Generating and measuring the swing

The mocap clip supplies a tracking control. For the stationary experiment,
the reference starts from the validated standing pose. Eight timed poses cover
settling (0–0.8 s), ready (to 1.5), backswing (to 2.3), forward stroke (to
2.85), follow-through (to 3.25), recovery (to 4.3) and hold (to 6). Waist
yaw, counter-arm pitch and right shoulder, elbow and wrist move together.
All use the same quintic blend with zero velocity and acceleration at the
knots. The pelvis and both leg chains retain their common standing geometry,
so reference feet stay fixed and reference root velocities are zero. A common
world translation/yaw places the entire trajectory. FK derives desired face
pose from these same joints. The independent dynamic simulation supplies the
actual face pose and velocity. Every reference joint stayed at least 0.262 rad
inside its modeled limits. The sampled actual margin at 96° was 0.205 rad.

The frozen CPU policy runs at 50 Hz and PD at 1 kHz. Actual face velocity
includes angular motion at the face center. A finite-difference test validates
its world linear velocity and the time derivative of its normal. The following
dry swings used the base grip. Peak speed is the largest 50 Hz sample of the
instantaneous face-center speed.

| Fraction of joint excursion | Peak speed (m/s) | Face-center position RMSE (m) | Mean face-normal error | Result |
|---:|---:|---:|---:|---|
| 0.50 | 2.04 | 0.082 | 3.42° | Recovered |
| 0.75 | 3.02 | 0.082 | 3.63° | Recovered |
| 1.00 | 3.97 | 0.084 | 3.95° | Recovered |

At full amplitude with the 96° grip, the desired and actual forward-stroke x
excursions were 0.995 and 0.992 m. Across the complete episode, face-center RMSE
was 0.0844 m and mean face-normal error was 4.04°. Both feet had loaded floor
contacts at every sampled forward-stroke frame. Maximum tangential contact
speeds in that window were 0.0096 and 0.0152 m/s (left/right). Over the full
episode, settling raised those peaks to 0.292 and 0.454 m/s. Ankle XY drift
from the first frame peaked at 16 and 19 mm. Contact speeds use the world
velocity at each sole contact carrying more than 1 N normal load. Final
recovery (5–6 s) held pelvis height above 0.7807 m, tilt below 4.30°, and
horizontal pelvis excursion below 2.2 mm.

## Controls and payload comparison

Before adding the racket, the original 15 s standing and 20 s mocap
trajectories matched the saved Phase 1 CSVs byte for byte. With court geometry
at the identical starting poses, every sampled root XYZ and joint angle matched
the original. The table below uses paired own-half launches at (−3,0) for
standing/mocap, and (−2,0) for swinging. Translating the floating model changes
floating-point contact evolution slightly over long rollouts, hence the separate
identical-pose control. No listed run fell or produced a MuJoCo warning.

| Mode / payload | Min pelvis m | Max tilt ° | Body joint RMSE rad | Height RMSE m | Saturated actuator-ticks | Control mean / P95 ms |
|---|---:|---:|---:|---:|---:|---:|
| Stand 15 s / bare | .7802 | 5.39 | .0629 | .0115 | 5.46% | 2.65 / 3.49 |
| Stand 15 s / base grip | .7794 | 6.00 | .0647 | .0121 | 2.72% | 2.48 / 3.07 |
| Stand 15 s / 96° | .7794 | 6.00 | .0647 | .0121 | 2.74% | 2.35 / 2.64 |
| Mocap 20 s / bare | .7505 | 12.03 | .1023 | .0153 | 9.87% | 1.89 / 2.48 |
| Mocap 20 s / base grip | .7477 | 12.09 | .0974 | .0138 | 4.66% | 2.12 / 3.33 |
| Mocap 20 s / 96° | .7475 | 12.05 | .0974 | .0138 | 4.66% | 1.98 / 2.74 |
| Dry swing 6 s / 96° | .7798 | 6.00 | .0634 | .0115 | 3.04% | 2.58 / 3.32 |

Body error is the mean of per-frame RMSE over the 23 policy joints. Saturation
counts torque commands exceeding the limit before clipping. Latency sums
observation, inference, PD and robot stepping per 20 ms interval, excluding
diagnostics, shuttle, rendering and sleeps. Loaded mocap remained upright but
the racket can accumulate substantial world-position error as the root XY and
heading drift. In the native-pose base-grip clip the face-center error was
1.58 m RMS. The policy has no absolute root-XY tracking input.

## Feed design, physics and results

After the dry swing, the actual face center at 2.60 s was used to design a
local feed. Back-integrating 250 ms with desired incoming velocity (−1.8,0,−1)
gave a release at t=2.35 s, position (−1.41834, −0.77396, 0.80759) m and
velocity (−2.01330, 0, 1.48186) m/s. All trials integrate **forward** from
these rounded initial values. The lateral variations shift launch y by +0.04 m
and +0.35 m. All nine grip/feed combinations used the same frozen swing,
feed timing and launch velocities. These are fixture trials selected using
the nominal trajectory, so their counts do not estimate a general success rate.

| Grip roll | Nominal | +4 cm lateral | +35 cm lateral |
|---|---|---|---|
| 0° | Contact, own-side landing | Contact, own-side landing | Miss |
| 80° | Contact, 0.191 m below net top | Contact, 0.234 m below net top | Miss |
| 96° | Contact, 0.215 m clearance, in | Contact, 0.119 m clearance, in | Miss |

![Desired and simulated racket center during the forward stroke, and the nominal shuttle trajectory under each grip setting](validation/phase3/forehand.png)

For the nominal feed, the base grip sent the shuttle downward at −3.82 m/s.
The 80° grip sent it upward at +3.60 m/s but provided insufficient clearance.
At 96°, contact occurred at 2.599996 s and (−1.894, −0.774, 0.862) m. The
world face normal was (0.741, 0.070, 0.668). Incoming shuttle velocity was
(−1.800, 0, −1.000), contact-point surface velocity was (3.872, 0.355, 0.230),
and outgoing velocity was (4.933, 0.637, 5.070) m/s. Net crossing was at
3.1023 s, z=1.7432 m. The shuttle landed at (1.372, −0.352) m at 3.6659 s.
The +4 cm case landed at (1.211, −0.314) m. The wide case fell on the
player's side without contact. The fixed visual target supplies no force or
velocity correction.

Flight reuses the generic project's RK4 gravity and quadratic drag model
(k=0.22/m, still air). Each 1 ms tick tests the point shuttle against the
actual moving circular face using endpoint signed distances and interpolated
normals. An on-disk crossing applies restitution 0.8 relative to the local
surface velocity, including angular velocity crossed with the offset from
the face center. The remaining fraction of the tick continues in free flight.
Ground, net and impact candidates are ordered by crossing time. A failed net
crossing stops the flight at the fault; a clear crossing continues to landing.
The singles boundary includes its lines. The experiment follows the first hit
through to outcome. It omits subsequent racket contacts and reaction impulses
on the robot. Net and shuttle are a geometric fault surface and an aerodynamic
point respectively. The cork/skirt marker has a fixed visual orientation.
The model omits body collisions, around-post returns, spin, feather tumbling,
mesh deformation and measured equipment calibration.

Independent flight controls from (−2,0,1.3) with velocities (5,0,4) and
(5,0,0) produced a clear crossing and a below-net fault respectively. The
clear flight landed at (1.265,0). These controls have no racket impact.

## Reproduce Phase 3 on the WSL laptop

Run from the repository root. Each demo creates a fresh directory. Omit display
flags for headless execution, append `--viewer` for WSLg, or append `--video`
for MP4. The player camera follows the robot. `--camera court` gives the fixed
court view. `--xy X Y` sets the initial root position, and `--heading` sets
yaw offset in radians.

```bash
py=.venv-twist/bin/python
out=runs/phase3-replay-$(date +%s)
$py -m pytest -q tests tests_controller
$py -m twist_baseline.demo --mode stand --seconds 15 --output "$out/original-stand"
$py -m twist_baseline.demo --mode motion --seconds 20 --output "$out/original-motion"
$py -m g1_badminton.demo stand --output "$out/court-stand"
$py -m g1_badminton.demo motion --output "$out/court-motion"
for roll in 0 80 96; do
    for mode in stand motion; do
        $py -m g1_badminton.demo "$mode" --racket --grip-roll "$roll" --output "$out/$mode-$roll"
    done
    $py -m g1_badminton.demo swing --grip-roll "$roll" --output "$out/swing-$roll"
    for feed in nominal offset wide; do
        $py -m g1_badminton.demo contact --variation "$feed" --grip-roll "$roll" --output "$out/contact-$roll-$feed"
    done
done
# Only on Phase 3 revision d543c75. Phase 4A rejects amplitudes below 0.85.
for amp in 0.5 0.75; do
    $py -m g1_badminton.demo swing --amplitude "$amp" --output "$out/swing-base-$amp"
done
$py -m g1_badminton.demo flight --camera court --output "$out/flight-clear"
$py -m g1_badminton.demo flight --launch-velocity 5 0 0 --output "$out/flight-net"
$py -m g1_badminton.demo stand --xy 0 0 --output "$out/native-stand"
$py -m g1_badminton.demo motion --xy 0.49070802330970764 1.6854079961776733 --output "$out/native-motion"
```

Each run writes JSON metrics and two separate 50 Hz archives. The reference
archive contains time, the 33-value command, desired qpos, face center and
rotation. The actual archive contains time, measured qpos, face center,
rotation, world linear/angular velocity, foot XY, contact speed and support
flags. Shuttle CSV contains world position and velocity from release until
termination at 1 kHz plus interpolated event samples. The archive includes
the outgoing velocity at the impact time. The JSON records both impact
velocities. The [experiment metrics](validation/phase3/experiments.json),
[nominal reference](validation/phase3/reference.npz),
[actual robot trace](validation/phase3/actual.npz) and
[shuttle trace](validation/phase3/shuttle.csv.gz) preserve the 96° nominal
example and the experiment comparisons.

**Phase 4 decision.** Proceed with bounded feed-timing and interception
experiments using the fixed low-level policy. Establish a held-out success
region and sensitivity to grip, drag and restitution before expanding to
broader play. Real grip feasibility, racket dynamics and shuttle calibration
remain open. No learned autonomous badminton behavior was evaluated.

## Phase 4A parameterized forehand

Use `g1_badminton.reference.Forehand(timing_offset_ms=0, duration_multiplier=1,
amplitude=1, wrist_roll_deg=0)` and call the instance with seconds to obtain
the 33-value reference and qpos. The same keywords work with `forehand(t, ...)`
and `experiment.run` in swing and contact modes.

| Parameter | Tested endpoints | Meaning |
|---|---:|---|
| Timing offset | −120, +120 ms | Positive delays all knots, leaving feed time unchanged |
| Duration multiplier | 0.85, 1.15 | Scales knot distances from 2.60 s before applying the offset |
| Amplitude | 0.85, 1.15 | Scales all seven excursions from standing |
| Wrist roll | −10°, +10° | Adds to right wrist reference after scaling |

Wrist bias ramps up from ready to backswing, holds through follow-through and
fades during recovery using the same quintic interpolation. Root velocities
remain zero. The latest reference recovery ends at 4.675 s. Swing and contact
now default to the validated 96° physical mount. Only `--grip-roll` changes
that mounting angle. Default nominal contact reproduced every saved Phase 3
reference and actual array exactly and returned the shuttle legally.

All 25 six-second dry swings (default, eight individual endpoints and 16
corners) recovered with zero falls or MuJoCo warnings. Peak racket speed was
2.79–5.59 m/s, center RMSE 79.1–97.7 mm, mean body joint RMSE 0.0623–0.0643 rad,
maximum tilt 6.003° or less and torque saturation 2.98–3.16%. Minimum joint
margin was 0.2618 rad at reference knots and 0.2047 rad in sampled robot poses.
During 5–6 s, pelvis height stayed above 0.7806 m, tilt below 4.30° and XY
excursion below 2.5 mm. These samples support stationary dry swings within
the proposed bounds. Interior combinations and return success away from
the nominal settings remain unverified.

```bash
py=.venv-twist/bin/python
out=runs/phase4a/replay-$(date +%s)
$py -m g1_badminton.demo contact --output "$out/nominal"
$py -m g1_badminton.demo swing --timing-offset-ms 120 --duration-multiplier .85 --amplitude 1.15 --wrist-roll-deg 10 --output "$out/fast"
$py -m g1_badminton.sweep --output "$out/sweep"
$py -m pytest -q tests tests_controller
```

The sweep writes `summary.csv` alongside the per-case archives and metrics.

## Phase 4B empirical reachability

The headless runner samples uninterrupted arrival states at world x = −1.894 m
using a separate seeded Latin hypercube per split. It varies y [−0.924, −0.624] m,
z [0.73, 1.00] m, vx [−2.3, −1.3], vy [−0.35, 0.35], vz [−1.45, −0.55] m/s
and arrival [2.48, 2.72] s rounded to 1 ms. It integrates backward 250 ms to
set each launch before selecting any swings. Forward trials use the existing
shuttle physics, 96° grip and six-second episode. Arrival is a feed descriptor,
so contact can precede or follow it.

Use multiples of four trials (minimum 12). Each feed gets the same four methods.

- **Fixed** uses the Phase 4A defaults.
- **Random** draws independent uniform parameters within Phase 4A bounds.
- **Latin** uses a separate Latin hypercube over the four swing parameters.
- **Focused** perturbs the best of the first three exploration attempts by
  up to 12% of each parameter span, clipped to bounds. Ranking prioritizes
  recovery, legal return, contact, disk distance and landing error in order.
  On validation and test feeds it replays a swing from the three closest
  exploration feeds by normalized Euclidean distance. Recovery, legal return
  and contact take priority over proximity. Evaluation outcomes never guide
  swing selection. The exploration advantage from retries makes its focused
  results unsuitable as an independent performance estimate.

```bash
py=.venv-twist/bin/python
$py -m g1_badminton.reachability --trials 32 --seed 42 --output runs/phase4b/smoke
# Optional larger run with 150 exploration, 50 validation and 50 test feeds
$py -m g1_badminton.reachability --trials 1000 --seed 42 --output runs/phase4b/map
```

Use fresh directories. Append `--resume` to the same command to continue
from the last complete line in `progress.jsonl` or rebuild reports. Keep
`config.json` and the journal together. The runner verifies settings and
reconstructs each saved trial before continuing.

`trials.csv` and `trials.npz` store the launch, arrival, action and outcome.
Blank numeric cells (NPZ NaN) denote unavailable events. Minimum miss distance
uses point-to-disk distance at 1 kHz, zero on swept impact. Contact speed uses
the actual face center, with local surface speed and world unit normal also
recorded. Landing error is horizontal distance to (2, 0) m for any landing.
A net fault stops flight before landing. Recovery requires six seconds without
falls or warnings, and over 5–6 s height ≥0.77 m, tilt ≤5° and pelvis XY
excursion ≤5 mm. Saturation is the fraction of actuator-ticks clipped.
`summary.json` separates trial counts from distinct feeds. `position.png` and
`arrival.png` show feeds with at least one observed hit or return over feeds
sampled per bin. Grey cells have no samples. Failure after four attempts
leaves physical reachability unresolved.

**Seed 42 smoke run.** Nine contacts and six legal returns across 32 trials,
all on three of four exploration feeds. Neither validation feed nor either
held-out feed had a contact. Their closest gaps were 6.9 and 24.2 mm by
split. All trials recovered with mean saturation 3.03%. Simulation averaged
0.82 trials/s, about 20 minutes for 1,000 trials before setup and reporting.
This small run checks the pipeline and cannot establish a success region.

## Phase 4C release-time interception

`g1_badminton.planner.plan(observation, traces, limits, method)` takes a
`Feed` containing only the current time, position and velocity. The benchmark
makes one decision at release from this exact state. It can compute that
decision before replaying the deterministic episode because every action
follows the same nominal preparation through the branch. No future shuttle
samples, arrival descriptors or evaluation outcomes enter planning.

The first branch at least 50 ms after observation is used (2.40 or 2.52 s).
Eight choices per branch include the original stroke and seven Phase 4A
variants blended in with a 160 ms quintic. Fifteen independent six-second
dry rollouts suffice because the nominal stroke is shared. The bank stores
measured world centers, normals and twists at 50 Hz. Interpolation of these
actual trajectories accounts for execution delay. Signed plane-crossing lag
is actual minus reference time at x = −1.894 m (nominal +23.1 ms). Some late
changes cross ahead of the reference. Only positive lag adds to the minimum
time required after branching. The measured path is never shifted twice.

### Candidate gates and ranking

The saved Phase 4B map supplies 600 exploration trials. Recovered contacts
span 2.482–2.712 s and 2.258–5.033 m/s center speed. Maximum recovered
saturation is 3.138%. These empirical gates are specific to this feed schedule.
The loader uses only launch states from the selected evaluation split and
rejects overlap with exploration.

1. Integrate incoming flight with the existing RK4 drag and gravity model at
   5 ms for up to 550 ms. Find the first swept crossing of each measured
   racket disk. Require recovery, acceptable saturation, time and speed
   within the exploration envelope, and enough time for execution lag.
2. Earliest takes the first feasible contact in time. Scored computes the
   contact surface velocity including angular motion and uses the same
   restitution and shuttle physics at 20 ms for up to 2.5 s after impact.
3. Maximize `4L + 2C + 0.5H + S`. L is one for predicted net clearance and
   legal opponent landing. C is the center margin `max(0, 1 − radius/0.10 m)`.
   H is clearance divided by 0.30 m, capped at one and zero for failures.
   Stability `S = 1 − 0.5 × (recovery tilt / 5° + saturation / exploration maximum)`
   uses dry measurements. The weights prioritize legal returns, then favor
   centered contact, clearance and stable execution. They are heuristics.
4. An empty set produces `no_feasible_interception`. The robot slows the
   ongoing stroke and returns to standing. Physical outcomes of withdrawals
   count in all rates. A declined feed may be reachable with other motions.

### Paired evaluation

Use the Phase 4B 1,000-trial map above. Run each command in a fresh directory.
The second command evaluates all 50 held-out feeds with all three methods.

```bash
py=.venv-twist/bin/python
$py -m g1_badminton.interception --limit 8 --output runs/phase4c/smoke
$py -m g1_badminton.interception --split test --output runs/phase4c/heldout
$py -m pytest -q tests tests_controller
```

The first eight validation feeds gave the following results. Each method
recovered 8/8 with zero falls. Mean miss includes hits at zero and withdrawals.

| Method | Contacts | Legal | Declines | Mean miss mm | Mean / p95 planning ms | Matched contact error mm / ms |
|---|---:|---:|---:|---:|---:|---:|
| Fixed | 5/8 | 4/8 | 0 | 18.4 | 0 / 0 | 0.109 / 0.054 |
| Earliest | 5/8 | 4/8 | 3 | 51.9 | 3.90 / 4.10 | 0.164 / 0.082 |
| Scored | 5/8 | 5/8 | 3 | 51.9 | 9.95 / 16.07 | 0.210 / 0.106 |

Mean 100 ms incoming position error against 1 ms simulator samples was
2.0 × 10⁻¹¹ m for every method under identical physics and exact observations.
Contact errors include only the five matched predictions per method. Fixed
forecasts are offline diagnostics. Latencies exclude calibration and simulation.
The simulator reserves lead time without enforcing wall-clock deadlines.
One additional legal return in eight feeds cannot establish generalization.
See `calibration.json`, `trials.csv`, `summary.json` and the dry archives
in each output directory.

## Phase 4D demonstration dataset

The generator reads only Phase 4C dry trajectories and the exploration-derived
limits and trace metadata from `runs/phase4c/smoke`. It constructs fresh
Latin hypercube feeds in the Phase 4B ranges using independent training and
validation streams (approximately 80/20) before search. Every attempt on a
feed stays in that partition. There is no test-feed input. Validation
demonstrations are optimized labels, unsuitable for unbiased policy evaluation.

Each method receives the same rollout budget per feed. Adaptive search starts
with the scored planner action (nominal when declined), tries one uniform draw,
then perturbs the best action found on that feed. It ranks recovery, legal
return, contact, disk gap and landing error in that order. Gaussian standard
deviation starts at 22% of each parameter range and shrinks by 20% per step
to a 4.5% floor. Actions are clipped to Phase 4A bounds. Random search draws
independent uniform actions. Both execute Phase 4C's causal transition.
A success requires a legal return and Phase 4B recovery.

Use only `observation` for decision inputs. It contains launch time, position
and velocity, the latest available 50 Hz nominal robot qpos and timestamp,
branch time and frozen planner predictions. Predictions describe the prior
before search. Null contact features indicate no feasible candidate.
Each record also contains `action` (the four target parameters), `outcome`
(measured after execution), success and search metadata. Historical outcomes
guide offline label search only. Keep feed IDs, methods and attempt numbers
out of policy inputs. All successful attempts are retained, so multiple labels
may share an observation. Failures describe individual actions, not physically
unreachable feeds.

```bash
py=.venv-twist/bin/python
$py -m g1_badminton.demonstrations --output runs/phase4d/smoke
$py -m g1_badminton.demonstrations --output runs/phase4d/smoke --verify
# Optional 1,000 rollouts
$py -m g1_badminton.demonstrations --feeds 100 --budget 5 --seed 44 --output runs/phase4d/large
```

Use fresh directories. Append `--resume` to the original generation command
to validate and replay the journal and complete outstanding trials. The
generator checks configuration, controller and calibration identifiers,
per-record hashes and deterministic proposals. Each split exports separate
success and failure JSONL files. Keep `config.json`, `progress.jsonl`,
`checksums.json` and `summary.json` with them. Verification checks file
hashes, scenario assignments, launch states, action bounds, labels and
trial completeness.

Seed 43 smoke generation took 34.93 s for 30 rollouts. Adaptive search
produced 5/15 successes on three feeds, random 2/15 on one. All 30 recovered.
All three adaptive solves occurred on the planner's initial action. This
sample gives no evidence of additional feed coverage from local refinement.

## Phase 4E behaviour cloning

The benchmark verifies the Phase 4D dataset, checks dry calibration identity
and rejects shared launch states or IDs across splits. Only release time and
world shuttle position and velocity enter the policy. For each solved feed
it selects one successful recovered trial by minimum landing error, then
higher clearance, lower saturation and lower recovery excursion. Ties use
method and attempt. Unsolved feeds supply no regression target. All validation
feeds are eligible for physical evaluation, including unsolved feeds. The MLP
always proposes an action, even when the scored planner would withdraw.

The existing large dataset supplies 37 of 80 training feeds and 10 of 20
validation feeds with labels. Only the 37 selected training examples fit
feature means and scales and populate the Euclidean nearest-neighbour index.
The MLP uses two 32-unit ReLU layers and tanh outputs rescaled to Phase 4A
bounds. Adam minimizes full-batch MSE in [−1,1] action coordinates. Both
devices start from the same seeded CPU initialization. Validation checks
every five epochs or at the remaining budget select the lowest validation
MSE. Early stopping counts epochs since improvement. These validation
results include model selection and do not measure held-out performance.

### Run from the checkout

Use a fresh output directory. The full command trains both devices and
evaluates six methods on the same 20 validation feeds, plus eight duplicate
worker checks. No test partition is loaded.

```bash
py=.venv-twist/bin/python
$py -m g1_badminton.clone_benchmark --device both --epochs 40 --patience 15 --workers 4 --benchmark-workers --limit 4 --output runs/phase4e/smoke
$py -m g1_badminton.clone_benchmark --device both --epochs 300 --patience 40 --workers 4 --benchmark-workers --output runs/phase4e/full
$py -m pytest -q tests tests_controller
```

Append `--resume` to the unchanged command to resume each device's
`last.pt` including optimizer state. Evaluation runs again. Each `best.pt`
stores selected weights, scaling and settings. Device choices are `cpu`,
`cuda`, `auto` (CUDA when available) and `both`. MuJoCo stays on CPU and
each rollout gets fresh physics and tracker state. Frozen TWIST defaults
to CPU. Use `--twist-device cuda --workers 1` without `--benchmark-workers`
to avoid multiple CUDA contexts. GPU TWIST can change the robot's tracking
relative to the CPU dry calibration. The smoke benchmark used CPU TWIST.

### Smoke measurements

On four validation feeds every method made two contacts, two legal returns,
zero falls and four recoveries. Prediction error below is action RMSE in
normalized coordinates on the two labelled feeds. Decision time includes
action construction. The fixed baseline has no inference model.

| Method | Action RMSE | Mean decision ms |
|---|---:|---:|
| Fixed | .719 | .013 |
| Random | .965 | .303 |
| Nearest | .821 | .296 |
| Scored | .651 | 7.263 |
| CPU clone | .670 | .316 |
| CUDA clone | .670 | .888 |

Both clones completed 40 epochs with validation MSE 0.29455. Training and
validation took 0.080 s CPU and 0.524 s CUDA excluding initialization and
checkpoint writes. PyTorch peak CUDA allocation was 65.1 MiB, excluding
driver overhead. Warm median inference times in µs per item at batch sizes
1/32/128 were 33.47/1.22/0.34 CPU and 646.97/10.57/3.16 CUDA, including
normalization and host transfers. CPU was faster for this small model.

The same four episodes produced identical outcomes at concurrency caps
1/2/4 in a shared pool of four spawned CPU processes. Throughput was
0.41/0.90/1.86 episodes/s excluding process startup. This short sequential
benchmark can include first-use costs. See `summary.json`, `rollouts.jsonl`
and each device's `metrics.json` for measurements.

## Phase 4F development evaluation

Run the smoke comparison or the separate larger development sample in a
fresh directory. Append `--resume` to the same command after interruption.
The default is four spawned CPU workers with separate frozen TWIST instances.

```bash
py=.venv-twist/bin/python
$py -m g1_badminton.generalization --output runs/phase4f/smoke
$py -m g1_badminton.generalization --feeds 500 --seed 47 --output runs/phase4f/dev500
```

The runner verifies the full Phase 4E CPU checkpoint against the Phase 4D
dataset, normalization, feature order and action bounds. A dedicated RNG
stream draws independent uniform Phase 4B arrival states, rounds arrival to
1 ms and checks launch uniqueness against training and validation. No final
test feeds are loaded. Only release observations enter the decisions.

`trials.csv` includes the incoming and launch states, branch and action,
closest approach time and world face normal, outgoing world velocity, flight
and stability outcomes. Closest approach uses the incoming 1 kHz samples
and terminal interpolation, with zero distance at swept contact. Blank
actions indicate planner withdrawal. All physical outcomes count.
`summary.json` lists the exact set of methods solving each group of feeds,
exclusive solves, shared failures, contact conversion, 95% Wilson intervals
and paired legal-rate differences (first minus second) with two-sided exact
McNemar tests. Pairwise p-values are exploratory and unadjusted.
`position.png` and `arrival.png` show contact and legal counts per bin.

Difficulty is a geometric proxy fixed before evaluation. Take the norm of
the deviations in y, z and arrival time from (−0.774 m, 0.862 m, 2.60 s)
divided by (0.15 m, 0.135 m, 0.12 s). Central is below 0.8, middle below
1.1 and outer the remainder. Separately, flag a feed when its standardized
seven-input distance to the closest successful training feed exceeds the
90th percentile of leave-one-out nearest distances among those 37 training
feeds. This measures sparse demonstration coverage within the sampling box.

Seed 46 gave identical legal sets for the clone and planner (4/10 each,
95% interval 16.8–68.7%). Both solved 2/2 central, 2/4 middle and 0/4
outer feeds, including 1/4 beyond the training distance threshold. All
four contacts converted for each. Fixed converted 2/3, nearest 2/2 and
random 0/1. The two failed contacts hit the net. No exclusive solves
occurred and six feeds had no legal return by any method. The planner
abstained on those six. All 50 episodes recovered without falls. These
ten paired scenarios cannot establish superiority or physical limits.

## Phase 4G spatial corrections

**The original swing has little lateral variation at a common forward
position.** Phase 4A single-axis endpoint runs give the following changes
relative to nominal at x = −1.894 m. Each pair is low / high. The analysis
interpolates measured 50 Hz face states and also reports the fixed 2.60 s
sample in `sensitivity.csv`. Fixed-time differences include stroke timing.

| Action | Crossing Δt ms | Δy mm | Δz mm | Normal angle ° | Δspeed m/s |
|---|---:|---:|---:|---:|---:|
| Timing | −119.6 / 119.7 | −0.2 / −0.1 | −0.2 / −0.2 | 0.2 / 0.2 | 0.01 / −0.01 |
| Duration | 9.7 / −9.2 | 2.6 / −0.5 | −4.0 / 3.4 | 1.4 / 0.9 | 0.70 / −0.57 |
| Amplitude | −5.4 / 4.6 | 7.9 / −5.8 | −20.6 / 21.2 | 3.5 / 3.8 | −0.58 / 0.54 |
| Wrist roll | −19.6 / 16.6 | −1.1 / 7.7 | 41.0 / −51.7 | 9.3 / 9.0 | −0.28 / 0.19 |

Use `SpatialForehand(base, lateral_m, vertical_m)` from `g1_badminton.spatial`
inside the existing release-time `Motion`. Positive y and z follow court axes
at the standard heading. Targets obey `|y|/0.05 + |z|/0.06 ≤ 1` in metres.
The local Jacobian at the nominal reference crossing (2.577 s) maps joint
increments into face position and unit normal changes. Damped least squares
fits (0, y, z), weighting normal changes by 0.30 and joint increments by
0.05. Only right shoulder pitch/roll/yaw, elbow and waist roll change.
The correction ramps in over backswing, holds through the forward stroke
and fades during follow-through with quintic blends. Keyframe bounds plus
maximum correction are checked against the pinned model. The stationary
root, velocities and leg references stay unchanged. Zero offsets use the
original reference. The controller and 96° physical mount are unchanged.

**Dry ablation.** At the 2.40 s branch, requesting ±50 mm laterally moved
the actual crossing by −5.2/+6.4 mm with the arm alone and −20.4/+20.3 mm
with waist coordination. The latter also shifted height by −31/+22 mm.
Pure ±60 mm height targets yielded −62/+66 mm. At the later 2.52 s branch
only about 4 mm lateral or 6 mm vertical response remained. The original
simultaneous +50/+60 mm probe exceeded the 5 mm recovery excursion limit
at both branches (5.16 and 5.32 mm), motivating the combined budget.
The probe command includes those excluded corners for diagnosis.

**Paired smoke search.** Nine fresh Latin hypercube feeds (seed 48),
three attempts per feed per space. Both start nominal and share identical
four-dimensional Latin proposals. The expanded second attempt aims at the
incoming forecast at 2.60 s relative to the nominal center. Later attempts
sample offsets uniformly in the box before radial scaling to the budget.
Best-of-budget outcomes estimate search coverage, not online success.
Ranking prioritizes recovered two-foot support, then Phase 4B quality.
Support and slip use the 31 samples from 2.30 through 2.90 s.

| Measured result | Original | Expanded |
|---|---:|---:|
| Sampled y / z span at crossing (mm) | 18.7 / 84.1 | 35.4 / 168.9 |
| Contacts / legal returns in 27 trials | 8 / 5 | 8 / 5 |
| Distinct feeds returned | 4/9 | 4/9 |
| Mean stroke center RMSE (mm) | 95.4 | 95.6 |
| Maximum loaded foot slip speed (m/s) | 0.351 | 0.354 |
| Mean torque saturation | 3.068% | 3.074% |
| Falls / recovered / both feet supported | 0 / 27 / 27 | 0 / 27 / 27 |

Maximum paired y and z shifts were 17.3 and 64.2 mm. Both methods missed
all three feeds beyond ±100 mm of nominal y. Peak slip occurred on the
same late branch with −117 ms timing. Loaded support does not imply fixed
feet. The sample shows increased displacement without additional legal
returns. It cannot establish absolute reach or safety across all parameters.

```bash
py=.venv-twist/bin/python
$py -m g1_badminton.sensitivity --output runs/phase4g/sensitivity.csv
$py -m g1_badminton.spatial_probe --output runs/phase4g/probe
$py -m g1_badminton.spatial_search --output runs/phase4g/smoke
# Optional larger comparison, 5,000 episodes
$py -m g1_badminton.spatial_search --feeds 500 --budget 5 --seed 49 --workers 4 --output runs/phase4g/dev500
```

Use fresh outputs. Append `--resume` to the same search command to verify
the trial journal and finish remaining attempts. `coverage.png` shows actual
racket crossings. `position.png` and `arrival.png` show best supported and
recovered outcomes by incoming feed bin.
