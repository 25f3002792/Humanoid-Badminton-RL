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

## Reproduce on the WSL laptop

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
