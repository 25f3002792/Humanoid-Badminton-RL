# G1 control architecture

The TWIST path is independent of the generic Gymnasium humanoid in
`badminton_humanoid/`. Future badminton planning supplies an interception goal
to a whole-body reference generator. The recorded clip, static standing pose and procedural forehand supply
three coherent reference sources.

At 50 Hz, one `Tracker` per robot reads the reference and current simulated
state. Trackers can share a `FrozenPolicy` in one process. The physics owner
holds the returned joint targets for 20 ticks, reevaluating PD from current
state on each tick. The demo owns timing, rendering, fall detection and logging.
A future Gymnasium environment can own the same loop and decide when to reset.
Each environment needs independent MuJoCo data, controller history and reference
time. The demo facade also allocates an independent MuJoCo model per instance.

See the [controller contract](docs/controller_contract.md) for units and API,
and the [device comparison](docs/controller_benchmark.md) for throughput.

## G1 badminton experiment

`g1_badminton.scene` derives a model in memory and passes it through the
existing Controller layout checks. The ground remains the original collision
plane. The optional rigid payload changes robot mass and inertia. Its face
site supplies a world-space rotation, center and spatial velocity.

`reference` samples a complete reference pose before applying a common planar
world transform. `experiment` owns one simulator and tracker. It sends a
reference every 20 ms and applies the existing PD calculation every 1 ms.
Independent kinematic data provide desired-face FK and synchronized post-step
actual-face endpoints without advancing the robot or changing policy sensors.

`shuttle` integrates one scheduled launch, orders crossing events within each
tick, applies the moving-face impact and integrates the residual time. Only
the optional visual marker receives shuttle positions. The viewer and video
renderer receive a separate model and a forwarded copy of the robot state. `demo` owns rendering,
pacing and the CLI. The generic Gymnasium controller has its own robot and tasks.
