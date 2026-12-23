# G1 control architecture

The TWIST path is independent of the generic Gymnasium humanoid in
`badminton_humanoid/`. Future badminton planning supplies an interception goal
to a whole-body reference generator. Today `Motion.frame` supplies that
generator's output from a recorded clip, and `STAND` supplies the static case.

At 50 Hz, one `Tracker` per robot reads the reference and current simulated
state. Trackers can share a `FrozenPolicy` in one process. The physics owner
holds the returned joint targets for 20 ticks, reevaluating PD from current
state on each tick. The demo owns timing, rendering, fall detection and logging.
A future Gymnasium environment can own the same loop and decide when to reset.
Each environment needs independent MuJoCo data, controller history and reference
time. The demo facade also allocates an independent MuJoCo model per instance.

See the [controller contract](docs/controller_contract.md) for units and API,
and the [device comparison](docs/controller_benchmark.md) for throughput.
