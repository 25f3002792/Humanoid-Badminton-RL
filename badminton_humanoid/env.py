"""Full-body, single-shuttle Gymnasium environment. This is a research prototype."""
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco

from .model import make_model_xml
from .physics import (flight_step, swept_disk_contact, impact_velocity,
                      plane_crossing, inside_opponent_court, NET_HEIGHT)


class BadmintonHumanoidEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}
    TASKS = ("balance", "intercept", "return")

    def __init__(self, task="balance", render_mode=None, randomize=False,
                 max_seconds=6.0, feed_spread=0.03):
        super().__init__()
        if task not in self.TASKS:
            raise ValueError(f"task must be one of {self.TASKS}")
        if render_mode not in (None, *self.metadata["render_modes"]):
            raise ValueError("Unsupported render mode")
        if max_seconds <= 0 or not 0 <= feed_spread <= .25:
            raise ValueError("max_seconds must be positive; local feed_spread must be in [0, 0.25] metres")
        self.task, self.render_mode = task, render_mode
        self.randomize, self.max_seconds, self.feed_spread = randomize, max_seconds, feed_spread
        self.model = mujoco.MjModel.from_xml_string(make_model_xml())
        self.data = mujoco.MjData(self.model)
        self.frame_skip = 10
        self.dt = self.model.opt.timestep * self.frame_skip
        self.max_steps = int(np.ceil(max_seconds/self.dt))
        self.joints = self.model.actuator_trnid[:, 0]
        self.qadr = self.model.jnt_qposadr[self.joints]
        self.vadr = self.model.jnt_dofadr[self.joints]
        self.limits = self.model.jnt_range[self.joints]
        self.gears = self.model.actuator_gear[:, 0]
        self.neutral = np.clip(np.zeros(self.model.nu), self.limits[:, 0]+0.01, self.limits[:, 1]-0.01)
        self.kp, self.kd = np.full(self.model.nu, 80.0), np.full(self.model.nu, 6.0)
        self.action_scale = np.full(self.model.nu, 0.6)
        for i, joint in enumerate(self.joints):
            name = self.model.joint(joint).name
            if "shoulder" in name or "elbow" in name:
                self.kp[i], self.kd[i], self.action_scale[i] = 30, 2, 1.1
            if "wrist" in name:
                self.kp[i], self.kd[i], self.action_scale[i] = 8, .4, 1.2
            if "ankle" in name:
                self.kp[i], self.kd[i], self.action_scale[i] = 100, 8, .45
        self.racket_id = self.model.site("racket_center").id
        self.torso_id = self.model.body("torso").id
        self.shuttle_mocap = self.model.body("shuttle").mocapid[0]
        self.target_mocap = self.model.body("target").mocapid[0]
        self.action_space = spaces.Box(-1, 1, (self.model.nu,), dtype=np.float32)
        # qpos, qvel, racket center+normal+linear/angular velocity, shuttle p/v,
        # target, previous action, hit/cleared/time, task one-hot, drag/restitution,
        # best distance and remaining contact debounce (reward/transition state).
        nobs = self.model.nq+self.model.nv+12+6+3+self.model.nu+3+3+2+2
        self.observation_space = spaces.Box(-np.inf, np.inf, (nobs,), dtype=np.float32)
        self._viewer = self._renderer = None
        self._done = True

    def racket_state(self):
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_SITE,
                                self.racket_id, velocity, 0)
        return (self.data.site_xpos[self.racket_id].copy(),
                self.data.site_xmat[self.racket_id].reshape(3, 3)[:, 2].copy(),
                velocity[3:].copy(), velocity[:3].copy())

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.qadr] = self.neutral
        if self.randomize:
            self.data.qpos[self.qadr] = np.clip(self.neutral+self.np_random.normal(0, .005, self.model.nu),
                                              self.limits[:, 0]+.001, self.limits[:, 1]-.001)
        mujoco.mj_forward(self.model, self.data)
        # Place the lowest foot just above the floor, respecting its orientation.
        bottoms = []
        for name in ("left_foot", "right_foot"):
            gid = self.model.geom(name).id
            rot = self.data.geom_xmat[gid].reshape(3, 3)
            bottoms.append(self.data.geom_xpos[gid, 2]-np.dot(np.abs(rot[2]), self.model.geom_size[gid]))
        self.data.qpos[2] += .003-min(bottoms)
        mujoco.mj_forward(self.model, self.data)
        self.drag = float(self.np_random.uniform(.18, .26)) if self.randomize else .22
        self.restitution = float(self.np_random.uniform(.65, .9)) if self.randomize else .8
        self.target = np.array([3.0, float(self.np_random.uniform(-1, 1)), .025])
        center, _, _, _ = self.racket_state()
        # Local feeder curriculum: starts on OUR side, not an opponent serve.
        # Construct a short trajectory that reaches near the initial racket.
        self.feed_goal = center+self.np_random.uniform(-self.feed_spread, self.feed_spread, 3)
        self.shuttle_pos = self.feed_goal.copy()
        self.shuttle_vel = np.array([-4.0, 0.0, -1.0])
        self.feed_seconds = .32
        for _ in range(round(self.feed_seconds/self.model.opt.timestep)):
            self.shuttle_pos, self.shuttle_vel = flight_step(
                self.shuttle_pos, self.shuttle_vel, -self.model.opt.timestep, self.drag)
        self.hit = self.cleared = self.success = False
        self.outcome, self.steps, self.last_contact_time = "running", 0, -np.inf
        self.prev_action = np.zeros(self.model.nu)
        self.best_distance = float(np.linalg.norm(self.shuttle_pos-center))
        self.landing = None
        self._done = False
        self._sync_markers()
        return self._obs(), self._info()

    def _sync_markers(self):
        self.data.mocap_pos[self.shuttle_mocap] = self.shuttle_pos
        self.data.mocap_pos[self.target_mocap] = self.target
        mujoco.mj_forward(self.model, self.data)

    def _obs(self):
        center, normal, linear, angular = self.racket_state()
        task = np.eye(3)[self.TASKS.index(self.task)]
        return np.concatenate([self.data.qpos, self.data.qvel, center, normal, linear, angular,
                               self.shuttle_pos, self.shuttle_vel, self.target, self.prev_action,
                               [self.hit, self.cleared, self.steps/self.max_steps], task,
                               [self.drag, self.restitution, self.best_distance,
                                max(0., .025-(self.data.time-self.last_contact_time))]]).astype(np.float32)

    def _info(self):
        return {"task": self.task, "outcome": self.outcome, "is_success": bool(self.success),
                "hit": bool(self.hit), "net_cleared": bool(self.cleared),
                "landing_error": float(np.linalg.norm(self.landing[:2]-self.target[:2])) if self.landing is not None else -1.0,
                "torso_height": float(self.data.xpos[self.torso_id, 2]),
                "sim_seconds": float(self.data.time)}

    def _healthy(self):
        upright = self.data.xmat[self.torso_id].reshape(3, 3)[2, 2]
        return (np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all()
                and .85 < self.data.xpos[self.torso_id, 2] < 2.2 and upright > .45)

    def _flight_events(self, old, new):
        """Process net/ground events in chronological order within a segment."""
        events = []
        for label, crossing in (("net", plane_crossing(old, new, 0)),
                                ("ground", plane_crossing(old, new, 2))):
            if crossing is not None:
                events.append((crossing[0], label, crossing[1]))
        bonus = 0.0
        for _, kind, point in sorted(events, key=lambda event: event[0]):
            if kind == "net":
                if point[2] <= NET_HEIGHT or abs(point[1]) > 2.59:
                    self.outcome = "net_or_side_fault"
                    return bonus-2.0
                if self.hit and old[0] < 0 <= new[0] and not self.cleared:
                    self.cleared = True
                    bonus += 2.0
                elif self.hit and old[0] > 0 >= new[0]:
                    self.outcome = "returned_to_own_side"
                    return bonus-2.0
            elif kind == "ground":
                self.landing = point.copy()
                self.success = bool(self.hit and self.cleared and inside_opponent_court(point))
                self.outcome = "legal_return" if self.success else "miss_or_out"
                error = np.linalg.norm(point[:2]-self.target[:2])
                return bonus+(10+5*np.exp(-error**2/2) if self.success else -2)
        return bonus

    def step(self, action):
        if self._done:
            raise RuntimeError("Call reset() before stepping a completed episode")
        action = np.asarray(action, dtype=float)
        if action.shape != self.action_space.shape or not np.isfinite(action).all():
            raise ValueError(f"Expected finite action with shape {self.action_space.shape}")
        action = np.clip(action, -1, 1)
        target = np.clip(self.neutral+self.action_scale*action, self.limits[:, 0]+.001, self.limits[:, 1]-.001)
        reward = -.002*float(np.mean(action**2))-.002*float(np.mean((action-self.prev_action)**2))
        self.prev_action = action.copy()
        for _ in range(self.frame_skip):
            c0, n0, _, _ = self.racket_state()
            torque = self.kp*(target-self.data.qpos[self.qadr])-self.kd*self.data.qvel[self.vadr]
            self.data.ctrl[:] = np.clip(torque/self.gears, self.model.actuator_ctrlrange[:, 0], self.model.actuator_ctrlrange[:, 1])
            mujoco.mj_step(self.model, self.data)
            mujoco.mj_forward(self.model, self.data)
            if not self._healthy():
                self.outcome = "fall"
                reward -= 5
                break
            if self.data.xpos[self.torso_id, 0] >= -.25:
                self.outcome = "crossed_net"
                reward -= 5
                break
            if self.task == "balance":
                continue
            c1, n1, linear, angular = self.racket_state()
            old = self.shuttle_pos.copy()
            end, velocity = flight_step(old, self.shuttle_vel, self.model.opt.timestep, self.drag)
            contact = swept_disk_contact(old, end, c0, c1, n0, n1, .13)
            if contact is not None and self.data.time-self.last_contact_time > .025:
                fraction, point, normal = contact
                reward += self._flight_events(old, point)
                if self.outcome != "running":
                    break
                if self.hit:
                    self.outcome = "double_hit"
                    reward -= 2
                    break
                self.hit = True
                self.last_contact_time = self.data.time
                _, impact_v = flight_step(old, self.shuttle_vel, fraction*self.model.opt.timestep, self.drag)
                center = (1-fraction)*c0+fraction*c1
                surface_v = linear + np.cross(angular, point-center)
                impact_v = impact_velocity(impact_v, surface_v, normal, self.restitution)
                end, velocity = flight_step(point, impact_v, (1-fraction)*self.model.opt.timestep, self.drag)
                old = point
                reward += 5 if self.task == "intercept" else 1
                if self.task == "intercept":
                    self.success, self.outcome = True, "contact"
            self.shuttle_pos, self.shuttle_vel = end, velocity
            if self.outcome == "running":
                reward += self._flight_events(old, end)
            if self.outcome != "running":
                break
            if np.max(np.abs(self.shuttle_pos)) > 30:
                self.outcome = "escaped_scene"
                reward -= 2
                break
        self.steps += 1
        if self.task == "balance" and self.outcome == "running":
            upright = self.data.xmat[self.torso_id].reshape(3, 3)[2, 2]
            drift = np.linalg.norm(self.data.qpos[:2]-np.array([-2.4, 0]))
            reward += .02*float(upright)-.01*min(drift, 2)
        elif not self.hit and self.outcome == "running":
            distance = float(np.linalg.norm(self.shuttle_pos-self.racket_state()[0]))
            # Monotonic best-distance reward: cannot farm oscillations, <= initial distance*.2.
            reward += .2*max(0, self.best_distance-distance)
            self.best_distance = min(self.best_distance, distance)
        terminated = self.outcome != "running"
        truncated = self.steps >= self.max_steps and not terminated
        if truncated:
            self.outcome = "time_limit"
            self.success = self.task == "balance"
        self._done = terminated or truncated
        self._sync_markers()
        if self.render_mode == "human":
            self.render()
        return self._obs(), float(reward), terminated, truncated, self._info()

    def render(self):
        if self.render_mode == "rgb_array":
            if self._renderer is None:
                self._renderer = mujoco.Renderer(self.model, height=480, width=640)
            camera = mujoco.MjvCamera()
            camera.lookat[:] = [-.5, 0, 1]
            camera.distance, camera.azimuth, camera.elevation = 11, 135, -20
            self._renderer.update_scene(self.data, camera=camera)
            return self._renderer.render()
        if self.render_mode == "human":
            from mujoco import viewer
            if self._viewer is None:
                self._viewer = viewer.launch_passive(self.model, self.data)
                self._viewer.cam.lookat[:] = [-.5, 0, 1]
                self._viewer.cam.distance = 11
            self._viewer.sync()
        return None

    def close(self):
        for obj in (self._renderer, self._viewer):
            if obj is not None:
                obj.close()
        self._renderer = self._viewer = None
