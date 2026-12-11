from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import numpy as np
import mujoco

from src.config.robots import RobotConfig
from src.env.disturbances import DisturbanceConfig, ObstacleSpec


@dataclass
class EnvState:
    """Observation and ground-truth state returned by MujocoArmEnv."""

    sim_time: float
    q: np.ndarray  # Observed joint positions (may be delayed)
    dq: np.ndarray  # Observed joint velocities (may be delayed)
    q_true: np.ndarray
    dq_true: np.ndarray
    ee_pos: np.ndarray
    ee_rot: np.ndarray
    obstacle_poses: dict[str, tuple[np.ndarray, np.ndarray]]
    in_collision: bool
    n_contacts: int
    min_obstacle_dist: float


_GEOM_TYPE_MAP = {
    "sphere": mujoco.mjtGeom.mjGEOM_SPHERE,
    "box": mujoco.mjtGeom.mjGEOM_BOX,
    "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
}


class MujocoArmEnv:
    """Arm-agnostic MuJoCo simulation environment with disturbance injection."""

    def __init__(
        self,
        robot_cfg: RobotConfig,
        obstacles: list[ObstacleSpec] | None = None,
        control_dt: float = 0.01,
        disturbance_cfg: DisturbanceConfig | None = None,
    ) -> None:
        self.cfg = robot_cfg
        self.obstacles = list(obstacles or [])
        self.control_dt = float(control_dt)
        self.disturbance = disturbance_cfg or DisturbanceConfig()

        # Nominal model (no payload, no obstacles) for inverse-dynamics linearization
        self.nominal_model = mujoco.MjModel.from_xml_path(str(self.cfg.mjcf_path))
        self.nominal_data = mujoco.MjData(self.nominal_model)

        self.physics_dt = float(self.nominal_model.opt.timestep)
        self.n_substeps = max(1, int(round(self.control_dt / self.physics_dt)))

        self._build_plant_model()
        self._rng = self.disturbance.external_force.create_generator()
        self._obs_queue: deque[tuple[np.ndarray, np.ndarray]] = deque()
        self._act_queue: deque[np.ndarray] = deque()

    def _build_plant_model(self) -> None:
        spec = mujoco.MjSpec.from_file(str(self.cfg.mjcf_path))

        # Apply unmodeled payload mass & approximate spherical inertia on payload body
        if self.disturbance.payload_mass > 0.0:
            payload_body = spec.body(self.cfg.payload_body_name)
            m_pay = float(self.disturbance.payload_mass)
            payload_body.mass = m_pay
            payload_body.pos = list(self.disturbance.payload_com_offset)
            # Solid sphere approx r=0.05 m -> I = 2/5 m r^2
            inertia_val = 0.4 * m_pay * (0.05**2)
            payload_body.inertia = [inertia_val, inertia_val, inertia_val]

        # Add mocap obstacle bodies
        for obs in self.obstacles:
            if obs.shape not in _GEOM_TYPE_MAP:
                raise ValueError(f"Unsupported obstacle shape '{obs.shape}'")
            body = spec.worldbody.add_body(
                name=f"obs_{obs.name}",
                pos=list(obs.pos),
                quat=list(obs.quat),
                mocap=True,
            )
            size_arr = list(obs.size) + [0.0] * (3 - len(obs.size))
            body.add_geom(
                name=f"obs_geom_{obs.name}",
                type=_GEOM_TYPE_MAP[obs.shape],
                size=size_arr[:3],
                rgba=list(obs.rgba),
                contype=1,
                conaffinity=1,
            )

        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)

        self._site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, self.cfg.mjcf_site
        )
        force_body_name = (
            self.disturbance.external_force.target_body or self.cfg.default_force_body
        )
        self._force_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, force_body_name
        )

        # Map obstacle names -> mocap indices and geom IDs
        self._obs_mocap_ids: dict[str, int] = {}
        self._obs_geom_ids: set[int] = set()
        for obs in self.obstacles:
            bid = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_BODY, f"obs_{obs.name}"
            )
            self._obs_mocap_ids[obs.name] = int(self.model.body_mocapid[bid])
            gid = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_GEOM, f"obs_geom_{obs.name}"
            )
            self._obs_geom_ids.add(int(gid))

        # Robot collision geoms (group 3 or contype > 0 excluding obstacles)
        self._robot_geom_ids: set[int] = set()
        for gid in range(self.model.ngeom):
            if gid not in self._obs_geom_ids and self.model.geom_contype[gid] > 0:
                self._robot_geom_ids.add(gid)

    def reset(
        self,
        q0: np.ndarray | None = None,
        dq0: np.ndarray | None = None,
    ) -> EnvState:
        mujoco.mj_resetData(self.model, self.data)
        q_init = self.cfg.default_home if q0 is None else np.asarray(q0, dtype=float)
        dq_init = np.zeros(self.cfg.n_dof, dtype=float) if dq0 is None else np.asarray(dq0, dtype=float)

        self.data.qpos[: self.cfg.n_dof] = q_init
        self.data.qvel[: self.cfg.n_dof] = dq_init
        self._update_obstacles(0.0)
        mujoco.mj_forward(self.model, self.data)

        self._rng = self.disturbance.external_force.create_generator()
        self._obs_queue.clear()
        self._act_queue.clear()
        for _ in range(self.disturbance.obs_delay_steps):
            self._obs_queue.append((q_init.copy(), dq_init.copy()))
        for _ in range(self.disturbance.act_delay_steps):
            self._act_queue.append(np.zeros(self.cfg.n_dof, dtype=float))

        return self._make_state(in_collision=self._has_collision(), n_contacts=self._count_contacts())

    def nominal_inverse_dynamics(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        ddq_des: np.ndarray,
    ) -> np.ndarray:
        """Compute nominal joint torques tau = M(q)*ddq_des + C(q,dq)*dq + g(q) - tau_passive."""
        n = self.cfg.n_dof
        self.nominal_data.qpos[:n] = q
        self.nominal_data.qvel[:n] = dq
        mujoco.mj_forward(self.nominal_model, self.nominal_data)
        M = np.zeros((n, n), dtype=float)
        mujoco.mj_fullM(self.nominal_model, self.nominal_data, M)
        tau = M @ ddq_des + self.nominal_data.qfrc_bias[:n] - self.nominal_data.qfrc_passive[:n]
        return np.clip(tau, -self.cfg.torque_limits, self.cfg.torque_limits)

    def joint_accel_scale(self) -> np.ndarray:
        """Compute inertia-balanced per-joint acceleration scale from nominal M(q_home)."""
        n = self.cfg.n_dof
        self.nominal_data.qpos[:n] = self.cfg.default_home
        self.nominal_data.qvel[:n] = 0.0
        mujoco.mj_forward(self.nominal_model, self.nominal_data)
        M = np.zeros((n, n), dtype=float)
        mujoco.mj_fullM(self.nominal_model, self.nominal_data, M)
        md = np.diag(M)
        return np.clip(np.sqrt(np.max(md) / np.maximum(md, 1e-4)), 1.0, 12.0)

    def _update_obstacles(self, t: float) -> None:
        for obs in self.obstacles:
            pos, quat = obs.pose_at(t)
            mid = self._obs_mocap_ids[obs.name]
            self.data.mocap_pos[mid] = pos
            self.data.mocap_quat[mid] = quat

    def _count_contacts(self) -> int:
        cnt = 0
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            is_robot_1 = g1 in self._robot_geom_ids
            is_robot_2 = g2 in self._robot_geom_ids
            if (is_robot_1 or is_robot_2) and c.dist <= 1e-4:
                cnt += 1
        return cnt

    def _has_collision(self) -> bool:
        return self._count_contacts() > 0

    def _min_mujoco_obstacle_dist(self) -> float:
        if not self._obs_geom_ids or not self._robot_geom_ids:
            return float("inf")
        min_d = float("inf")
        fromto = np.zeros(6, dtype=float)
        for rgid in self._robot_geom_ids:
            for ogid in self._obs_geom_ids:
                d = mujoco.mj_geomDistance(
                    self.model, self.data, rgid, ogid, 2.0, fromto
                )
                if d < min_d:
                    min_d = float(d)
        return min_d

    def step(self, tau_cmd: np.ndarray) -> EnvState:
        """Advance simulation by one control_dt, returning delayed/true state & contact stats."""
        n = self.cfg.n_dof
        tau_clipped = np.clip(np.asarray(tau_cmd, dtype=float), -self.cfg.torque_limits, self.cfg.torque_limits)

        # Apply action delay if configured
        if self.disturbance.act_delay_steps > 0:
            self._act_queue.append(tau_clipped)
            tau_applied = self._act_queue.popleft()
        else:
            tau_applied = tau_clipped

        any_collision = False
        max_contacts = 0

        # Sample external wrench once per control step (held over substeps)
        ee_vel = self.data.cvel[self._force_body_id, 3:6].copy()
        wrench = self.disturbance.external_force.sample_wrench(
            float(self.data.time), self._rng, vel_dir=None if np.linalg.norm(ee_vel) < 1e-6 else -ee_vel
        )

        for _ in range(self.n_substeps):
            self._update_obstacles(float(self.data.time))
            self.data.ctrl[:n] = tau_applied
            self.data.xfrc_applied[self._force_body_id, :] = wrench
            mujoco.mj_step(self.model, self.data)
            nc = self._count_contacts()
            if nc > 0:
                any_collision = True
                max_contacts = max(max_contacts, nc)

        mujoco.mj_forward(self.model, self.data)
        return self._make_state(in_collision=any_collision, n_contacts=max_contacts)

    def step_accel(self, ddq_cmd: np.ndarray) -> EnvState:
        """Advance simulation by one control_dt using a 1 kHz nominal computed-torque inner servo."""
        n = self.cfg.n_dof
        ddq_arr = np.asarray(ddq_cmd, dtype=float)
        if self.disturbance.act_delay_steps > 0:
            self._act_queue.append(ddq_arr)
            ddq_applied = self._act_queue.popleft()
        else:
            ddq_applied = ddq_arr

        any_collision = False
        max_contacts = 0
        ee_vel = self.data.cvel[self._force_body_id, 3:6].copy()
        wrench = self.disturbance.external_force.sample_wrench(
            float(self.data.time), self._rng, vel_dir=None if np.linalg.norm(ee_vel) < 1e-6 else -ee_vel
        )

        for _ in range(self.n_substeps):
            self._update_obstacles(float(self.data.time))
            tau = self.nominal_inverse_dynamics(
                self.data.qpos[:n], self.data.qvel[:n], ddq_applied
            )
            self.data.ctrl[:n] = tau
            self.data.xfrc_applied[self._force_body_id, :] = wrench
            mujoco.mj_step(self.model, self.data)
            nc = self._count_contacts()
            if nc > 0:
                any_collision = True
                max_contacts = max(max_contacts, nc)

        mujoco.mj_forward(self.model, self.data)
        return self._make_state(in_collision=any_collision, n_contacts=max_contacts)

    def _make_state(self, in_collision: bool, n_contacts: int) -> EnvState:
        n = self.cfg.n_dof
        q_true = self.data.qpos[:n].copy()
        dq_true = self.data.qvel[:n].copy()

        if self.disturbance.obs_delay_steps > 0:
            self._obs_queue.append((q_true.copy(), dq_true.copy()))
            q_obs, dq_obs = self._obs_queue.popleft()
        else:
            q_obs, dq_obs = q_true, dq_true

        obs_poses: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for obs in self.obstacles:
            mid = self._obs_mocap_ids[obs.name]
            obs_poses[obs.name] = (
                self.data.mocap_pos[mid].copy(),
                self.data.mocap_quat[mid].copy(),
            )

        return EnvState(
            sim_time=float(self.data.time),
            q=q_obs,
            dq=dq_obs,
            q_true=q_true,
            dq_true=dq_true,
            ee_pos=self.data.site_xpos[self._site_id].copy(),
            ee_rot=self.data.site_xmat[self._site_id].reshape(3, 3).copy(),
            obstacle_poses=obs_poses,
            in_collision=in_collision,
            n_contacts=n_contacts,
            min_obstacle_dist=self._min_mujoco_obstacle_dist(),
        )
