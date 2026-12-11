from __future__ import annotations

import time
from dataclasses import dataclass
import numpy as np
from scipy.interpolate import CubicSpline

from tesseract_robotics.planning import (
    CartesianTarget,
    MotionProgram,
    Pose,
    Robot,
    StateTarget,
    TaskComposer,
    box,
    create_obstacle,
    create_trajopt_default_profiles,
    cylinder,
    sphere,
)
from tesseract_robotics.planning.profiles import (
    TRAJOPT_DEFAULT_NAMESPACE,
    ProfileDictionary,
    _create_trajopt_profiles,
)
from tesseract_robotics.tesseract_common import Isometry3d
from tesseract_robotics.tesseract_environment import ChangeJointOriginCommand
from tesseract_robotics.tesseract_motion_planners_trajopt import (
    ProfileDictionary_addTrajOptCompositeProfile,
    ProfileDictionary_addTrajOptPlanProfile,
)
from tesseract_robotics.tesseract_scene_graph import Joint, JointType

from src.config.robots import RobotConfig
from src.env.disturbances import ObstacleSpec


def _quat_wxyz_to_xyzw(q_wxyz: np.ndarray | tuple[float, ...]) -> list[float]:
    w, x, y, z = [float(v) for v in q_wxyz]
    return [x, y, z, w]


def add_obstacles_to_robot(robot: Robot, obstacles: list[ObstacleSpec], parent_link: str = "world") -> None:
    """Attach ObstacleSpec geometries to a Tesseract Robot."""
    for obs in obstacles:
        if obs.shape == "sphere":
            geom = sphere(float(obs.size[0]))
        elif obs.shape == "box":
            hx, hy, hz = [float(v) for v in obs.size[:3]]
            geom = box(2.0 * hx, 2.0 * hy, 2.0 * hz)
        elif obs.shape == "cylinder":
            r, half_len = float(obs.size[0]), float(obs.size[1])
            geom = cylinder(r, 2.0 * half_len)
        else:
            raise ValueError(f"Unsupported obstacle shape '{obs.shape}'")

        pose = Pose.from_xyz_quat(list(obs.pos), _quat_wxyz_to_xyzw(obs.quat))
        ok = create_obstacle(
            robot,
            name=obs.name,
            geometry=geom,
            transform=pose,
            parent_link=parent_link,
            color=obs.rgba,
        )
        if not ok:
            raise RuntimeError(f"Failed to add obstacle '{obs.name}' to Tesseract Robot")


def move_obstacles_in_robot(
    robot: Robot,
    obstacle_poses: dict[str, tuple[np.ndarray, np.ndarray]],
    parent_link: str = "world",
) -> None:
    """Update obstacle transforms in an existing Tesseract Robot."""
    _ = parent_link
    for name, (pos, quat_wxyz) in obstacle_poses.items():
        iso = Isometry3d(
            Pose.from_xyz_quat(
                [float(v) for v in pos],
                _quat_wxyz_to_xyzw(quat_wxyz),
            ).matrix
        )
        robot.env.applyCommand(ChangeJointOriginCommand(f"joint_{name}", iso))


@dataclass
class TrajOptPlan:
    """Discrete double-integrator-consistent nominal trajectory from TrajOpt."""

    qs: np.ndarray        # (T, n_dof)
    dqs: np.ndarray       # (T, n_dof)
    ddqs: np.ndarray      # (T - 1, n_dof)
    dt: float
    plan_time_s: float
    successful: bool
    message: str
    raw_waypoints: np.ndarray  # (W, n_dof)


class TrajOptPlanner:
    """Outer-loop TrajOpt planner and warm-start replanner built on Tesseract."""

    def __init__(
        self,
        robot_cfg: RobotConfig,
        obstacles: list[ObstacleSpec] | None = None,
        control_dt: float = 0.01,
        pipeline: str = "TrajOptPipeline",
        safety_margin: float = 0.03,
        speed_scale: float = 0.65,
    ) -> None:
        self.cfg = robot_cfg
        self.obstacles = list(obstacles or [])
        self.control_dt = float(control_dt)
        self.pipeline = pipeline
        self.safety_margin = float(safety_margin)
        self.speed_scale = float(speed_scale)

        self.robot = self.cfg.load_tesseract_robot()
        if self.obstacles:
            add_obstacles_to_robot(self.robot, self.obstacles, parent_link="world")

        self.joint_names = self.robot.get_joint_names(self.cfg.group_name)
        self.composer = TaskComposer.from_config()
        composite, plan_prof = _create_trajopt_profiles()
        composite.collision_constraint_config.contact_manager_config.default_margin = 0.002
        composite.collision_constraint_config.collision_margin_buffer = 0.01
        composite.collision_cost_config.contact_manager_config.default_margin = max(0.01, self.safety_margin)
        composite.collision_cost_config.collision_margin_buffer = max(0.02, self.safety_margin + 0.015)
        composite.collision_cost_config.collision_coeff_data.setDefaultCollisionCoeff(80.0)
        self.profiles = ProfileDictionary()
        for pname in ["DEFAULT", "FREESPACE", "CARTESIAN", "RASTER", "UPRIGHT"]:
            ProfileDictionary_addTrajOptCompositeProfile(
                self.profiles, TRAJOPT_DEFAULT_NAMESPACE, pname, composite
            )
            ProfileDictionary_addTrajOptPlanProfile(
                self.profiles, TRAJOPT_DEFAULT_NAMESPACE, pname, plan_prof
            )

    def update_obstacles(self, obstacle_poses: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
        if obstacle_poses:
            move_obstacles_in_robot(self.robot, obstacle_poses, parent_link="world")

    def plan_to_joint_goal(
        self,
        q_start: np.ndarray,
        q_goal: np.ndarray,
        dq_start: np.ndarray | None = None,
        seed_waypoints: np.ndarray | None = None,
        min_duration_s: float = 1.0,
    ) -> TrajOptPlan:
        """Plan collision-free trajectory from q_start to q_goal and time-parameterize."""
        q0 = np.asarray(q_start, dtype=float)
        qg = np.asarray(q_goal, dtype=float)
        self.robot.set_joints(q0, joint_names=self.joint_names)

        program = MotionProgram(self.cfg.group_name, tcp_frame=self.cfg.tcp_frame).set_joint_names(
            self.joint_names
        )
        program.move_to(StateTarget(q0, names=self.joint_names))
        if seed_waypoints is not None and len(seed_waypoints) > 2:
            # Guide TrajOpt with intermediate waypoints when warm-starting
            mid_idx = len(seed_waypoints) // 2
            program.move_to(StateTarget(np.asarray(seed_waypoints[mid_idx], dtype=float), names=self.joint_names))
        program.move_to(StateTarget(qg, names=self.joint_names))

        t0 = time.perf_counter()
        res = self.composer.plan(self.robot, program, pipeline=self.pipeline, profiles=self.profiles)
        plan_time_s = time.perf_counter() - t0

        if not res.successful or len(res.trajectory) < 2:
            return TrajOptPlan(
                qs=np.zeros((0, self.cfg.n_dof)),
                dqs=np.zeros((0, self.cfg.n_dof)),
                ddqs=np.zeros((0, self.cfg.n_dof)),
                dt=self.control_dt,
                plan_time_s=plan_time_s,
                successful=False,
                message=str(res.message),
                raw_waypoints=np.zeros((0, self.cfg.n_dof)),
            )

        raw_wpts = np.vstack([np.asarray(wp.positions, dtype=float) for wp in res.trajectory])
        # Unwrap continuous joints along waypoints for smooth spline interpolation
        for i in range(1, len(raw_wpts)):
            raw_wpts[i] = raw_wpts[i - 1] + self.cfg.wrap_joint_error(raw_wpts[i] - raw_wpts[i - 1])

        qs, dqs, ddqs = self._time_parameterize(
            raw_wpts, dq_start=dq_start, min_duration_s=min_duration_s
        )
        return TrajOptPlan(
            qs=qs,
            dqs=dqs,
            ddqs=ddqs,
            dt=self.control_dt,
            plan_time_s=plan_time_s,
            successful=True,
            message=str(res.message),
            raw_waypoints=raw_wpts,
        )

    def plan_to_cartesian_goal(
        self,
        q_start: np.ndarray,
        ee_pos: np.ndarray,
        ee_quat_xyzw: np.ndarray,
        dq_start: np.ndarray | None = None,
        min_duration_s: float = 1.0,
    ) -> TrajOptPlan:
        """Plan collision-free trajectory from q_start to a 6D end-effector pose."""
        q0 = np.asarray(q_start, dtype=float)
        self.robot.set_joints(q0, joint_names=self.joint_names)
        target_pose = Pose.from_xyz_quat(list(ee_pos), list(ee_quat_xyzw))

        program = (
            MotionProgram(self.cfg.group_name, tcp_frame=self.cfg.tcp_frame)
            .set_joint_names(self.joint_names)
            .move_to(StateTarget(q0, names=self.joint_names))
            .move_to(CartesianTarget(target_pose))
        )

        t0 = time.perf_counter()
        res = self.composer.plan(self.robot, program, pipeline=self.pipeline, profiles=self.profiles)
        plan_time_s = time.perf_counter() - t0

        if not res.successful or len(res.trajectory) < 2:
            return TrajOptPlan(
                qs=np.zeros((0, self.cfg.n_dof)),
                dqs=np.zeros((0, self.cfg.n_dof)),
                ddqs=np.zeros((0, self.cfg.n_dof)),
                dt=self.control_dt,
                plan_time_s=plan_time_s,
                successful=False,
                message=str(res.message),
                raw_waypoints=np.zeros((0, self.cfg.n_dof)),
            )

        raw_wpts = np.vstack([np.asarray(wp.positions, dtype=float) for wp in res.trajectory])
        for i in range(1, len(raw_wpts)):
            raw_wpts[i] = raw_wpts[i - 1] + self.cfg.wrap_joint_error(raw_wpts[i] - raw_wpts[i - 1])

        qs, dqs, ddqs = self._time_parameterize(
            raw_wpts, dq_start=dq_start, min_duration_s=min_duration_s
        )
        return TrajOptPlan(
            qs=qs,
            dqs=dqs,
            ddqs=ddqs,
            dt=self.control_dt,
            plan_time_s=plan_time_s,
            successful=True,
            message=str(res.message),
            raw_waypoints=raw_wpts,
        )

    def _time_parameterize(
        self,
        waypoints: np.ndarray,
        dq_start: np.ndarray | None = None,
        min_duration_s: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Fit a smooth C2 spline and resample as an exact discrete double-integrator trajectory."""
        n = self.cfg.n_dof
        diffs = np.abs(np.diff(waypoints, axis=0))
        v_lim = self.cfg.vel_limits * self.speed_scale
        a_lim = self.cfg.acc_limits * self.speed_scale

        # Minimum segment duration from joint velocity limits + arc-length pacing
        seg_times = np.maximum(np.max(diffs / v_lim[None, :], axis=1) * 1.4, 0.05)
        total_t = max(float(np.sum(seg_times)), float(min_duration_s))
        seg_times = seg_times * (total_t / float(np.sum(seg_times)))
        knot_t = np.concatenate([[0.0], np.cumsum(seg_times)])

        dq0 = np.zeros(n) if dq_start is None else np.asarray(dq_start, dtype=float)
        cs = CubicSpline(knot_t, waypoints, bc_type=((1, dq0), (1, np.zeros(n))))

        # Iterative time-dilation if spline velocity or acceleration exceeds limits
        for _ in range(5):
            t_dense = np.linspace(0.0, knot_t[-1], max(100, int(knot_t[-1] / self.control_dt)))
            v_peak = np.max(np.abs(cs(t_dense, 1)) / v_lim[None, :])
            a_peak = np.max(np.abs(cs(t_dense, 2)) / a_lim[None, :])
            scale = max(float(v_peak), float(np.sqrt(max(a_peak, 1e-9))), 1.0)
            if scale <= 1.02:
                break
            knot_t = knot_t * scale
            cs = CubicSpline(knot_t, waypoints, bc_type=((1, dq0), (1, np.zeros(n))))

        n_steps = max(2, int(np.ceil(knot_t[-1] / self.control_dt)))
        t_grid = np.linspace(0.0, knot_t[-1], n_steps + 1)
        dt_eff = float(t_grid[1] - t_grid[0])

        # Exact ZOH double-integrator reference from spline velocities/positions
        q_samp = cs(t_grid)
        # Recompute discrete ddqs so q_{k+1} = q_k + dt*dq_k + 0.5*dt^2*ddq_k holds identically
        dqs = cs(t_grid, 1)
        dqs[-1] = 0.0
        ddqs = np.diff(dqs, axis=0) / self.control_dt
        qs = np.zeros((n_steps + 1, n), dtype=float)
        qs[0] = q_samp[0]
        dqs_int = np.zeros((n_steps + 1, n), dtype=float)
        dqs_int[0] = dqs[0]
        for k in range(n_steps):
            # Blend slight position error correction into ddqs[k] to match spline endpoint
            pos_corr = 2.0 * (q_samp[k + 1] - (qs[k] + self.control_dt * dqs_int[k])) / (self.control_dt**2)
            # Keep ddq smooth by tracking velocity slope + small position closure
            ddqs[k] = 0.7 * ddqs[k] + 0.3 * pos_corr
            qs[k + 1] = qs[k] + self.control_dt * dqs_int[k] + 0.5 * (self.control_dt**2) * ddqs[k]
            dqs_int[k + 1] = dqs_int[k] + self.control_dt * ddqs[k]

        _ = dt_eff
        return qs, dqs_int, ddqs
