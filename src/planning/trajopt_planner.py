"""Outer-loop TrajOpt planner built on Tesseract.

Supports:
  - Hard safety margins, zero-margin escape retries, and OMPL FreespacePipeline fallback
  - C2 cubic-spline time-parameterization respecting joint velocity and acceleration limits,
    producing exact ZOH double-integrator (qs, dqs, ddqs) references
  - Multi-robot configurations (Franka Panda and Kinova Gen3)
"""
from __future__ import annotations

import time
from dataclasses import dataclass
import numpy as np
from scipy.interpolate import CubicSpline

from tesseract_robotics.planning import (
    CartesianTarget,
    MotionProgram,
    Pose,
    Robot as TessRobot,
    StateTarget,
    TaskComposer,
    box,
    create_obstacle,
    cylinder,
    sphere,
)
from tesseract_robotics.planning.profiles import (
    TRAJOPT_DEFAULT_NAMESPACE,
    TRAJOPT_PROFILE_NAMES,
    ProfileDictionary,
    _create_trajopt_profiles,
    create_freespace_pipeline_profiles,
)
from tesseract_robotics.tesseract_common import Isometry3d
from tesseract_robotics.tesseract_environment import ChangeJointOriginCommand
from tesseract_robotics.tesseract_motion_planners_trajopt import (
    ProfileDictionary_addTrajOptCompositeProfile,
    ProfileDictionary_addTrajOptPlanProfile,
)

from src.disturbances import ObstacleSpec
from src.robots import Robot


def _quat_wxyz_to_xyzw(q_wxyz: np.ndarray | tuple[float, ...]) -> list[float]:
    w, x, y, z = [float(v) for v in q_wxyz]
    return [x, y, z, w]


def add_obstacles_to_robot(
    robot: TessRobot,
    obstacles: list[ObstacleSpec],
    parent_link: str,
) -> None:
    """Attach ObstacleSpec geometries to a Tesseract Robot on `parent_link`."""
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
    robot: TessRobot,
    obstacle_poses: dict[str, tuple[np.ndarray, np.ndarray]],
) -> None:
    """Update obstacle transforms in an existing Tesseract Robot."""
    for name, (pos, quat_wxyz) in obstacle_poses.items():
        iso = Isometry3d(
            Pose.from_xyz_quat(
                [float(v) for v in pos],
                _quat_wxyz_to_xyzw(quat_wxyz),
            ).matrix
        )
        robot.env.applyCommand(ChangeJointOriginCommand(f"joint_{name}", iso))


def make_trajopt_profiles(margin: float, pipeline: str) -> ProfileDictionary:
    """Build Tesseract profiles with a hard collision margin and soft cost buffer."""
    profiles = (
        create_freespace_pipeline_profiles()
        if pipeline == "FreespacePipeline"
        else ProfileDictionary()
    )
    composite, plan_prof = _create_trajopt_profiles()
    composite.collision_constraint_config.contact_manager_config.default_margin = float(margin)
    composite.collision_cost_config.contact_manager_config.default_margin = float(margin) + 0.02
    for pname in TRAJOPT_PROFILE_NAMES:
        ProfileDictionary_addTrajOptCompositeProfile(
            profiles, TRAJOPT_DEFAULT_NAMESPACE, pname, composite
        )
        ProfileDictionary_addTrajOptPlanProfile(
            profiles, TRAJOPT_DEFAULT_NAMESPACE, pname, plan_prof
        )
    return profiles


@dataclass
class TrajOptPlan:
    """Discrete double-integrator-consistent nominal trajectory from TrajOpt."""

    qs: np.ndarray            # (T, n_dof)
    dqs: np.ndarray           # (T, n_dof)
    ddqs: np.ndarray          # (T - 1, n_dof)
    dt: float
    plan_time_s: float
    successful: bool
    message: str
    raw_waypoints: np.ndarray  # (W, n_dof)
    pipeline_used: str = ""


class TrajOptPlanner:
    """Outer-loop TrajOpt planner and fallback replanner built on Tesseract."""

    def __init__(
        self,
        robot_cfg: Robot,
        obstacles: list[ObstacleSpec] | None = None,
        control_dt: float = 0.02,
        pipeline: str = "TrajOptPipeline",
        safety_margin: float = 0.03,
        escape_margin: float = 0.0,
        speed_scale: float = 0.65,
    ) -> None:
        self.cfg = robot_cfg
        self.obstacles = list(obstacles or [])
        self.control_dt = float(control_dt)
        self.pipeline = pipeline
        self.safety_margin = float(safety_margin)
        self.escape_margin = float(escape_margin)
        self.speed_scale = float(speed_scale)

        self.robot = self.cfg.load_tesseract_robot()
        if self.obstacles:
            add_obstacles_to_robot(self.robot, self.obstacles, parent_link=self.cfg.base_frame)

        self.joint_names = list(self.cfg.joints)
        self.composer = TaskComposer.from_config()

        # Cache profiles for primary, escape-margin, and OMPL-seeded fallback solves
        self._profiles_cache: dict[tuple[str, float], ProfileDictionary] = {}

    def _get_profiles(self, pipeline: str, margin: float) -> ProfileDictionary:
        key = (pipeline, round(float(margin), 6))
        if key not in self._profiles_cache:
            self._profiles_cache[key] = make_trajopt_profiles(margin, pipeline)
        return self._profiles_cache[key]

    def update_obstacles(self, obstacle_poses: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
        if obstacle_poses:
            move_obstacles_in_robot(self.robot, obstacle_poses)

    def _solve_program(
        self,
        program: MotionProgram,
        use_fallback: bool = True,
        allow_ompl_fallback: bool = True,
    ) -> tuple[object, float, str]:
        """Run primary pipeline, falling back to escape_margin and optionally FreespacePipeline."""
        attempts: list[tuple[str, str, float]] = [
            (self.pipeline, self.pipeline, self.safety_margin),
        ]
        if use_fallback:
            attempts.append(
                (f"escape@{self.escape_margin:g}m", "TrajOptPipeline", self.escape_margin)
            )
            if allow_ompl_fallback:
                if self.pipeline != "FreespacePipeline":
                    attempts.append(
                        ("FreespacePipeline", "FreespacePipeline", self.safety_margin)
                    )
                attempts.append(
                    (f"FreespacePipeline@{self.escape_margin:g}m", "FreespacePipeline", self.escape_margin)
                )

        t0 = time.perf_counter()
        last_res = None
        for label, pipe, margin in attempts:
            res = self.composer.plan(
                self.robot, program, pipeline=pipe, profiles=self._get_profiles(pipe, margin)
            )
            last_res = res
            if res.successful and len(res.trajectory) >= 2:
                return res, time.perf_counter() - t0, label
        return last_res, time.perf_counter() - t0, "failed"

    def plan_to_joint_goal(
        self,
        q_start: np.ndarray,
        q_goal: np.ndarray,
        dq_start: np.ndarray | None = None,
        seed_waypoints: np.ndarray | None = None,
        min_duration_s: float = 1.0,
        use_fallback: bool = True,
        allow_ompl_fallback: bool = True,
    ) -> TrajOptPlan:
        """Plan collision-free trajectory from q_start to q_goal and time-parameterize."""
        q0 = np.asarray(q_start, dtype=float)
        qg = np.asarray(q_goal, dtype=float)
        self.robot.set_joints(q0, joint_names=self.joint_names)
        if self.cfg.tesseract_fixed:
            self.robot.set_joints(self.cfg.tesseract_fixed)

        program = (
            MotionProgram(
                self.cfg.group_name,
                tcp_frame=self.cfg.tcp_frame,
                working_frame=self.cfg.base_frame,
            )
            .set_joint_names(self.joint_names)
            .move_to(StateTarget(q0, names=self.joint_names))
        )
        if seed_waypoints is not None and len(seed_waypoints) > 2:
            mid_idx = len(seed_waypoints) // 2
            program.move_to(
                StateTarget(np.asarray(seed_waypoints[mid_idx], dtype=float), names=self.joint_names)
            )
        program.move_to(StateTarget(qg, names=self.joint_names))

        res, plan_time_s, used_label = self._solve_program(
            program, use_fallback=use_fallback, allow_ompl_fallback=allow_ompl_fallback
        )

        if res is None or not res.successful or len(res.trajectory) < 2:
            return TrajOptPlan(
                qs=np.zeros((0, self.cfg.n_dof)),
                dqs=np.zeros((0, self.cfg.n_dof)),
                ddqs=np.zeros((0, self.cfg.n_dof)),
                dt=self.control_dt,
                plan_time_s=plan_time_s,
                successful=False,
                message=str(res.message) if res is not None else "no result",
                raw_waypoints=np.zeros((0, self.cfg.n_dof)),
                pipeline_used=used_label,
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
            pipeline_used=used_label,
        )

    def plan_to_cartesian_goal(
        self,
        q_start: np.ndarray,
        ee_pos: np.ndarray,
        ee_quat_xyzw: np.ndarray,
        dq_start: np.ndarray | None = None,
        min_duration_s: float = 1.0,
        use_fallback: bool = True,
    ) -> TrajOptPlan:
        """Plan collision-free trajectory from q_start to a 6D end-effector pose."""
        q0 = np.asarray(q_start, dtype=float)
        self.robot.set_joints(q0, joint_names=self.joint_names)
        if self.cfg.tesseract_fixed:
            self.robot.set_joints(self.cfg.tesseract_fixed)
        target_pose = Pose.from_xyz_quat(list(ee_pos), list(ee_quat_xyzw))

        program = (
            MotionProgram(
                self.cfg.group_name,
                tcp_frame=self.cfg.tcp_frame,
                working_frame=self.cfg.base_frame,
            )
            .set_joint_names(self.joint_names)
            .move_to(StateTarget(q0, names=self.joint_names))
            .move_to(CartesianTarget(target_pose))
        )

        res, plan_time_s, used_label = self._solve_program(program, use_fallback=use_fallback)

        if res is None or not res.successful or len(res.trajectory) < 2:
            return TrajOptPlan(
                qs=np.zeros((0, self.cfg.n_dof)),
                dqs=np.zeros((0, self.cfg.n_dof)),
                ddqs=np.zeros((0, self.cfg.n_dof)),
                dt=self.control_dt,
                plan_time_s=plan_time_s,
                successful=False,
                message=str(res.message) if res is not None else "no result",
                raw_waypoints=np.zeros((0, self.cfg.n_dof)),
                pipeline_used=used_label,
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
            pipeline_used=used_label,
        )

    def _time_parameterize(
        self,
        waypoints: np.ndarray,
        dq_start: np.ndarray | None = None,
        min_duration_s: float = 1.0,
        max_duration_s: float = 25.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Fit a smooth C2 spline and resample as an exact discrete double-integrator trajectory."""
        n = self.cfg.n_dof
        # Drop near-duplicate interior waypoints to avoid degenerate spline knots
        if len(waypoints) > 2:
            keep = [0]
            for i in range(1, len(waypoints) - 1):
                if float(np.linalg.norm(waypoints[i] - waypoints[keep[-1]])) > 1e-5:
                    keep.append(i)
            keep.append(len(waypoints) - 1)
            waypoints = waypoints[keep]

        diffs = np.abs(np.diff(waypoints, axis=0))
        v_lim = self.cfg.vel_limits * self.speed_scale
        a_lim = self.cfg.acc_limits * self.speed_scale

        seg_times = np.maximum(np.max(diffs / v_lim[None, :], axis=1) * 1.4, 0.05)
        total_t = min(max(float(np.sum(seg_times)), float(min_duration_s)), float(max_duration_s))
        seg_times = seg_times * (total_t / float(np.sum(seg_times)))
        knot_t = np.concatenate([[0.0], np.cumsum(seg_times)])

        dq0 = np.zeros(n) if dq_start is None else np.clip(np.asarray(dq_start, dtype=float), -v_lim, v_lim)
        cs = CubicSpline(knot_t, waypoints, bc_type=((1, dq0), (1, np.zeros(n))))

        for _ in range(5):
            t_dense = np.linspace(0.0, knot_t[-1], min(2000, max(100, int(knot_t[-1] / self.control_dt))))
            v_peak = np.max(np.abs(cs(t_dense, 1)) / v_lim[None, :])
            a_peak = np.max(np.abs(cs(t_dense, 2)) / a_lim[None, :])
            scale = min(max(float(v_peak), float(np.sqrt(max(a_peak, 1e-9))), 1.0), 2.5)
            if scale <= 1.02 or knot_t[-1] >= max_duration_s:
                break
            new_total = min(float(knot_t[-1]) * scale, float(max_duration_s))
            knot_t = knot_t * (new_total / float(knot_t[-1]))
            # Dampen initial velocity boundary if dilation hits the ceiling
            if new_total >= max_duration_s:
                dq0 = np.zeros(n)
            cs = CubicSpline(knot_t, waypoints, bc_type=((1, dq0), (1, np.zeros(n))))

        n_steps = max(2, int(np.ceil(knot_t[-1] / self.control_dt)))
        t_grid = np.linspace(0.0, knot_t[-1], n_steps + 1)

        q_samp = cs(t_grid)
        dqs = cs(t_grid, 1)
        dqs[-1] = 0.0
        ddqs = np.diff(dqs, axis=0) / self.control_dt
        qs = np.zeros((n_steps + 1, n), dtype=float)
        qs[0] = q_samp[0]
        dqs_int = np.zeros((n_steps + 1, n), dtype=float)
        dqs_int[0] = dqs[0]
        for k in range(n_steps):
            pos_corr = 2.0 * (q_samp[k + 1] - (qs[k] + self.control_dt * dqs_int[k])) / (self.control_dt**2)
            ddqs[k] = 0.7 * ddqs[k] + 0.3 * pos_corr
            qs[k + 1] = qs[k] + self.control_dt * dqs_int[k] + 0.5 * (self.control_dt**2) * ddqs[k]
            dqs_int[k + 1] = dqs_int[k] + self.control_dt * ddqs[k]

        return qs, dqs_int, ddqs
