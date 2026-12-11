"""Baseline 1: Offline TrajOpt planning with fixed PID + nominal inverse-dynamics tracking."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
import numpy as np

from src.env import MujocoArmEnv
from src.planning.collision_bridge import CollisionBridge
from src.planning.trajopt_planner import TrajOptPlan, TrajOptPlanner


@dataclass
class ControllerResult:
    """Episode execution trace and timing breakdown for benchmarking."""

    controller_name: str
    q_traj: np.ndarray              # (K, n_dof) true joint trajectory
    dq_traj: np.ndarray             # (K, n_dof)
    ee_traj: np.ndarray             # (K, 3)
    sim_time_s: float               # Physical execution time in simulation
    planning_time_s: float          # Initial offline + online replanning CPU time
    control_compute_time_s: float   # Total inner-loop CPU time (excludes replanning)
    total_task_time_s: float        # Total completion time (sim_time + initial_plan_time + control_compute)
    per_step_compute_ms: list[float] = field(default_factory=list)
    n_collisions: int = 0           # Number of control steps with MuJoCo contact
    total_contacts: int = 0         # Sum of contact counts across steps
    min_clearance_m: float = float("inf")
    reached_goal: bool = False
    final_q_err_rad: float = 0.0
    final_ee_err_m: float = 0.0
    n_replans: int = 0
    n_replan_failures: int = 0


def _rollout_goal_reached(
    q: np.ndarray,
    dq: np.ndarray,
    q_goal: np.ndarray,
    env: MujocoArmEnv,
    goal_tol: float,
    vel_tol: float,
    ee_pos: np.ndarray | None = None,
    ee_goal: np.ndarray | None = None,
    ee_tol: float = 0.05,
) -> bool:
    dq_err = env.cfg.wrap_joint_error(q - q_goal)
    q_err = float(np.linalg.norm(dq_err))
    v_err = float(np.linalg.norm(dq))
    if q_err <= goal_tol and v_err <= vel_tol:
        return True
    if ee_pos is not None and ee_goal is not None:
        ee_err = float(np.linalg.norm(ee_pos - ee_goal))
        q_arm_err = float(np.linalg.norm(dq_err[: max(1, env.cfg.n_dof - 1)]))
        v_arm_err = float(np.linalg.norm(dq[: max(1, env.cfg.n_dof - 1)]))
        return (
            ee_err <= ee_tol
            and q_arm_err <= max(goal_tol * 2.5, 0.15)
            and v_arm_err <= max(vel_tol * 2.0, 0.25)
        )
    return False


class OfflinePidController:
    """Baseline 1: Plans once offline with TrajOpt and tracks with delay-safe PID + nominal ID."""

    def __init__(
        self,
        planner: TrajOptPlanner,
        kp: float = 36.0,
        kd: float = 11.0,
        ki: float = 4.0,
        ki_clip: float = 0.8,
        max_accel_scale: float = 2.0,
    ) -> None:
        self.planner = planner
        self.kp = float(kp)
        self.kd = float(kd)
        self.ki = float(ki)
        self.ki_clip = float(ki_clip)
        self.max_accel_scale = float(max_accel_scale)

    def run(
        self,
        env: MujocoArmEnv,
        q_start: np.ndarray,
        q_goal: np.ndarray,
        collision_bridge: CollisionBridge | None = None,
        max_hold_steps: int = 150,
        goal_tol: float = 0.05,
        vel_tol: float = 0.10,
        initial_plan: TrajOptPlan | None = None,
    ) -> ControllerResult:
        _ = collision_bridge
        state = env.reset(q0=q_start)
        self.planner.update_obstacles(state.obstacle_poses)
        plan: TrajOptPlan = (
            initial_plan
            if initial_plan is not None
            else self.planner.plan_to_joint_goal(q_start, q_goal)
        )

        if not plan.successful:
            return ControllerResult(
                controller_name="offline_pid",
                q_traj=state.q_true[None, :],
                dq_traj=state.dq_true[None, :],
                ee_traj=state.ee_pos[None, :],
                sim_time_s=0.0,
                planning_time_s=plan.plan_time_s,
                control_compute_time_s=0.0,
                total_task_time_s=plan.plan_time_s,
                min_clearance_m=state.min_obstacle_dist,
                reached_goal=False,
            )

        q_hist = [state.q_true.copy()]
        dq_hist = [state.dq_true.copy()]
        ee_hist = [state.ee_pos.copy()]
        step_times_ms: list[float] = []
        n_collisions = int(state.in_collision)
        total_contacts = int(state.n_contacts)
        min_clear = float(state.min_obstacle_dist)

        int_err = np.zeros(env.cfg.n_dof, dtype=float)
        u_scale = env.joint_accel_scale(max_scale=self.max_accel_scale)
        ee_goal = env.ee_pos_for_q(q_goal)
        T = len(plan.ddqs)
        total_steps = T + max_hold_steps

        for k in range(total_steps):
            if k < T:
                q_ref = plan.qs[k]
                dq_ref = plan.dqs[k]
                ddq_ref = plan.ddqs[k]
            else:
                q_ref = q_goal
                dq_ref = np.zeros(env.cfg.n_dof)
                ddq_ref = np.zeros(env.cfg.n_dof)

            t0 = time.perf_counter()
            e_q = env.cfg.wrap_joint_error(state.q - q_ref)
            e_dq = state.dq - dq_ref
            int_err = np.clip(int_err + e_q * env.control_dt, -self.ki_clip, self.ki_clip)
            ddq_cmd = ddq_ref - u_scale * (self.kp * e_q + self.kd * e_dq + self.ki * int_err)
            step_times_ms.append((time.perf_counter() - t0) * 1000.0)

            state = env.step_accel(ddq_cmd)
            q_hist.append(state.q_true.copy())
            dq_hist.append(state.dq_true.copy())
            ee_hist.append(state.ee_pos.copy())

            if state.in_collision:
                n_collisions += 1
                total_contacts += state.n_contacts
            min_clear = min(min_clear, float(state.min_obstacle_dist))

            if k >= T and _rollout_goal_reached(
                state.q_true, state.dq_true, q_goal, env, goal_tol, vel_tol,
                ee_pos=state.ee_pos, ee_goal=ee_goal,
            ):
                break

        reached = _rollout_goal_reached(
            state.q_true, state.dq_true, q_goal, env, goal_tol, vel_tol,
            ee_pos=state.ee_pos, ee_goal=ee_goal,
        )
        final_q_err = float(np.linalg.norm(env.cfg.wrap_joint_error(state.q_true - q_goal)))
        final_ee_err = float(np.linalg.norm(state.ee_pos - ee_goal))
        compute_s = sum(step_times_ms) / 1000.0
        total_task_time_s = state.sim_time + plan.plan_time_s + compute_s
        return ControllerResult(
            controller_name="offline_pid",
            q_traj=np.vstack(q_hist),
            dq_traj=np.vstack(dq_hist),
            ee_traj=np.vstack(ee_hist),
            sim_time_s=state.sim_time,
            planning_time_s=plan.plan_time_s,
            control_compute_time_s=compute_s,
            total_task_time_s=total_task_time_s,
            per_step_compute_ms=step_times_ms,
            n_collisions=n_collisions,
            total_contacts=total_contacts,
            min_clearance_m=min_clear,
            reached_goal=reached and n_collisions == 0,
            final_q_err_rad=final_q_err,
            final_ee_err_m=final_ee_err,
        )
