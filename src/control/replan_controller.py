"""Baseline 2: Online TrajOpt replanning controller with wall-clock latency modeling.

Monitors tracking error, obstacle displacement, and minimum clearance online, warm-starting
TrajOpt from the remaining nominal waypoints when triggered. During each online solve, the
arm continues tracking the active plan for the corresponding number of latency steps, and
moving obstacle positions are extrapolated forward by `lookahead_s` using finite-differenced
velocities.
"""
from __future__ import annotations

import time
import numpy as np

from src.control.pid_controller import ControllerResult, _rollout_goal_reached
from src.env import MujocoArmEnv
from src.planning.collision_bridge import CollisionBridge
from src.planning.trajopt_planner import TrajOptPlan, TrajOptPlanner


class TrajOptReplanController:
    """Baseline 2: Incrementally executes TrajOpt and replans online when needed."""

    def __init__(
        self,
        planner: TrajOptPlanner,
        err_thresh: float = 0.15,
        obs_move_thresh: float = 0.06,
        clearance_thresh: float = 0.03,
        min_replan_interval_steps: int = 25,
        lookahead_s: float = 0.12,
        kp: float = 36.0,
        kd: float = 11.0,
        ki: float = 4.0,
        ki_clip: float = 0.8,
        max_accel_scale: float = 2.0,
        hold_during_replan: bool = False,
    ) -> None:
        self.planner = planner
        self.err_thresh = float(err_thresh)
        self.obs_move_thresh = float(obs_move_thresh)
        self.clearance_thresh = float(clearance_thresh)
        self.min_replan_interval_steps = int(min_replan_interval_steps)
        self.lookahead_s = float(lookahead_s)
        self.kp = float(kp)
        self.kd = float(kd)
        self.ki = float(ki)
        self.ki_clip = float(ki_clip)
        self.max_accel_scale = float(max_accel_scale)
        self.hold_during_replan = bool(hold_during_replan)

    def run(
        self,
        env: MujocoArmEnv,
        q_start: np.ndarray,
        q_goal: np.ndarray,
        collision_bridge: CollisionBridge | None = None,
        max_total_steps: int = 900,
        goal_tol: float = 0.05,
        vel_tol: float = 0.10,
        initial_plan: TrajOptPlan | None = None,
    ) -> ControllerResult:
        state = env.reset(q0=q_start)
        self.planner.update_obstacles(state.obstacle_poses)
        if collision_bridge is not None:
            collision_bridge.update_obstacles(state.obstacle_poses)

        plan: TrajOptPlan = (
            initial_plan
            if initial_plan is not None
            else self.planner.plan_to_joint_goal(q_start, q_goal)
        )
        initial_plan_time = plan.plan_time_s
        total_plan_time = initial_plan_time

        if not plan.successful:
            return ControllerResult(
                controller_name="trajopt_replan",
                q_traj=state.q_true[None, :],
                dq_traj=state.dq_true[None, :],
                ee_traj=state.ee_pos[None, :],
                sim_time_s=0.0,
                planning_time_s=total_plan_time,
                control_compute_time_s=0.0,
                total_task_time_s=total_plan_time,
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

        last_replan_obs = {k: (v[0].copy(), v[1].copy()) for k, v in state.obstacle_poses.items()}
        prev_obs_pos = {k: v[0].copy() for k, v in state.obstacle_poses.items()}
        u_scale = env.joint_accel_scale(max_scale=self.max_accel_scale)
        int_err = np.zeros(env.cfg.n_dof, dtype=float)
        ee_goal = env.ee_pos_for_q(q_goal)
        plan_idx = 0
        steps_since_replan = self.min_replan_interval_steps
        n_replans = 0
        n_replan_failures = 0
        settled_steps = 0

        for _step in range(max_total_steps):
            T = len(plan.ddqs)
            if plan_idx < T:
                q_ref = plan.qs[plan_idx]
                dq_ref = plan.dqs[plan_idx]
                ddq_ref = plan.ddqs[plan_idx]
            else:
                q_ref = q_goal
                dq_ref = np.zeros(env.cfg.n_dof)
                ddq_ref = np.zeros(env.cfg.n_dof)

            # Estimate obstacle velocities for optional lookahead
            obs_vel_map = {
                name: (state.obstacle_poses[name][0] - prev_obs_pos[name]) / env.control_dt
                for name in state.obstacle_poses
                if name in prev_obs_pos
            }
            prev_obs_pos = {name: v[0].copy() for name, v in state.obstacle_poses.items()}

            e_q = env.cfg.wrap_joint_error(state.q - q_ref)
            e_dq = state.dq - dq_ref

            # Check replanning triggers
            need_replan = False
            if steps_since_replan >= self.min_replan_interval_steps and plan_idx < T - 5:
                if float(np.linalg.norm(e_q)) > self.err_thresh:
                    need_replan = True
                elif state.obstacle_poses:
                    obs_shift = max(
                        float(np.linalg.norm(state.obstacle_poses[k][0] - last_replan_obs[k][0]))
                        for k in state.obstacle_poses
                    )
                    if obs_shift > self.obs_move_thresh:
                        need_replan = True
                if not need_replan and state.min_obstacle_dist < self.clearance_thresh:
                    need_replan = True

            if need_replan:
                n_replans += 1
                steps_since_replan = 0

                # Apply optional first-order lookahead to moving obstacles
                pred_poses = {}
                for name, (pos, quat) in state.obstacle_poses.items():
                    v_obs = obs_vel_map.get(name)
                    if self.lookahead_s > 0.0 and v_obs is not None:
                        pred_poses[name] = (pos + self.lookahead_s * v_obs, quat)
                    else:
                        pred_poses[name] = (pos, quat)
                self.planner.update_obstacles(pred_poses)
                last_replan_obs = {k: (v[0].copy(), v[1].copy()) for k, v in state.obstacle_poses.items()}

                # Replan online using fast TrajOptPipeline (+ escape_margin), never hanging on OMPL
                orig_pipe = self.planner.pipeline
                self.planner.pipeline = "TrajOptPipeline"
                try:
                    new_plan = self.planner.plan_to_joint_goal(
                        q_start=state.q,
                        q_goal=q_goal,
                        dq_start=None if self.hold_during_replan else state.dq,
                        seed_waypoints=plan.qs[plan_idx:],
                        min_duration_s=max(0.4, (T - plan_idx) * env.control_dt * 0.5),
                        use_fallback=True,
                        allow_ompl_fallback=False,
                    )
                finally:
                    self.planner.pipeline = orig_pipe
                total_plan_time += new_plan.plan_time_s

                # Simulate physical robot execution during replanning wall-clock latency
                latency_steps = int(np.ceil(new_plan.plan_time_s / env.control_dt))
                q_hold = state.q.copy()
                for _ in range(min(latency_steps, max_total_steps - len(q_hist))):
                    if self.hold_during_replan:
                        e_w = env.cfg.wrap_joint_error(state.q - q_hold)
                        int_err = np.clip(int_err + e_w * env.control_dt, -self.ki_clip, self.ki_clip)
                        ddq_wait = -u_scale * (self.kp * e_w + self.kd * state.dq + self.ki * int_err)
                    else:
                        idx_w = min(plan_idx, T - 1)
                        e_w = env.cfg.wrap_joint_error(state.q - plan.qs[idx_w])
                        int_err = np.clip(int_err + e_w * env.control_dt, -self.ki_clip, self.ki_clip)
                        ddq_wait = (
                            plan.ddqs[idx_w]
                            - u_scale * (
                                self.kp * e_w
                                + self.kd * (state.dq - plan.dqs[idx_w])
                                + self.ki * int_err
                            )
                        )
                        plan_idx += 1
                    state = env.step_accel(ddq_wait)
                    q_hist.append(state.q_true.copy())
                    dq_hist.append(state.dq_true.copy())
                    ee_hist.append(state.ee_pos.copy())
                    if state.in_collision:
                        n_collisions += 1
                        total_contacts += state.n_contacts
                    min_clear = min(min_clear, float(state.min_obstacle_dist))

                prev_obs_pos = {name: v[0].copy() for name, v in state.obstacle_poses.items()}

                if new_plan.successful:
                    plan = new_plan
                    plan_idx = 0
                    q_ref = plan.qs[0]
                    dq_ref = plan.dqs[0]
                    ddq_ref = plan.ddqs[0]
                    e_q = env.cfg.wrap_joint_error(state.q - q_ref)
                    e_dq = state.dq - dq_ref
                else:
                    n_replan_failures += 1

            t0 = time.perf_counter()
            int_err = np.clip(int_err + e_q * env.control_dt, -self.ki_clip, self.ki_clip)
            ddq_cmd = ddq_ref - u_scale * (self.kp * e_q + self.kd * e_dq + self.ki * int_err)
            step_times_ms.append((time.perf_counter() - t0) * 1000.0)

            state = env.step_accel(ddq_cmd)
            q_hist.append(state.q_true.copy())
            dq_hist.append(state.dq_true.copy())
            ee_hist.append(state.ee_pos.copy())
            plan_idx += 1
            steps_since_replan += 1

            if state.in_collision:
                n_collisions += 1
                total_contacts += state.n_contacts
            min_clear = min(min_clear, float(state.min_obstacle_dist))

            if plan_idx >= len(plan.ddqs):
                settled_steps += 1
                if _rollout_goal_reached(
                    state.q_true, state.dq_true, q_goal, env, goal_tol, vel_tol,
                    ee_pos=state.ee_pos, ee_goal=ee_goal,
                ):
                    break
                if settled_steps >= 150:
                    break
            if len(q_hist) >= max_total_steps:
                break

        reached = _rollout_goal_reached(
            state.q_true, state.dq_true, q_goal, env, goal_tol, vel_tol,
            ee_pos=state.ee_pos, ee_goal=ee_goal,
        )
        final_q_err = float(np.linalg.norm(env.cfg.wrap_joint_error(state.q_true - q_goal)))
        final_ee_err = float(np.linalg.norm(state.ee_pos - ee_goal))
        compute_s = sum(step_times_ms) / 1000.0
        # state.sim_time includes latency_steps executed during online replans;
        # add initial offline planning time and inner-loop PID compute time.
        total_task_time_s = state.sim_time + initial_plan_time + compute_s
        return ControllerResult(
            controller_name="trajopt_replan",
            q_traj=np.vstack(q_hist),
            dq_traj=np.vstack(dq_hist),
            ee_traj=np.vstack(ee_hist),
            sim_time_s=state.sim_time,
            planning_time_s=total_plan_time,
            control_compute_time_s=compute_s,
            total_task_time_s=total_task_time_s,
            per_step_compute_ms=step_times_ms,
            n_collisions=n_collisions,
            total_contacts=total_contacts,
            min_clearance_m=min_clear,
            reached_goal=reached and n_collisions == 0,
            final_q_err_rad=final_q_err,
            final_ee_err_m=final_ee_err,
            n_replans=n_replans,
            n_replan_failures=n_replan_failures,
        )
