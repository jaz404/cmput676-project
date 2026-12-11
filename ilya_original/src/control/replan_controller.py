from __future__ import annotations

import time
import numpy as np

from src.env.mujoco_arm_env import MujocoArmEnv
from src.planning.collision_bridge import CollisionBridge
from src.planning.trajopt_planner import TrajOptPlan, TrajOptPlanner
from src.control.pid_controller import ControllerResult, _rollout_goal_reached


class TrajOptReplanController:
    """
    Baseline 2: Incrementally executes TrajOpt and triggers online re-optimization
    when tracking error, obstacle displacement, or clearance violates thresholds.
    Explicitly models wall-clock replanning latency during task execution.
    """

    def __init__(
        self,
        planner: TrajOptPlanner,
        err_thresh: float = 0.08,
        obs_move_thresh: float = 0.04,
        clearance_thresh: float = 0.04,
        min_replan_interval_steps: int = 15,
        kp: float = 65.0,
        kd: float = 14.0,
        hold_during_replan: bool = True,
    ) -> None:
        self.planner = planner
        self.err_thresh = float(err_thresh)
        self.obs_move_thresh = float(obs_move_thresh)
        self.clearance_thresh = float(clearance_thresh)
        self.min_replan_interval_steps = int(min_replan_interval_steps)
        self.kp = float(kp)
        self.kd = float(kd)
        self.hold_during_replan = bool(hold_during_replan)

    def run(
        self,
        env: MujocoArmEnv,
        q_start: np.ndarray,
        q_goal: np.ndarray,
        collision_bridge: CollisionBridge | None = None,
        max_total_steps: int = 1000,
        goal_tol: float = 0.05,
        vel_tol: float = 0.10,
    ) -> ControllerResult:
        state = env.reset(q0=q_start)
        self.planner.update_obstacles(state.obstacle_poses)
        if collision_bridge is not None:
            collision_bridge.update_obstacles(state.obstacle_poses)

        plan: TrajOptPlan = self.planner.plan_to_joint_goal(q_start, q_goal)
        total_plan_time = plan.plan_time_s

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

        last_obs_poses = {k: (v[0].copy(), v[1].copy()) for k, v in state.obstacle_poses.items()}
        u_scale = np.clip(env.joint_accel_scale(), 1.0, 2.5)
        ee_goal = np.asarray(self.planner.robot.fk(env.cfg.group_name, q_goal).translation, dtype=float)
        plan_idx = 0
        steps_since_replan = self.min_replan_interval_steps
        n_replans = 0
        n_replan_failures = 0
        settled_steps = 0

        for step in range(max_total_steps):
            T = len(plan.ddqs)
            if plan_idx < T:
                q_ref = plan.qs[plan_idx]
                dq_ref = plan.dqs[plan_idx]
                ddq_ref = plan.ddqs[plan_idx]
            else:
                q_ref = q_goal
                dq_ref = np.zeros(env.cfg.n_dof)
                ddq_ref = np.zeros(env.cfg.n_dof)

            t0 = time.perf_counter()
            e_q = env.cfg.wrap_joint_error(state.q - q_ref)
            e_dq = state.dq - dq_ref

            # Check replanning triggers
            need_replan = False
            if steps_since_replan >= self.min_replan_interval_steps and plan_idx < T - 5:
                if float(np.linalg.norm(e_q)) > self.err_thresh:
                    need_replan = True
                elif state.obstacle_poses:
                    obs_shift = max(
                        float(np.linalg.norm(state.obstacle_poses[k][0] - last_obs_poses[k][0]))
                        for k in state.obstacle_poses
                    )
                    if obs_shift > self.obs_move_thresh:
                        need_replan = True
                if not need_replan and state.min_obstacle_dist < self.clearance_thresh:
                    need_replan = True

            if need_replan:
                n_replans += 1
                steps_since_replan = 0
                self.planner.update_obstacles(state.obstacle_poses)
                last_obs_poses = {k: (v[0].copy(), v[1].copy()) for k, v in state.obstacle_poses.items()}
                new_plan = self.planner.plan_to_joint_goal(
                    q_start=state.q,
                    q_goal=q_goal,
                    dq_start=state.dq if self.hold_during_replan is False else None,
                    seed_waypoints=plan.qs[plan_idx:],
                    min_duration_s=0.4,
                )
                total_plan_time += new_plan.plan_time_s
                # Simulate physical robot behavior during replanning wall-clock latency
                latency_steps = int(np.ceil(new_plan.plan_time_s / env.control_dt))
                q_hold = state.q.copy()
                for _ in range(min(latency_steps, max_total_steps - len(q_hist))):
                    if self.hold_during_replan:
                        ddq_wait = -u_scale * (self.kp * env.cfg.wrap_joint_error(state.q - q_hold) + self.kd * state.dq)
                    else:
                        idx_w = min(plan_idx, T - 1)
                        ddq_wait = (
                            plan.ddqs[min(idx_w, T - 1)]
                            - u_scale * (self.kp * env.cfg.wrap_joint_error(state.q - plan.qs[idx_w]) + self.kd * (state.dq - plan.dqs[idx_w]))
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

            ddq_cmd = ddq_ref - u_scale * (self.kp * e_q + self.kd * e_dq)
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
                if settled_steps >= 100:
                    break
            if len(q_hist) >= max_total_steps:
                break

        reached = _rollout_goal_reached(
            state.q_true, state.dq_true, q_goal, env, goal_tol, vel_tol,
            ee_pos=state.ee_pos, ee_goal=ee_goal,
        )
        compute_s = sum(step_times_ms) / 1000.0
        # Physical sim_time already includes latency_steps spent waiting/executing during replanning;
        # add initial offline planning time + residual controller compute overhead
        total_task_time_s = state.sim_time + plan.plan_time_s + compute_s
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
            n_replans=n_replans,
            n_replan_failures=n_replan_failures,
        )
