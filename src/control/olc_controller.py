"""Proposed controller: Outer-loop TrajOpt + Inner-loop Online Learning Control (OLC).

Adapts Snyder et al. (CoRL 2023) disturbance-action control with TrajOpt (Schulman et al.)
signed-distance contact Jacobians and swept-volume collision checks for 7-DoF manipulators
(Franka Panda and Kinova Gen3).
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
import numpy as np
import osqp
from scipy import sparse
from scipy.linalg import solve_discrete_are

from src.control.pid_controller import ControllerResult, _rollout_goal_reached
from src.control.trust_region import solve_trust_region_max
from src.env import MujocoArmEnv
from src.planning.collision_bridge import CollisionBridge, ContactPairInfo
from src.planning.trajopt_planner import TrajOptPlan, TrajOptPlanner


@dataclass
class OLCConfig:
    """Hyperparameters for adapted Online Learning Control (OLC) with TrajOpt collisions."""

    history_len: int = 3          # Matched disturbance history H
    window_len: int = 8           # Counterfactual replay window W
    lookahead_steps: int = 6      # Safety lookahead horizon L ([2] Eq. 2)
    n_game_iters: int = 2         # Algorithm 2 inner min-max iterations N
    eta_simplex: float = 2.0      # Exponentiated gradient step size on c in Delta_k
    d_m_radius: float = 4.0       # Frobenius radius D_M on gain matrix M
    c_w_clip: float = 10.0        # Matched disturbance norm clip C_w
    lam_perturb: float = 0.005    # FPL perturbation scale lambda
    q_state_reg: float = 8.0      # State deviation penalty weight (position) on x_{t+L}
    q_vel_reg: float = 1.0        # State deviation penalty weight (velocity) on x_{t+L}
    r_ctrl_reg: float = 0.05      # Residual control penalty weight (preserves delay margin)
    col_weight: float = 140.0     # Weight on collision avoidance objective
    d_offset: float = 0.16        # Shift ensuring s_m + d_offset > 0 for quadratic mode
    max_accel_scale: float = 2.0  # Cap on inertia-balancing scale (preserves delay margin)
    ki_integral: float = 4.0      # Anti-windup integral gain for steady-state bias rejection
    ki_clip: float = 0.8          # Integral anti-windup clamp (rad*s)
    objective_mode: str = "l1_hinge"  # "l1_hinge" (OSQP) or "quadratic" (Alg. 2 trust region)
    swept_collision: bool = True  # Use ContinuousContactManager swept check vs discrete
    seed: int = 0


class OLCController:
    """
    Outer-loop TrajOpt nominal planner + Inner-loop Online Learning Control
    using TrajOpt contact Jacobians & swept checks.
    """

    def __init__(
        self,
        planner: TrajOptPlanner,
        collision_bridge: CollisionBridge,
        cfg: OLCConfig | None = None,
    ) -> None:
        self.planner = planner
        self.bridge = collision_bridge
        self.olc_cfg = cfg or OLCConfig()
        self.robot_cfg = planner.cfg

        self._dt = planner.control_dt
        self._n = self.robot_cfg.n_dof
        self._initialized_dynamics = False

    def _init_linear_model(self, env: MujocoArmEnv) -> None:
        """Build inertia-balanced double-integrator model & delay-tolerant LQR gain K."""
        dt = self._dt
        n = self._n
        self.u_scale = env.joint_accel_scale(max_scale=self.olc_cfg.max_accel_scale)
        S_u = np.diag(self.u_scale)

        self.A0 = np.block([[np.eye(n), dt * np.eye(n)], [np.zeros((n, n)), np.eye(n)]])
        self.B = np.vstack([0.5 * (dt**2) * S_u, dt * S_u])
        self.B_pinv = np.linalg.pinv(self.B)
        self.C_q = np.hstack([np.eye(n), np.zeros((n, n))])

        # Delay-tolerant stabilizing LQR gain K
        Q_lqr = np.diag(np.concatenate([np.full(n, 28.0), np.full(n, 3.8)]))
        R_lqr = 0.35 * np.diag(self.u_scale**2)
        P_are = solve_discrete_are(self.A0, self.B, Q_lqr, R_lqr)
        self.K = -np.linalg.solve(R_lqr + self.B.T @ P_are @ self.B, self.B.T @ P_are @ self.A0)
        self.A_tilde = self.A0 + self.B @ self.K

        # L-step safety lookahead transition matrices
        L = max(1, int(self.olc_cfg.lookahead_steps))
        self.A_tilde_L = np.linalg.matrix_power(self.A_tilde, L)
        B_la = np.zeros_like(self.B)
        W_la = np.zeros((2 * n, 2 * n), dtype=float)
        A_pow = np.eye(2 * n)
        for _ in range(L):
            B_la += A_pow @ self.B
            W_la += A_pow
            A_pow = A_pow @ self.A_tilde
        self.B_la = B_la
        self.W_la = W_la
        self.tau_la = L * dt

        self.Q_cost = np.diag(
            np.concatenate([
                np.full(n, self.olc_cfg.q_state_reg),
                np.full(n, self.olc_cfg.q_vel_reg),
            ])
        )
        self.R_cost = self.olc_cfg.r_ctrl_reg * np.eye(n)
        self._initialized_dynamics = True

    def _solve_alg2_quadratic(
        self,
        window: deque,
        P0: np.ndarray,
    ) -> np.ndarray:
        """
        Solve Alg. 2 (hidden-convex min-max game) over the counterfactual window using
        the exact trust-region solver on vec(M) and exponentiated gradient on c_tau.
        """
        n = self._n
        d_feat = self.olc_cfg.history_len * n + 1
        m_dim = n * d_feat
        cfg = self.olc_cfg

        P_reg = np.zeros((m_dim, m_dim), dtype=float)
        p_reg = (cfg.lam_perturb * P0).reshape(-1)
        BT_Q_B = self.B_la.T @ self.Q_cost @ self.B_la
        Q_B = self.Q_cost @ self.B_la
        reg_mat = BT_Q_B + self.R_cost

        W_mat = np.stack([rec[1] for rec in window], axis=0)
        W_sum = W_mat.T @ W_mat
        B_mat = np.stack([rec[0] for rec in window], axis=0)
        P_reg -= np.kron(reg_mat, W_sum)
        p_reg -= 2.0 * ((Q_B.T @ B_mat.T) @ W_mat).reshape(-1)

        step_records = []
        d_act = max(self.bridge.d_safe + 0.06, 0.10)
        for b0_la_tau, w_feat, pairs, x_tau, obs_vel_map in window:
            active_pairs = [p for p in pairs if p.distance < d_act]
            if active_pairs:
                a_vec = np.empty(len(active_pairs), dtype=float)
                h_mat = np.empty((len(active_pairs), n), dtype=float)
                for idx, pair in enumerate(active_pairs):
                    g_x = pair.jac_sd @ self.C_q
                    v_obs = obs_vel_map.get(pair.link_b)
                    obs_shift = -self.tau_la * float(pair.normal_out @ v_obs) if v_obs is not None else 0.0
                    scale = np.sqrt(np.clip((d_act - pair.distance) / max(d_act - self.bridge.d_safe, 0.02), 0.0, 1.5))
                    a_vec[idx] = scale * (pair.distance + obs_shift + cfg.d_offset + float(g_x @ (b0_la_tau - x_tau)))
                    h_mat[idx, :] = scale * (g_x @ self.B_la)
                c_vec = np.full(len(active_pairs), 1.0 / len(active_pairs), dtype=float)
                step_records.append((w_feat, np.outer(w_feat, w_feat), a_vec, h_mat, c_vec))

        if not step_records:
            m_vec = solve_trust_region_max(P_reg, p_reg, cfg.d_m_radius)
            return m_vec.reshape(n, d_feat)

        M = np.zeros((n, d_feat), dtype=float)
        for _ in range(cfg.n_game_iters):
            P_total = P_reg.copy()
            p_total = p_reg.copy()

            p_blocks = np.zeros((n, d_feat), dtype=float)
            for w_feat, wwT, a_vec, h_mat, c_vec in step_records:
                H_weighted = (h_mat.T * c_vec) @ h_mat
                ah_weighted = (c_vec * a_vec) @ h_mat
                P_total += cfg.col_weight * (
                    H_weighted[:, None, :, None] * wwT[None, :, None, :]
                ).reshape(m_dim, m_dim)
                p_blocks += np.outer(ah_weighted, w_feat)

            p_total += (2.0 * cfg.col_weight) * p_blocks.reshape(-1)

            m_vec = solve_trust_region_max(P_total, p_total, cfg.d_m_radius)
            M = m_vec.reshape(n, d_feat)

            for idx_rec, (w_feat, wwT, a_vec, h_mat, c_vec) in enumerate(step_records):
                Mw = M @ w_feat
                vals = (a_vec + h_mat @ Mw) ** 2
                logits = np.log(np.maximum(c_vec, 1e-12)) - cfg.eta_simplex * vals
                logits -= np.max(logits)
                c_new = np.exp(logits)
                c_new /= np.sum(c_new)
                step_records[idx_rec] = (w_feat, wwT, a_vec, h_mat, c_new)

        return M

    def _solve_l1_hinge(self, window: deque) -> np.ndarray:
        """
        Minimize TrajOpt-style L1 signed-distance hinge penalties
        sum |d_safe - sd_m(M)|^+ + LQR state/control regularization via OSQP.
        """
        n = self._n
        d_feat = self.olc_cfg.history_len * n + 1
        m_dim = n * d_feat
        cfg = self.olc_cfg

        P_m = np.eye(m_dim, dtype=float) * 1e-2
        q_m = np.zeros(m_dim, dtype=float)
        BT_Q_B = self.B_la.T @ self.Q_cost @ self.B_la
        Q_B = self.Q_cost @ self.B_la

        hinge_rows = []
        hinge_rhs = []
        for b0_la_tau, w_feat, pairs, x_tau, obs_vel_map in window:
            wwT = np.outer(w_feat, w_feat)
            P_m += 2.0 * np.kron(BT_Q_B + self.R_cost, wwT)
            q_m += 2.0 * np.outer(b0_la_tau @ Q_B, w_feat).reshape(-1)
            for pair in pairs:
                g_x = pair.jac_sd @ self.C_q
                v_obs = obs_vel_map.get(pair.link_b)
                obs_shift = -self.tau_la * float(pair.normal_out @ v_obs) if v_obs is not None else 0.0
                sd0 = pair.distance + obs_shift + float(g_x @ (b0_la_tau - x_tau))
                h = g_x @ self.B_la
                row_m = np.outer(h, w_feat).reshape(-1)
                hinge_rows.append(row_m)
                hinge_rhs.append(self.bridge.d_safe - sd0)

        n_slack = len(hinge_rows)
        n_vars = m_dim + n_slack
        P_full = sparse.block_diag(
            [sparse.csc_matrix(P_m), sparse.csc_matrix((n_slack, n_slack))], format="csc"
        )
        q_full = np.concatenate([q_m, np.full(n_slack, cfg.col_weight)])

        d_lim = cfg.d_m_radius / np.sqrt(max(1, m_dim)) * 3.0
        A_box = sparse.eye(n_vars, format="csc")
        l_box = np.concatenate([np.full(m_dim, -d_lim), np.zeros(n_slack)])
        u_box = np.concatenate([np.full(m_dim, d_lim), np.full(n_slack, np.inf)])

        if n_slack > 0:
            H_mat = sparse.csc_matrix(np.vstack(hinge_rows))
            I_s = sparse.eye(n_slack, format="csc")
            A_hinge = sparse.hstack([H_mat, I_s], format="csc")
            A_all = sparse.vstack([A_box, A_hinge], format="csc")
            l_all = np.concatenate([l_box, np.asarray(hinge_rhs, dtype=float)])
            u_all = np.concatenate([u_box, np.full(n_slack, np.inf)])
        else:
            A_all, l_all, u_all = A_box, l_box, u_box

        prob = osqp.OSQP()
        prob.setup(
            P=P_full, q=q_full, A=A_all, l=l_all, u=u_all,
            verbose=False, polishing=False, eps_abs=1e-3, eps_rel=1e-3, max_iter=150,
        )
        res = prob.solve(raise_error=False)
        if res.x is None:
            return np.zeros((n, d_feat), dtype=float)
        M = np.asarray(res.x[:m_dim], dtype=float).reshape(n, d_feat)
        frob = float(np.linalg.norm(M))
        if frob > cfg.d_m_radius:
            M = M * (cfg.d_m_radius / frob)
        return M

    def run(
        self,
        env: MujocoArmEnv,
        q_start: np.ndarray,
        q_goal: np.ndarray,
        max_hold_steps: int = 150,
        goal_tol: float = 0.05,
        vel_tol: float = 0.10,
        initial_plan: TrajOptPlan | None = None,
    ) -> ControllerResult:
        if not self._initialized_dynamics:
            self._init_linear_model(env)

        cfg = self.olc_cfg
        n = self._n
        d_feat = cfg.history_len * n + 1

        state = env.reset(q0=q_start)
        self.planner.update_obstacles(state.obstacle_poses)
        self.bridge.update_obstacles(state.obstacle_poses)
        plan: TrajOptPlan = (
            initial_plan
            if initial_plan is not None
            else self.planner.plan_to_joint_goal(q_start, q_goal)
        )

        if not plan.successful:
            return ControllerResult(
                controller_name=f"olc_{cfg.objective_mode}",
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

        rng = np.random.default_rng(cfg.seed)
        P0 = rng.exponential(scale=1.0, size=(n, d_feat))
        M = np.zeros((n, d_feat), dtype=float)

        w_history: deque[np.ndarray] = deque(
            [np.zeros(n, dtype=float) for _ in range(cfg.history_len)],
            maxlen=cfg.history_len,
        )
        window: deque = deque(maxlen=cfg.window_len)

        q_hist = [state.q_true.copy()]
        dq_hist = [state.dq_true.copy()]
        ee_hist = [state.ee_pos.copy()]
        step_times_ms: list[float] = []
        n_collisions = int(state.in_collision)
        total_contacts = int(state.n_contacts)
        min_clear = float(state.min_obstacle_dist)

        T = len(plan.ddqs)
        total_steps = T + max_hold_steps
        ee_goal = env.ee_pos_for_q(q_goal)
        int_err = np.zeros(n, dtype=float)
        x_prev = np.zeros(2 * n, dtype=float)
        u_prev = np.zeros(n, dtype=float)
        q_prev = state.q.copy()
        prev_obs_pos = {k: v[0].copy() for k, v in state.obstacle_poses.items()}

        for k in range(total_steps):
            if k < T:
                q_ref, dq_ref, ddq_ref = plan.qs[k], plan.dqs[k], plan.ddqs[k]
            else:
                q_ref, dq_ref, ddq_ref = q_goal, np.zeros(n), np.zeros(n)

            t0 = time.perf_counter()
            e_q = self.robot_cfg.wrap_joint_error(state.q - q_ref)
            x_t = np.concatenate([e_q, state.dq - dq_ref])
            int_err = np.clip(int_err + e_q * env.control_dt, -cfg.ki_clip, cfg.ki_clip)

            if k > 0:
                w_rec = x_t - (self.A0 @ x_prev + self.B @ u_prev)
                w_matched = self.B_pinv @ w_rec
                w_norm = float(np.linalg.norm(w_matched))
                if w_norm > cfg.c_w_clip:
                    w_matched = w_matched * (cfg.c_w_clip / w_norm)
                w_history.appendleft(w_matched)

                w_feat = np.concatenate(list(w_history) + [np.array([1.0])])
                b0_la = self.A_tilde_L @ x_t + self.W_la @ w_rec
                obs_vel_map = {
                    name: (state.obstacle_poses[name][0] - prev_obs_pos[name]) / self.planner.control_dt
                    for name in state.obstacle_poses
                    if name in prev_obs_pos
                }
                prev_obs_pos = {name: v[0].copy() for name, v in state.obstacle_poses.items()}

                self.bridge.update_obstacles(state.obstacle_poses)
                if cfg.swept_collision:
                    pairs = self.bridge.query_swept(q_prev, state.q, include_self=True)
                else:
                    pairs = self.bridge.query_discrete(state.q, include_self=True)

                window.append((b0_la, w_feat, pairs, x_t, obs_vel_map))
                if k >= cfg.history_len:
                    if cfg.objective_mode == "quadratic":
                        M = self._solve_alg2_quadratic(window, P0)
                    elif cfg.objective_mode == "l1_hinge":
                        M = self._solve_l1_hinge(window)
                    else:
                        raise ValueError(f"Unknown OLC objective_mode: {cfg.objective_mode}")
            else:
                w_feat = np.concatenate(list(w_history) + [np.array([1.0])])

            u_res = M @ w_feat
            u_int = -cfg.ki_integral * int_err
            u_t = self.K @ x_t + u_int + u_res
            ddq_cmd = ddq_ref + self.u_scale * u_t

            # Soft joint-limit barrier safety guard
            q_margin = 0.08
            near_lo = state.q < (self.robot_cfg.joint_lower + q_margin)
            near_hi = state.q > (self.robot_cfg.joint_upper - q_margin)
            mask_non_cont = ~np.asarray(self.robot_cfg.continuous_joint_mask, dtype=bool)
            ddq_cmd = np.where(
                near_lo & mask_non_cont,
                np.maximum(ddq_cmd, 20.0 * (self.robot_cfg.joint_lower + q_margin - state.q) - 5.0 * state.dq),
                ddq_cmd,
            )
            ddq_cmd = np.where(
                near_hi & mask_non_cont,
                np.minimum(ddq_cmd, 20.0 * (self.robot_cfg.joint_upper - q_margin - state.q) - 5.0 * state.dq),
                ddq_cmd,
            )

            step_times_ms.append((time.perf_counter() - t0) * 1000.0)

            x_prev = x_t
            u_prev = u_t
            q_prev = state.q.copy()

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
        final_q_err = float(np.linalg.norm(self.robot_cfg.wrap_joint_error(state.q_true - q_goal)))
        final_ee_err = float(np.linalg.norm(state.ee_pos - ee_goal))
        compute_s = sum(step_times_ms) / 1000.0
        total_task_time_s = state.sim_time + plan.plan_time_s + compute_s
        return ControllerResult(
            controller_name=f"olc_{cfg.objective_mode}",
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
