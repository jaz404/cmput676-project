"""Episode metrics aggregation and Boschloo exact statistical tests."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import numpy as np
import pandas as pd
from scipy.stats import boschloo_exact

from src.control.pid_controller import ControllerResult
from src.robots import Robot


@dataclass
class EpisodeMetrics:
    robot: str
    scenario: str
    disturbance: str
    seed: int
    controller: str
    success: int
    n_collisions: int
    total_contacts: int
    min_clearance_m: float
    final_q_err_rad: float
    final_ee_err_m: float
    joint_path_length_rad: float
    ee_path_length_m: float
    total_task_time_s: float
    sim_time_s: float
    planning_time_s: float
    control_compute_time_s: float
    mean_step_ms: float
    p95_step_ms: float
    n_replans: int
    n_replan_failures: int

    def to_dict(self) -> dict:
        return asdict(self)


def compute_episode_metrics(
    res: ControllerResult,
    robot_cfg: Robot,
    scenario: str,
    disturbance: str,
    seed: int,
    controller_label: str | None = None,
) -> EpisodeMetrics:
    q_traj = res.q_traj
    ee_traj = res.ee_traj
    if len(q_traj) >= 2:
        dq_steps = robot_cfg.wrap_joint_error(np.diff(q_traj, axis=0))
        joint_len = float(np.sum(np.linalg.norm(dq_steps, axis=1)))
        ee_len = float(np.sum(np.linalg.norm(np.diff(ee_traj, axis=0), axis=1)))
    else:
        joint_len = 0.0
        ee_len = 0.0

    if res.per_step_compute_ms:
        arr = np.asarray(res.per_step_compute_ms, dtype=float)
        mean_ms = float(np.mean(arr))
        p95_ms = float(np.percentile(arr, 95))
    else:
        mean_ms = 0.0
        p95_ms = 0.0

    return EpisodeMetrics(
        robot=robot_cfg.name,
        scenario=scenario,
        disturbance=disturbance,
        seed=seed,
        controller=controller_label or res.controller_name,
        success=int(res.reached_goal),
        n_collisions=int(res.n_collisions),
        total_contacts=int(res.total_contacts),
        min_clearance_m=float(res.min_clearance_m),
        final_q_err_rad=float(res.final_q_err_rad),
        final_ee_err_m=float(res.final_ee_err_m),
        joint_path_length_rad=joint_len,
        ee_path_length_m=ee_len,
        total_task_time_s=float(res.total_task_time_s),
        sim_time_s=float(res.sim_time_s),
        planning_time_s=float(res.planning_time_s),
        control_compute_time_s=float(res.control_compute_time_s),
        mean_step_ms=mean_ms,
        p95_step_ms=p95_ms,
        n_replans=int(res.n_replans),
        n_replan_failures=int(res.n_replan_failures),
    )


def summarize_results(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate metrics by controller across scenarios, disturbances, and seeds."""
    agg = (
        df.groupby("controller", as_index=False)
        .agg(
            episodes=("success", "count"),
            success_rate=("success", "mean"),
            collision_rate=("n_collisions", lambda s: float(np.mean(s > 0))),
            mean_collisions=("n_collisions", "mean"),
            mean_min_clearance_m=("min_clearance_m", "mean"),
            mean_final_ee_err_m=("final_ee_err_m", "mean"),
            mean_final_q_err_rad=("final_q_err_rad", "mean"),
            mean_ee_path_m=("ee_path_length_m", "mean"),
            mean_joint_path_rad=("joint_path_length_rad", "mean"),
            mean_total_task_time_s=("total_task_time_s", "mean"),
            mean_planning_time_s=("planning_time_s", "mean"),
            mean_step_ms=("mean_step_ms", "mean"),
            p95_step_ms=("p95_step_ms", "mean"),
            mean_replans=("n_replans", "mean"),
        )
        .sort_values("success_rate", ascending=False)
    )
    return agg


def boschloo_comparison(
    df: pd.DataFrame,
    baseline: str,
    proposed: str,
) -> dict[str, dict[str, float]]:
    """Run Boschloo exact tests (cf. Snyder et al. App. C.2) on collision and success rates."""
    sub_b = df[df["controller"] == baseline]
    sub_p = df[df["controller"] == proposed]
    if sub_b.empty or sub_p.empty:
        return {}

    b_col = int((sub_b["n_collisions"] > 0).sum())
    b_n = int(len(sub_b))
    p_col = int((sub_p["n_collisions"] > 0).sum())
    p_n = int(len(sub_p))
    res_col = boschloo_exact([[p_col, p_n - p_col], [b_col, b_n - b_col]], alternative="less")

    b_suc = int(sub_b["success"].sum())
    p_suc = int(sub_p["success"].sum())
    res_suc = boschloo_exact([[p_suc, p_n - p_suc], [b_suc, b_n - b_suc]], alternative="greater")

    return {
        "collision_reduction": {
            "proposed_rate": p_col / max(1, p_n),
            "baseline_rate": b_col / max(1, b_n),
            "statistic": float(res_col.statistic),
            "pvalue": float(res_col.pvalue),
        },
        "success_improvement": {
            "proposed_rate": p_suc / max(1, p_n),
            "baseline_rate": b_suc / max(1, b_n),
            "statistic": float(res_suc.statistic),
            "pvalue": float(res_suc.pvalue),
        },
    }
