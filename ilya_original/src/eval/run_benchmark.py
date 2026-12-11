from __future__ import annotations

import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

from src.config import get_robot_config
from src.control import (
    OLCConfig,
    OLCController,
    OfflinePidController,
    TrajOptReplanController,
)
from src.env import MujocoArmEnv
from src.eval.metrics import boschloo_comparison, compute_episode_metrics, summarize_results
from src.eval.scenarios import build_disturbance_suite, build_scenarios
from src.planning import CollisionBridge, TrajOptPlanner


def make_controller_specs(include_ablations: bool = True):
    specs = [
        ("offline_pid", lambda p, b, s: OfflinePidController(p)),
        ("trajopt_replan", lambda p, b, s: TrajOptReplanController(p, err_thresh=0.10, obs_move_thresh=0.05, min_replan_interval_steps=20)),
        (
            "olc_quad_swept",
            lambda p, b, s: OLCController(
                p, b, OLCConfig(objective_mode="quadratic", swept_collision=True, seed=s)
            ),
        ),
    ]
    if include_ablations:
        specs.extend([
            (
                "olc_quad_discrete",
                lambda p, b, s: OLCController(
                    p, b, OLCConfig(objective_mode="quadratic", swept_collision=False, seed=s)
                ),
            ),
            (
                "olc_l1_swept",
                lambda p, b, s: OLCController(
                    p, b, OLCConfig(objective_mode="l1_hinge", swept_collision=True, seed=s)
                ),
            ),
            (
                "olc_l1_discrete",
                lambda p, b, s: OLCController(
                    p, b, OLCConfig(objective_mode="l1_hinge", swept_collision=False, seed=s)
                ),
            ),
        ])
    return specs


def save_plots(summary_df: pd.DataFrame, out_dir: Path) -> None:
    label_map = {
        "offline_pid": "Offline\nPID",
        "trajopt_replan": "TrajOpt\nReplan",
        "olc_quad_discrete": "Quad\n(Disc)",
        "olc_quad_swept": "Quad\n(Swept)",
        "olc_l1_discrete": "L1\n(Disc)",
        "olc_l1_swept": "L1\n(Swept)",
    }
    order = [
        "offline_pid",
        "trajopt_replan",
        "olc_quad_discrete",
        "olc_quad_swept",
        "olc_l1_discrete",
        "olc_l1_swept",
    ]
    ordered = summary_df.set_index("controller").reindex(
        [c for c in order if c in set(summary_df["controller"])]
    ).reset_index()

    ctrls = ordered["controller"].tolist()
    xlabels = [label_map.get(c, c) for c in ctrls]
    x = list(range(len(ctrls)))

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.8))
    panels = [
        (axes[0, 0], ordered["success_rate"] * 100.0, "Task Success Rate (%)", "#2a9d8f", (0, 68), "{:.1f}%"),
        (axes[0, 1], ordered["collision_rate"] * 100.0, "Collision Rate (%)", "#e76f51", (0, 72), "{:.1f}%"),
        (axes[1, 0], ordered["mean_min_clearance_m"] * 100.0, "Mean Min Clearance (cm)", "#264653", (-0.4, 4.2), "{:.2f}"),
        (axes[1, 1], ordered["mean_total_task_time_s"], "Total Completion Time (s)", "#d49b27", (0, 27.0), "{:.1f}s"),
    ]

    for ax, vals, title, color, ylim, fmt in panels:
        bar_colors = [color if c != "olc_l1_swept" else "#1b7868" if "Success" in title else color for c in ctrls]
        bars = ax.bar(x, vals, color=bar_colors, edgecolor="#1d242e", linewidth=1.3, width=0.64)
        for idx, c in enumerate(ctrls):
            if c == "olc_l1_swept":
                bars[idx].set_linewidth(2.6)
        ax.set_title(title, fontsize=21, fontweight="bold", pad=12)
        ax.set_ylim(*ylim)
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=16, fontweight="bold")
        ax.tick_params(axis="y", labelsize=15)
        ax.grid(axis="y", alpha=0.35, linewidth=0.9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        span = ylim[1] - ylim[0]
        for bar, v in zip(bars, vals):
            v_disp = 0.0 if abs(float(v)) < 5e-3 else float(v)
            y_pos = max(v_disp, 0.0) + 0.022 * span
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                y_pos,
                fmt.format(v_disp),
                ha="center",
                va="bottom",
                fontsize=15,
                fontweight="bold",
                color="#11161d",
            )

    axes[1, 0].axhline(0.0, color="#c92a2a", linestyle="--", linewidth=1.8)
    plt.tight_layout(pad=2.0, h_pad=2.5, w_pad=2.0)
    plt.savefig(out_dir / "benchmark_comparison.png", dpi=220)
    plt.close(fig)


def run_benchmark(
    robot_name: str = "kinova_gen3",
    seeds: list[int] | None = None,
    control_dt: float = 0.02,
    quick: bool = False,
    out_dir: str = "results",
) -> pd.DataFrame:
    cfg = get_robot_config(robot_name)
    scenarios = build_scenarios(cfg)
    seed_list = seeds or ([0] if quick else [0, 1, 2])
    include_ablations = True
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for scen in scenarios:
        for seed in seed_list:
            dist_suite = build_disturbance_suite(seed=seed)
            if quick:
                dist_keys = ["nominal", "payload_1p5kg", "force_sinusoid", "comm_delay"]
            else:
                dist_keys = list(dist_suite.keys())

            for d_name in dist_keys:
                d_cfg = dist_suite[d_name]
                for ctrl_name, builder in make_controller_specs(include_ablations=include_ablations):
                    env = MujocoArmEnv(
                        cfg, obstacles=scen.obstacles, control_dt=control_dt, disturbance_cfg=d_cfg
                    )
                    planner = TrajOptPlanner(cfg, obstacles=scen.obstacles, control_dt=control_dt)
                    bridge = CollisionBridge(
                        cfg, obstacles=scen.obstacles, d_safe=0.035, d_check=0.18, max_pairs=6
                    )
                    ctrl = builder(planner, bridge, seed)
                    if isinstance(ctrl, OLCController):
                        res = ctrl.run(env, scen.q_start, scen.q_goal)
                    else:
                        res = ctrl.run(env, scen.q_start, scen.q_goal, collision_bridge=bridge)

                    m = compute_episode_metrics(
                        res, cfg, scenario=scen.name, disturbance=d_name, seed=seed, controller_label=ctrl_name
                    )
                    rows.append(m.to_dict())
                    print(
                        f"[{scen.name} | {d_name} | s={seed} | {ctrl_name}] "
                        f"ok={m.success} col={m.n_collisions} clr={m.min_clearance_m:.3f}m "
                        f"T_tot={m.total_task_time_s:.2f}s step={m.mean_step_ms:.1f}ms"
                    )

    df = pd.DataFrame(rows)
    df.to_csv(out_path / "results.csv", index=False)

    summary = summarize_results(df)
    summary.to_csv(out_path / "summary.csv", index=False)

    stats = {
        "olc_quad_swept_vs_pid": boschloo_comparison(df, "offline_pid", "olc_quad_swept"),
        "olc_quad_swept_vs_replan": boschloo_comparison(df, "trajopt_replan", "olc_quad_swept"),
        "olc_l1_swept_vs_pid": boschloo_comparison(df, "offline_pid", "olc_l1_swept"),
        "olc_l1_swept_vs_replan": boschloo_comparison(df, "trajopt_replan", "olc_l1_swept"),
    }
    (out_path / "boschloo_stats.json").write_text(json.dumps(stats, indent=2))
    save_plots(summary, out_path)
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run TrajOpt + OLC Manipulator Benchmark")
    parser.add_argument("--robot", default="kinova_gen3")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    run_benchmark(robot_name=args.robot, seeds=args.seeds, quick=args.quick, out_dir=args.out)
