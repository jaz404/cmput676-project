"""Unified benchmark runner for Offline PID, TrajOpt Replan, and OLC variants.

Supports both Franka Panda and Kinova Gen3 across all scenes in `src/scenes.py`
and all disturbance regimes in `src/disturbances.py`.

Usage:
    python -m src.eval.run_benchmark --robot gen3 --quick
    python -m src.eval.run_benchmark --robot panda --scenes pillar shelf dynamic --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src import robots, scenes
from src.control import (
    OLCConfig,
    OLCController,
    OfflinePidController,
    TrajOptReplanController,
)
from src.disturbances import build_disturbance_suite
from src.env import MujocoArmEnv
from src.eval.metrics import boschloo_comparison, compute_episode_metrics, summarize_results
from src.planning import CollisionBridge, TrajOptPlanner


def make_controller_specs(include_ablations: bool = True, replan_lookahead_s: float = 0.12):
    specs = [
        ("offline_pid", lambda p, b, s: OfflinePidController(p)),
        (
            "trajopt_replan",
            lambda p, b, s: TrajOptReplanController(
                p,
                lookahead_s=replan_lookahead_s,
                hold_during_replan=False,
            ),
        ),
        (
            "olc_l1_swept",
            lambda p, b, s: OLCController(
                p, b, OLCConfig(objective_mode="l1_hinge", swept_collision=True, seed=s)
            ),
        ),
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
                "olc_l1_discrete",
                lambda p, b, s: OLCController(
                    p, b, OLCConfig(objective_mode="l1_hinge", swept_collision=False, seed=s)
                ),
            ),
            (
                "olc_quad_discrete",
                lambda p, b, s: OLCController(
                    p, b, OLCConfig(objective_mode="quadratic", swept_collision=False, seed=s)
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
    ordered = (
        summary_df.set_index("controller")
        .reindex([c for c in order if c in set(summary_df["controller"])])
        .reset_index()
    )

    ctrls = ordered["controller"].tolist()
    xlabels = [label_map.get(c, c) for c in ctrls]
    x = list(range(len(ctrls)))

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.8))
    max_time = max(10.0, float(ordered["mean_total_task_time_s"].max()) * 1.2)
    max_clr = max(4.5, float(ordered["mean_min_clearance_m"].max()) * 100.0 * 1.25)
    min_clr = min(-0.5, float(ordered["mean_min_clearance_m"].min()) * 100.0 * 1.25)
    panels = [
        (axes[0, 0], ordered["success_rate"] * 100.0, "Task Success Rate (%)", "#2a9d8f", (0, 108), "{:.1f}%"),
        (axes[0, 1], ordered["collision_rate"] * 100.0, "Collision Rate (%)", "#e76f51", (0, 108), "{:.1f}%"),
        (axes[1, 0], ordered["mean_min_clearance_m"] * 100.0, "Mean Min Clearance (cm)", "#264653", (min_clr, max_clr), "{:.2f}"),
        (axes[1, 1], ordered["mean_total_task_time_s"], "Total Completion Time (s)", "#d49b27", (0, max_time), "{:.1f}s"),
    ]

    for ax, vals, title, color, ylim, fmt in panels:
        bar_colors = [
            "#1b7868" if (c == "olc_l1_swept" and "Success" in title) else color
            for c in ctrls
        ]
        bars = ax.bar(x, vals, color=bar_colors, edgecolor="#1d242e", linewidth=1.3, width=0.64)
        for idx, c in enumerate(ctrls):
            if c == "olc_l1_swept":
                bars[idx].set_linewidth(2.4)
        ax.set_title(title, fontsize=18, fontweight="bold", pad=10)
        ax.set_ylim(*ylim)
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=13, fontweight="bold")
        ax.tick_params(axis="y", labelsize=12)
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
                fontsize=12,
                fontweight="bold",
                color="#11161d",
            )

    axes[1, 0].axhline(0.0, color="#c92a2a", linestyle="--", linewidth=1.5)
    plt.tight_layout(pad=2.0, h_pad=2.2, w_pad=2.0)
    plt.savefig(out_dir / "benchmark_comparison.png", dpi=200)
    plt.close(fig)


def run_benchmark(
    robot_name: str = "gen3",
    scene_names: list[str] | None = None,
    dist_names: list[str] | None = None,
    seeds: list[int] | None = None,
    control_dt: float = 0.02,
    safety_margin: float = 0.03,
    obs_speed: float = 1.0,
    include_ablations: bool = True,
    quick: bool = False,
    out_dir: str = "results",
) -> pd.DataFrame:
    cfg = robots.get(robot_name)
    chosen_scenes = scene_names or (["pillar", "dynamic"] if quick else list(scenes.SCENES.keys()))
    seed_list = seeds or ([0] if quick else [0, 1, 2])
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for sname in chosen_scenes:
        _, q_start, q_goal = scenes.get(sname, cfg)
        obstacles = scenes.to_obstacle_specs(sname, obs_speed=obs_speed)
        # Complex static scenes benefit from OMPL seeding as the primary pipeline
        primary_pipeline = "FreespacePipeline" if sname in ("shelf", "clutter") else "TrajOptPipeline"

        # Compute one shared nominal initial plan per (scene, seed) so every controller
        # starts from the exact same TrajOpt trajectory
        init_planner = TrajOptPlanner(
            cfg,
            obstacles=obstacles,
            control_dt=control_dt,
            pipeline=primary_pipeline,
            safety_margin=safety_margin,
        )
        shared_plan = init_planner.plan_to_joint_goal(q_start, q_goal)
        print(
            f"=== [{cfg.name} | {sname}] nominal plan: ok={shared_plan.successful} "
            f"pipe={shared_plan.pipeline_used} steps={len(shared_plan.qs)} "
            f"t_plan={shared_plan.plan_time_s:.2f}s ==="
        )

        for seed in seed_list:
            dist_suite = build_disturbance_suite(seed=seed)
            if dist_names is not None:
                chosen_dists = dist_names
            elif quick:
                chosen_dists = ["nominal", "payload_1p5kg", "force_sinusoid", "comm_delay"]
            else:
                chosen_dists = list(dist_suite.keys())

            for d_name in chosen_dists:
                d_cfg = dist_suite[d_name]
                for ctrl_name, builder in make_controller_specs(include_ablations=include_ablations):
                    env = MujocoArmEnv(
                        cfg, obstacles=obstacles, control_dt=control_dt, disturbance_cfg=d_cfg
                    )
                    planner = TrajOptPlanner(
                        cfg,
                        obstacles=obstacles,
                        control_dt=control_dt,
                        pipeline=primary_pipeline,
                        safety_margin=safety_margin,
                    )
                    bridge = CollisionBridge(
                        cfg, obstacles=obstacles, d_safe=min(safety_margin, 0.025), d_check=0.18, max_pairs=6
                    )
                    ctrl = builder(planner, bridge, seed)
                    if isinstance(ctrl, OLCController):
                        res = ctrl.run(env, q_start, q_goal, initial_plan=shared_plan)
                    else:
                        res = ctrl.run(env, q_start, q_goal, collision_bridge=bridge, initial_plan=shared_plan)

                    m = compute_episode_metrics(
                        res, cfg, scenario=sname, disturbance=d_name, seed=seed, controller_label=ctrl_name
                    )
                    rows.append(m.to_dict())
                    print(
                        f"[{cfg.name} | {sname} | {d_name} | s={seed} | {ctrl_name}] "
                        f"ok={m.success} col={m.n_collisions} clr={m.min_clearance_m:+.3f}m "
                        f"T_tot={m.total_task_time_s:.2f}s step={m.mean_step_ms:.1f}ms replans={m.n_replans}"
                    )

    df = pd.DataFrame(rows)
    df.to_csv(out_path / "results.csv", index=False)

    summary = summarize_results(df)
    summary.to_csv(out_path / "summary.csv", index=False)

    stats = {
        "olc_l1_swept_vs_pid": boschloo_comparison(df, "offline_pid", "olc_l1_swept"),
        "olc_l1_swept_vs_replan": boschloo_comparison(df, "trajopt_replan", "olc_l1_swept"),
        "olc_quad_swept_vs_pid": boschloo_comparison(df, "offline_pid", "olc_quad_swept"),
        "olc_quad_swept_vs_replan": boschloo_comparison(df, "trajopt_replan", "olc_quad_swept"),
    }
    (out_path / "boschloo_stats.json").write_text(json.dumps(stats, indent=2))
    save_plots(summary, out_path)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run TrajOpt + OLC Manipulator Benchmark")
    ap.add_argument("--robot", default="gen3", choices=list(robots.ROBOTS))
    ap.add_argument("--scenes", nargs="+", default=None, choices=list(scenes.SCENES))
    ap.add_argument("--disturbances", nargs="+", default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--dt", type=float, default=0.02, help="Control timestep (s)")
    ap.add_argument("--margin", type=float, default=0.03, help="Hard collision safety margin (m)")
    ap.add_argument("--obs-speed", type=float, default=1.0, help="Moving obstacle speed scale")
    ap.add_argument("--no-ablations", action="store_true", help="Skip discrete OLC ablations")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    run_benchmark(
        robot_name=args.robot,
        scene_names=args.scenes,
        dist_names=args.disturbances,
        seeds=args.seeds,
        control_dt=args.dt,
        safety_margin=args.margin,
        obs_speed=args.obs_speed,
        include_ablations=not args.no_ablations,
        quick=args.quick,
        out_dir=args.out,
    )
    sys.stdout.flush()
    os._exit(0)
