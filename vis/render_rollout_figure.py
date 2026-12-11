"""Render a publication-ready 2x3 MuJoCo keyframe comparison figure.

Compares Offline PID, TrajOpt Replan, and OLC-L1 (Swept) side by side on a
selected (robot, scene, disturbance) rollout at two key timestamps.

Usage:
    MUJOCO_GL=egl python vis/render_rollout_figure.py \
        --robot panda --scene dynamic_hard --disturbance combined_hard \
        --out results/combined/rollout_comparison.png
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
import numpy as np
import mujoco
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import robots, scenes
from src.control import (
    ControllerResult,
    OLCConfig,
    OLCController,
    OfflinePidController,
    TrajOptReplanController,
)
from src.disturbances import ObstacleSpec, build_disturbance_suite
from src.env import MujocoArmEnv
from src.planning import CollisionBridge, TrajOptPlanner

_GEOM_TYPE_MAP = {
    "sphere": mujoco.mjtGeom.mjGEOM_SPHERE,
    "box": mujoco.mjtGeom.mjGEOM_BOX,
    "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
}


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    )
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _build_render_model(
    cfg: robots.Robot,
    obstacles: list[ObstacleSpec],
    ee_goal: np.ndarray,
) -> tuple[mujoco.MjModel, mujoco.MjData, dict[str, int]]:
    spec = mujoco.MjSpec.from_file(str(cfg.mjcf_path))
    spec.visual.headlight.ambient = [0.42, 0.42, 0.44]
    spec.visual.headlight.diffuse = [0.38, 0.38, 0.40]
    spec.visual.headlight.specular = [0.10, 0.10, 0.10]
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 960

    spec.add_texture(
        name="sky_grad",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.16, 0.20, 0.27],
        rgb2=[0.08, 0.10, 0.14],
        width=256,
        height=256,
    )
    spec.add_texture(
        name="floor_grid",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=[0.46, 0.49, 0.54],
        rgb2=[0.40, 0.43, 0.48],
        mark=mujoco.mjtMark.mjMARK_EDGE,
        markrgb=[0.55, 0.58, 0.63],
        width=512,
        height=512,
    )
    floor_mat = spec.add_material(
        name="floor_mat",
        texrepeat=[8.0, 8.0],
        texuniform=True,
        reflectance=0.05,
        specular=0.05,
        shininess=0.1,
    )
    floor_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "floor_grid"

    spec.worldbody.add_light(
        name="studio_key", pos=[1.8, -1.5, 2.8], dir=[-0.45, 0.35, -0.82],
        diffuse=[0.45, 0.45, 0.45], specular=[0.12, 0.12, 0.12],
    )
    spec.worldbody.add_light(
        name="studio_fill", pos=[-1.6, 1.8, 2.2], dir=[0.4, -0.45, -0.75],
        diffuse=[0.28, 0.30, 0.34], specular=[0.05, 0.05, 0.05],
    )
    spec.worldbody.add_geom(
        name="render_floor", type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[0.0, 0.0, 0.05], pos=[0.0, 0.0, 0.0],
        material="floor_mat", contype=0, conaffinity=0,
    )
    spec.worldbody.add_geom(
        name="goal_marker", type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[0.032, 0.0, 0.0], pos=list(ee_goal),
        rgba=[0.18, 0.85, 0.42, 0.65], contype=0, conaffinity=0,
    )

    for obs in obstacles:
        body = spec.worldbody.add_body(
            name=f"vis_{obs.name}", pos=list(obs.pos), quat=list(obs.quat), mocap=True
        )
        size_arr = list(obs.size) + [0.0] * (3 - len(obs.size))
        rgba = [0.95, 0.45, 0.12, 0.88] if obs.is_moving else [0.85, 0.22, 0.22, 0.85]
        body.add_geom(
            name=f"vis_geom_{obs.name}", type=_GEOM_TYPE_MAP[obs.shape],
            size=size_arr[:3], rgba=rgba, contype=0, conaffinity=0,
        )

    m = spec.compile()
    d = mujoco.MjData(m)
    mocap_ids = {}
    for obs in obstacles:
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"vis_{obs.name}")
        mocap_ids[obs.name] = int(m.body_mocapid[bid])
    return m, d, mocap_ids


def _render_panel(
    m: mujoco.MjModel,
    d: mujoco.MjData,
    mocap_ids: dict[str, int],
    cfg: robots.Robot,
    obstacles: list[ObstacleSpec],
    res: ControllerResult,
    step_idx: int,
    dt: float,
    title: str,
    width: int = 560,
    height: int = 420,
) -> Image.Image:
    idx = min(step_idx, len(res.q_traj) - 1)
    t = idx * dt

    mujoco.mj_resetData(m, d)
    d.qpos[: cfg.n_dof] = res.q_traj[idx]
    for j_i, j_v in cfg.mujoco_qpos.items():
        if j_i < len(d.qpos):
            d.qpos[j_i] = j_v
    for obs in obstacles:
        pos, quat = obs.pose_at(t)
        d.mocap_pos[mocap_ids[obs.name]] = pos
        d.mocap_quat[mocap_ids[obs.name]] = quat
    mujoco.mj_forward(m, d)

    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.36, 0.02, 0.40]
    cam.distance = 1.62
    cam.azimuth = 148.0
    cam.elevation = -22.0

    renderer = mujoco.Renderer(m, height=height, width=width)
    renderer.update_scene(d, camera=cam)

    # Overlay end-effector trajectory trail up to current step
    scn = renderer.scene
    trail_pts = res.ee_traj[: idx + 1 : 3]
    for p in trail_pts:
        if scn.ngeom >= scn.maxgeom:
            break
        color = [0.95, 0.20, 0.20, 0.90] if res.n_collisions > 0 else [0.20, 0.62, 0.98, 0.90]
        mujoco.mjv_initGeom(
            scn.geoms[scn.ngeom],
            mujoco.mjtGeom.mjGEOM_SPHERE,
            np.array([0.007, 0.0, 0.0]),
            p,
            np.eye(3).flatten(),
            np.array(color, dtype=np.float32),
        )
        scn.ngeom += 1

    rgb = renderer.render()
    renderer.close()

    img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(img, "RGBA")
    font_title = _load_font(20, bold=True)
    font_sub = _load_font(15, bold=False)

    # Top title banner
    draw.rectangle([(0, 0), (width, 38)], fill=(18, 22, 30, 210))
    draw.text((12, 8), title, fill=(245, 247, 250, 255), font=font_title)

    # Bottom status badge
    status = "COLLISION-FREE" if res.n_collisions == 0 else f"COLLISIONS: {res.n_collisions} steps"
    badge_bg = (30, 130, 76, 215) if res.n_collisions == 0 else (185, 45, 45, 215)
    info = f"{status}  |  min clr {res.min_clearance_m*100:+.1f} cm  |  T={res.total_task_time_s:.1f}s"
    draw.rectangle([(0, height - 32), (width, height)], fill=badge_bg)
    draw.text((12, height - 25), info, fill=(255, 255, 255, 255), font=font_sub)
    return img


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", default="panda", choices=list(robots.ROBOTS))
    ap.add_argument("--scene", default="dynamic_hard", choices=list(scenes.SCENES))
    ap.add_argument("--disturbance", default="combined_hard")
    ap.add_argument("--times", type=float, nargs=2, default=[2.2, 5.4])
    ap.add_argument("--out", default="results/combined/rollout_comparison.png")
    args = ap.parse_args()

    cfg = robots.get(args.robot)
    _, q0, qg = scenes.get(args.scene, cfg)
    obstacles = scenes.to_obstacle_specs(args.scene)
    dist_cfg = build_disturbance_suite(seed=0)[args.disturbance]
    dt = 0.02

    primary = "FreespacePipeline" if args.scene in ("shelf", "clutter") else "TrajOptPipeline"
    init_planner = TrajOptPlanner(cfg, obstacles=obstacles, control_dt=dt, pipeline=primary, safety_margin=0.03)
    shared_plan = init_planner.plan_to_joint_goal(q0, qg)

    runs: list[tuple[str, ControllerResult]] = []
    specs = [
        ("Offline PID", lambda p, b: OfflinePidController(p)),
        ("TrajOpt Replan", lambda p, b: TrajOptReplanController(p, lookahead_s=0.12, hold_during_replan=False)),
        ("OLC-L1 (Swept)", lambda p, b: OLCController(p, b, OLCConfig(objective_mode="l1_hinge", swept_collision=True, seed=0))),
    ]
    ee_goal = None
    for label, builder in specs:
        env = MujocoArmEnv(cfg, obstacles=obstacles, control_dt=dt, disturbance_cfg=dist_cfg)
        if ee_goal is None:
            ee_goal = env.ee_pos_for_q(qg)
        planner = TrajOptPlanner(cfg, obstacles=obstacles, control_dt=dt, pipeline=primary, safety_margin=0.03)
        bridge = CollisionBridge(cfg, obstacles=obstacles, d_safe=0.025, d_check=0.18, max_pairs=6)
        ctrl = builder(planner, bridge)
        if isinstance(ctrl, OLCController):
            res = ctrl.run(env, q0, qg, initial_plan=shared_plan)
        else:
            res = ctrl.run(env, q0, qg, collision_bridge=bridge, initial_plan=shared_plan)
        print(f"[{label}] ok={res.reached_goal} col={res.n_collisions} clr={res.min_clearance_m:+.3f}m T={res.total_task_time_s:.2f}s steps={len(res.q_traj)}")
        runs.append((label, res))

    m, d, mocap_ids = _build_render_model(cfg, obstacles, ee_goal)
    pw, ph = 560, 400
    pad = 10
    row_hdr = 34
    canvas_w = 3 * pw + 4 * pad
    canvas_h = 2 * (ph + row_hdr) + 3 * pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (245, 246, 248))
    draw = ImageDraw.Draw(canvas)
    font_row = _load_font(20, bold=True)

    for r_idx, t_sec in enumerate(args.times):
        y_top = pad + r_idx * (ph + row_hdr + pad)
        row_label = f"t = {t_sec:.1f} s  ({'Mid-Motion Obstacle Encounter' if r_idx == 0 else 'Late-Motion Goal Approach'})"
        draw.text((pad + 4, y_top + 4), row_label, fill=(25, 30, 40), font=font_row)
        step_idx = int(round(t_sec / dt))
        for c_idx, (label, res) in enumerate(runs):
            panel = _render_panel(m, d, mocap_ids, cfg, obstacles, res, step_idx, dt, label, width=pw, height=ph)
            x_left = pad + c_idx * (pw + pad)
            canvas.paste(panel, (x_left, y_top + row_hdr))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    print("Saved:", out_path)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
