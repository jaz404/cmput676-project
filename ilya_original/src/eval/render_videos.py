from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import subprocess
import numpy as np
import mujoco
from PIL import Image, ImageDraw, ImageFont

from src.config import RobotConfig, get_robot_config
from src.control import (
    ControllerResult,
    OLCConfig,
    OLCController,
    OfflinePidController,
    TrajOptReplanController,
)
from src.env import MujocoArmEnv
from src.env.disturbances import DisturbanceConfig, ObstacleSpec
from src.eval.scenarios import BenchmarkScenario, build_disturbance_suite, build_scenarios
from src.planning import CollisionBridge, TrajOptPlanner


_GEOM_TYPE_MAP = {
    "sphere": mujoco.mjtGeom.mjGEOM_SPHERE,
    "box": mujoco.mjtGeom.mjGEOM_BOX,
    "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
}


@dataclass
class ReplayTrace:
    label: str
    result: ControllerResult
    live_min_dist: np.ndarray
    live_in_collision: np.ndarray
    cum_collision_steps: np.ndarray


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
    robot_cfg: RobotConfig,
    obstacles: list[ObstacleSpec],
    ee_goal: np.ndarray,
) -> tuple[mujoco.MjModel, mujoco.MjData, dict[str, int]]:
    """Build a visual-only MuJoCo model with floor, studio lights, goal sphere, and obstacles."""
    spec = mujoco.MjSpec.from_file(str(robot_cfg.mjcf_path))

    # Studio lighting & offscreen buffer quality (soft, non-glaring)
    spec.visual.headlight.ambient = [0.42, 0.42, 0.44]
    spec.visual.headlight.diffuse = [0.38, 0.38, 0.40]
    spec.visual.headlight.specular = [0.10, 0.10, 0.10]
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 960

    # Soft gradient skybox and matte grid floor so white robot links stay crisp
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
        name="studio_key",
        pos=[1.8, -1.5, 2.8],
        dir=[-0.45, 0.35, -0.82],
        diffuse=[0.45, 0.45, 0.45],
        specular=[0.12, 0.12, 0.12],
    )
    spec.worldbody.add_light(
        name="studio_fill",
        pos=[-1.6, 1.8, 2.2],
        dir=[0.4, -0.45, -0.75],
        diffuse=[0.28, 0.30, 0.34],
        specular=[0.05, 0.05, 0.05],
    )

    # Infinite-looking matte grid floor + mounting pedestal (non-colliding)
    spec.worldbody.add_geom(
        name="render_floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[0.0, 0.0, 0.05],
        pos=[0.0, 0.0, 0.0],
        material="floor_mat",
        contype=0,
        conaffinity=0,
    )
    spec.worldbody.add_geom(
        name="render_pedestal",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.11, 0.006, 0.0],
        pos=[0.0, 0.0, 0.003],
        rgba=[0.22, 0.25, 0.30, 1.0],
        contype=0,
        conaffinity=0,
    )

    # Visual end-effector goal marker (non-colliding translucent green sphere)
    goal_body = spec.worldbody.add_body(
        name="visual_ee_goal",
        pos=list(ee_goal),
        mocap=True,
    )
    goal_body.add_geom(
        name="visual_ee_goal_geom",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[0.036, 0.0, 0.0],
        rgba=[0.10, 0.82, 0.38, 0.55],
        contype=0,
        conaffinity=0,
    )

    # Obstacles (mocap bodies matching simulation poses)
    for obs in obstacles:
        body = spec.worldbody.add_body(
            name=f"obs_{obs.name}",
            pos=list(obs.pos),
            quat=list(obs.quat),
            mocap=True,
        )
        size_arr = list(obs.size) + [0.0] * (3 - len(obs.size))
        rgba = (
            [0.92, 0.24, 0.18, 0.90]
            if obs.trajectory_fn is not None
            else [0.90, 0.42, 0.18, 0.88]
        )
        body.add_geom(
            name=f"obs_geom_{obs.name}",
            type=_GEOM_TYPE_MAP[obs.shape],
            size=size_arr[:3],
            rgba=rgba,
            contype=0,
            conaffinity=0,
        )

    model = spec.compile()
    data = mujoco.MjData(model)
    obs_mocap_ids = {}
    for obs in obstacles:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"obs_{obs.name}")
        obs_mocap_ids[obs.name] = int(model.body_mocapid[bid])

    return model, data, obs_mocap_ids


def _compute_ee_goal(robot_cfg: RobotConfig, q_goal: np.ndarray) -> np.ndarray:
    model = mujoco.MjModel.from_xml_path(str(robot_cfg.mjcf_path))
    data = mujoco.MjData(model)
    data.qpos[: robot_cfg.n_dof] = q_goal
    mujoco.mj_forward(model, data)
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, robot_cfg.mjcf_site)
    return data.site_xpos[site_id].copy()


def _rollout_and_annotate(
    label: str,
    ctrl_key: str,
    robot_cfg: RobotConfig,
    scen: BenchmarkScenario,
    dist_cfg: DisturbanceConfig,
    control_dt: float,
    seed: int,
) -> ReplayTrace:
    env = MujocoArmEnv(robot_cfg, obstacles=scen.obstacles, control_dt=control_dt, disturbance_cfg=dist_cfg)
    planner = TrajOptPlanner(robot_cfg, obstacles=scen.obstacles, control_dt=control_dt)
    bridge = CollisionBridge(robot_cfg, obstacles=scen.obstacles, d_safe=0.035, d_check=0.18, max_pairs=6)

    if ctrl_key == "offline_pid":
        res = OfflinePidController(planner).run(env, scen.q_start, scen.q_goal, collision_bridge=bridge)
    elif ctrl_key == "trajopt_replan":
        ctrl = TrajOptReplanController(
            planner, err_thresh=0.10, obs_move_thresh=0.05, min_replan_interval_steps=20
        )
        res = ctrl.run(env, scen.q_start, scen.q_goal, collision_bridge=bridge)
    elif ctrl_key == "olc_l1_swept":
        ctrl = OLCController(planner, bridge, OLCConfig(objective_mode="l1_hinge", swept_collision=True, seed=seed))
        res = ctrl.run(env, scen.q_start, scen.q_goal)
    elif ctrl_key == "olc_quad_swept":
        ctrl = OLCController(planner, bridge, OLCConfig(objective_mode="quadratic", swept_collision=True, seed=seed))
        res = ctrl.run(env, scen.q_start, scen.q_goal)
    else:
        raise ValueError(f"Unknown controller key '{ctrl_key}'")

    # Re-evaluate MuJoCo geometric clearance/contact frame-by-frame along the saved rollout
    # so live HUD overlays reflect exact per-step obstacle proximity & collision contact frames.
    k_len = len(res.q_traj)
    live_min_dist = np.zeros(k_len, dtype=float)
    live_in_collision = np.zeros(k_len, dtype=bool)
    cum_cols = np.zeros(k_len, dtype=int)

    env.reset(q0=scen.q_start)
    for k in range(k_len):
        t = k * control_dt
        for obs in scen.obstacles:
            pos, quat = obs.pose_at(t)
            mid = env._obs_mocap_ids[obs.name]
            env.data.mocap_pos[mid] = pos
            env.data.mocap_quat[mid] = quat
        env.data.qpos[: robot_cfg.n_dof] = res.q_traj[k]
        env.data.qvel[: robot_cfg.n_dof] = res.dq_traj[k]
        mujoco.mj_forward(env.model, env.data)
        d_min = env._min_mujoco_obstacle_dist()
        n_c = int(env._count_contacts())
        live_min_dist[k] = d_min
        live_in_collision[k] = n_c > 0
        cum_cols[k] = (cum_cols[k - 1] if k > 0 else 0) + (1 if n_c > 0 else 0)

    return ReplayTrace(
        label=label,
        result=res,
        live_min_dist=live_min_dist,
        live_in_collision=live_in_collision,
        cum_collision_steps=cum_cols,
    )


def _render_panel_frame(
    renderer: mujoco.Renderer,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cam: mujoco.MjvCamera,
    obs_mocap_ids: dict[str, int],
    obstacles: list[ObstacleSpec],
    q: np.ndarray,
    sim_t: float,
    ee_trail: np.ndarray | None = None,
) -> np.ndarray:
    n_dof = len(q)
    data.qpos[:n_dof] = q
    for obs in obstacles:
        pos, quat = obs.pose_at(sim_t)
        mid = obs_mocap_ids[obs.name]
        data.mocap_pos[mid] = pos
        data.mocap_quat[mid] = quat
    mujoco.mj_forward(model, data)
    renderer.update_scene(data, camera=cam)

    # Inject faint end-effector trail beads directly into the MuJoCo scene
    if ee_trail is not None and len(ee_trail) > 1:
        scene = renderer.scene
        stride = max(1, len(ee_trail) // 28)
        pts = ee_trail[::stride]
        for idx, pt in enumerate(pts):
            if scene.ngeom >= scene.maxgeom:
                break
            g = scene.geoms[scene.ngeom]
            alpha = 0.20 + 0.65 * (idx / max(1, len(pts) - 1))
            mujoco.mjv_initGeom(
                g,
                mujoco.mjtGeom.mjGEOM_SPHERE,
                np.array([0.007, 0.0, 0.0], dtype=float),
                np.asarray(pt, dtype=float),
                np.eye(3, dtype=float).ravel(),
                np.array([0.15, 0.55, 0.95, alpha], dtype=float),
            )
            scene.ngeom += 1

    return renderer.render().copy()


def _compose_composite_frame(
    panel_images: list[np.ndarray],
    traces: list[ReplayTrace],
    step_idx: int,
    control_dt: float,
    scen: BenchmarkScenario,
    dist_name: str,
    panel_w: int,
    panel_h: int,
) -> np.ndarray:
    top_banner_h = 62
    header_h = 54
    footer_h = 44
    gap = 6
    n_panels = len(panel_images)
    total_w = n_panels * panel_w + (n_panels - 1) * gap
    # Ensure even dimensions for H.264 yuv420p
    if total_w % 2 != 0:
        total_w += 1
    total_h = top_banner_h + header_h + panel_h + footer_h
    if total_h % 2 != 0:
        total_h += 1

    canvas = Image.new("RGB", (total_w, total_h), (18, 22, 28))
    draw = ImageDraw.Draw(canvas)
    f_title = _load_font(20, bold=True)
    f_sub = _load_font(14, bold=False)
    f_hdr = _load_font(17, bold=True)
    f_stat = _load_font(13, bold=False)
    f_badge = _load_font(13, bold=True)

    # Top banner
    draw.rectangle([0, 0, total_w, top_banner_h], fill=(24, 30, 40))
    title_text = f"Kinova Gen3 (7-DOF)  |  Scenario: {scen.name}  |  Disturbance: {dist_name}"
    sub_text = (
        f"{scen.description}    "
        "[Green sphere = EE goal  |  Blue trail = EE path  |  Red/Orange = obstacle]"
    )
    draw.text((16, 8), title_text, fill=(242, 246, 252), font=f_title)
    draw.text((16, 36), sub_text, fill=(175, 188, 208), font=f_sub)

    for i, (img_arr, tr) in enumerate(zip(panel_images, traces)):
        x0 = i * (panel_w + gap)
        y_hdr = top_banner_h
        y_img = y_hdr + header_h
        y_ftr = y_img + panel_h

        res = tr.result
        k_max = len(res.q_traj) - 1
        k_cur = min(step_idx, k_max)
        finished = step_idx >= k_max
        t_cur = k_cur * control_dt
        in_col_now = bool(tr.live_in_collision[k_cur])
        clr_now = float(tr.live_min_dist[k_cur])
        cols_so_far = int(tr.cum_collision_steps[k_cur])

        # Header background by controller role
        hdr_bg = (42, 52, 68)
        if "OLC" in tr.label:
            hdr_bg = (22, 82, 74)
        elif "Replan" in tr.label:
            hdr_bg = (52, 60, 82)
        draw.rectangle([x0, y_hdr, x0 + panel_w, y_hdr + header_h], fill=hdr_bg)
        draw.text((x0 + 12, y_hdr + 6), tr.label, fill=(255, 255, 255), font=f_hdr)

        stats_line = (
            f"t={t_cur:.2f}s  |  T_tot={res.total_task_time_s:.2f}s  |  "
            f"Clear={clr_now:+.3f}m  |  ColSteps={cols_so_far}"
        )
        draw.text((x0 + 12, y_hdr + 30), stats_line, fill=(215, 226, 240), font=f_stat)

        # Paste rendered frame
        canvas.paste(Image.fromarray(img_arr), (x0, y_img))

        # Red border flash when contact occurs at this exact timestep
        if in_col_now:
            for b in range(5):
                draw.rectangle(
                    [x0 + b, y_img + b, x0 + panel_w - 1 - b, y_img + panel_h - 1 - b],
                    outline=(240, 45, 45),
                )
            draw.rectangle([x0 + 10, y_img + 10, x0 + 130, y_img + 36], fill=(220, 35, 35))
            draw.text((x0 + 18, y_img + 15), "COLLISION!", fill=(255, 255, 255), font=f_badge)

        # Footer status bar
        draw.rectangle([x0, y_ftr, x0 + panel_w, y_ftr + footer_h], fill=(26, 32, 42))
        if not finished:
            badge_bg = (55, 110, 185)
            badge_txt = "EXECUTING"
        elif res.reached_goal and res.n_collisions == 0:
            badge_bg = (28, 150, 88)
            badge_txt = f"GOAL REACHED | 0 COL | T_tot={res.total_task_time_s:.2f}s"
        elif res.reached_goal:
            badge_bg = (195, 125, 25)
            badge_txt = f"GOAL W/ {res.n_collisions} COL | T_tot={res.total_task_time_s:.2f}s"
        else:
            badge_bg = (190, 48, 48)
            badge_txt = f"FAILED ({res.n_collisions} COL) | T_tot={res.total_task_time_s:.2f}s"

        draw.rectangle([x0 + 10, y_ftr + 8, x0 + panel_w - 10, y_ftr + footer_h - 8], fill=badge_bg)
        draw.text((x0 + 20, y_ftr + 14), badge_txt, fill=(255, 255, 255), font=f_badge)

        if res.n_replans > 0:
            rep_txt = f"Replans: {res.n_replans}"
            draw.text((x0 + panel_w - 98, y_hdr + 8), rep_txt, fill=(255, 215, 125), font=f_stat)

    return np.asarray(canvas, dtype=np.uint8)


def render_comparison_video(
    robot_cfg: RobotConfig,
    scen: BenchmarkScenario,
    dist_name: str,
    dist_cfg: DisturbanceConfig,
    out_dir: Path,
    control_dt: float = 0.02,
    seed: int = 0,
    max_video_sim_s: float = 10.0,
    panel_w: int = 500,
    panel_h: int = 420,
) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{scen.name}_{dist_name}"

    ctrl_defs = [
        ("Offline PID", "offline_pid"),
        ("TrajOpt Replan", "trajopt_replan"),
        ("OLC (L1 + Swept)", "olc_l1_swept"),
    ]
    traces = [
        _rollout_and_annotate(lbl, key, robot_cfg, scen, dist_cfg, control_dt, seed)
        for lbl, key in ctrl_defs
    ]

    ee_goal = _compute_ee_goal(robot_cfg, scen.q_goal)
    render_model, render_data, obs_mocap_ids = _build_render_model(
        robot_cfg, scen.obstacles, ee_goal
    )
    renderer = mujoco.Renderer(render_model, height=panel_h, width=panel_w)

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    if scen.name == "narrow_passage":
        cam.lookat[:] = [0.28, 0.0, 0.42]
        cam.distance = 1.55
        cam.azimuth = 128.0
        cam.elevation = -18.0
    else:
        cam.lookat[:] = [0.28, 0.0, 0.37]
        cam.distance = 1.46
        cam.azimuth = 130.0
        cam.elevation = -22.0

    # Real-time fps = 1/control_dt = 50 Hz; subsample every 2 steps for 25 fps clean playback,
    # or render every step at 50 fps? 25 fps (stride=2) renders 2x faster and looks crisp.
    step_stride = 2
    fps = int(round(1.0 / (control_dt * step_stride)))
    max_k_all = max(len(t.result.q_traj) for t in traces)
    max_k = min(max_k_all, int(round(max_video_sim_s / control_dt)))
    hold_frames = 25  # 1.0s freeze at the end so viewer can read final outcome

    step_indices = list(range(0, max_k, step_stride))
    if (max_k - 1) not in step_indices:
        step_indices.append(max_k - 1)
    frame_schedule = step_indices + [step_indices[-1]] * hold_frames

    # Render frames into memory-friendly ffmpeg pipe
    first_frame = None
    mid_frame = None
    mid_idx = len(step_indices) // 2

    mp4_path = out_dir / f"{stem}.mp4"
    gif_path = out_dir / f"{stem}.gif"
    keyframe_path = out_dir / f"{stem}_keyframe.png"

    # First produce frame 0 to inspect exact WxH for ffmpeg
    probe_panels = []
    for tr in traces:
        k_cur = min(frame_schedule[0], len(tr.result.q_traj) - 1)
        probe_panels.append(
            _render_panel_frame(
                renderer,
                render_model,
                render_data,
                cam,
                obs_mocap_ids,
                scen.obstacles,
                tr.result.q_traj[k_cur],
                k_cur * control_dt,
                tr.result.ee_traj[: k_cur + 1],
            )
        )
    probe = _compose_composite_frame(
        probe_panels, traces, frame_schedule[0], control_dt, scen, dist_name, panel_w, panel_h
    )
    frame_h, frame_w, _ = probe.shape

    ffmpeg_cmd = [
        "/usr/bin/ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{frame_w}x{frame_h}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-vcodec",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "20",
        "-preset",
        "medium",
        str(mp4_path),
    ]
    proc = subprocess.Popen(
        ffmpeg_cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None

    for f_i, step_k in enumerate(frame_schedule):
        if f_i == 0:
            composite = probe
        else:
            panels = []
            for tr in traces:
                k_cur = min(step_k, len(tr.result.q_traj) - 1)
                panels.append(
                    _render_panel_frame(
                        renderer,
                        render_model,
                        render_data,
                        cam,
                        obs_mocap_ids,
                        scen.obstacles,
                        tr.result.q_traj[k_cur],
                        k_cur * control_dt,
                        tr.result.ee_traj[: k_cur + 1],
                    )
                )
            composite = _compose_composite_frame(
                panels, traces, step_k, control_dt, scen, dist_name, panel_w, panel_h
            )
        proc.stdin.write(composite.tobytes())
        if f_i == mid_idx:
            mid_frame = composite.copy()
        first_frame = composite

    proc.stdin.close()
    stderr_out = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg failed (code {ret}): {stderr_out}")

    renderer.close()

    # Save mid-rollout keyframe PNG for quick visual inspection
    key_img = mid_frame if mid_frame is not None else first_frame
    assert key_img is not None
    Image.fromarray(key_img).save(keyframe_path)

    # Also build lightweight palette-optimized GIF for easy inline viewing
    subprocess.run(
        [
            "/usr/bin/ffmpeg",
            "-y",
            "-i",
            str(mp4_path),
            "-vf",
            "fps=12,scale=1080:-1:flags=lanczos,split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse",
            str(gif_path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    return {"mp4": mp4_path, "gif": gif_path, "keyframe": keyframe_path}


def render_paper_figure(
    robot_cfg: RobotConfig,
    scen: BenchmarkScenario,
    dist_name: str,
    dist_cfg: DisturbanceConfig,
    out_path: Path,
    times_s: tuple[float, ...] = (2.0, 5.0),
    control_dt: float = 0.02,
    seed: int = 0,
    panel_w: int = 580,
    panel_h: int = 440,
) -> Path:
    """Render a zoomed-in, minimal-text, large-label multi-time figure for the PDF report."""
    ctrl_defs = [
        ("Offline PID", "offline_pid"),
        ("TrajOpt Replan", "trajopt_replan"),
        ("OLC (Ours)", "olc_l1_swept"),
    ]
    traces = [
        _rollout_and_annotate(lbl, key, robot_cfg, scen, dist_cfg, control_dt, seed)
        for lbl, key in ctrl_defs
    ]

    ee_goal = _compute_ee_goal(robot_cfg, scen.q_goal)
    render_model, render_data, obs_mocap_ids = _build_render_model(
        robot_cfg, scen.obstacles, ee_goal
    )
    renderer = mujoco.Renderer(render_model, height=panel_h, width=panel_w)

    # Tight zoomed framing so arm, obstacle, and goal fill the panel clearly
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.24, -0.02, 0.34]
    cam.distance = 1.04
    cam.azimuth = 148.0
    cam.elevation = -24.0

    # Auto-pick row timestamps from actual collision frames if available:
    # Row 1 -> Offline PID active collision; Row 2 -> TrajOpt Replan active collision
    pid_cols = np.where(traces[0].live_in_collision)[0]
    rep_cols = np.where(traces[1].live_in_collision)[0]
    k_row1 = int(pid_cols[len(pid_cols) // 2]) if len(pid_cols) > 0 else int(round(times_s[0] / control_dt))
    k_row2 = int(rep_cols[-1]) if len(rep_cols) > 0 else int(round(times_s[-1] / control_dt))
    row_steps = (k_row1, k_row2)

    col_hdr_h = 68
    legend_h = 58
    row_gap = 10
    col_gap = 8
    n_cols = len(traces)
    n_rows = len(row_steps)

    total_w = n_cols * panel_w + (n_cols - 1) * col_gap
    total_h = col_hdr_h + n_rows * panel_h + (n_rows - 1) * row_gap + legend_h
    canvas = Image.new("RGB", (total_w, total_h), (20, 24, 30))
    draw = ImageDraw.Draw(canvas)

    f_col = _load_font(36, bold=True)
    f_badge = _load_font(28, bold=True)
    f_time = _load_font(26, bold=True)
    f_leg = _load_font(26, bold=True)

    hdr_colors = [(52, 62, 78), (58, 66, 92), (22, 92, 80)]
    for i, tr in enumerate(traces):
        x0 = i * (panel_w + col_gap)
        draw.rectangle([x0, 0, x0 + panel_w, col_hdr_h], fill=hdr_colors[i])
        bbox = draw.textbbox((0, 0), tr.label, font=f_col)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        draw.text((x0 + (panel_w - tw) // 2, (col_hdr_h - th) // 2 - 4), tr.label, fill=(255, 255, 255), font=f_col)

    for r_i, step_k in enumerate(row_steps):
        t_s = step_k * control_dt
        y_img = col_hdr_h + r_i * (panel_h + row_gap)
        for c_i, tr in enumerate(traces):
            x0 = c_i * (panel_w + col_gap)
            k_cur = min(step_k, len(tr.result.q_traj) - 1)
            img_arr = _render_panel_frame(
                renderer,
                render_model,
                render_data,
                cam,
                obs_mocap_ids,
                scen.obstacles,
                tr.result.q_traj[k_cur],
                k_cur * control_dt,
                tr.result.ee_traj[: k_cur + 1],
            )
            canvas.paste(Image.fromarray(img_arr), (x0, y_img))

            # Time tag only on the leftmost panel of each row to keep frames uncluttered
            if c_i == 0:
                t_txt = f"t = {t_s:.1f}s"
                tb = draw.textbbox((0, 0), t_txt, font=f_time)
                draw.rounded_rectangle(
                    [x0 + 12, y_img + panel_h - 52, x0 + 28 + (tb[2] - tb[0]), y_img + panel_h - 10],
                    radius=8,
                    fill=(20, 24, 32),
                )
                draw.text((x0 + 20, y_img + panel_h - 46), t_txt, fill=(245, 248, 252), font=f_time)

            in_col_now = bool(tr.live_in_collision[k_cur])
            ever_col = int(tr.cum_collision_steps[k_cur]) > 0
            done_goal = (k_cur == len(tr.result.q_traj) - 1) and tr.result.reached_goal and tr.result.n_collisions == 0

            if in_col_now:
                for b in range(8):
                    draw.rectangle(
                        [x0 + b, y_img + b, x0 + panel_w - 1 - b, y_img + panel_h - 1 - b],
                        outline=(235, 40, 40),
                    )
                lbl, bg = "COLLISION", (220, 32, 32)
            elif ever_col:
                for b in range(6):
                    draw.rectangle(
                        [x0 + b, y_img + b, x0 + panel_w - 1 - b, y_img + panel_h - 1 - b],
                        outline=(210, 105, 30),
                    )
                lbl, bg = "COLLIDED", (195, 88, 24)
            elif done_goal:
                for b in range(6):
                    draw.rectangle(
                        [x0 + b, y_img + b, x0 + panel_w - 1 - b, y_img + panel_h - 1 - b],
                        outline=(32, 175, 100),
                    )
                lbl, bg = "GOAL", (26, 155, 86)
            else:
                lbl, bg = "CLEAR", (36, 130, 92)

            lb = draw.textbbox((0, 0), lbl, font=f_badge)
            pw = (lb[2] - lb[0]) + 28
            draw.rounded_rectangle(
                [x0 + 14, y_img + 14, x0 + 14 + pw, y_img + 58],
                radius=8,
                fill=bg,
            )
            draw.text((x0 + 28, y_img + 20), lbl, fill=(255, 255, 255), font=f_badge)

    # Bottom clean legend bar
    y_leg = total_h - legend_h
    draw.rectangle([0, y_leg, total_w, total_h], fill=(24, 29, 38))
    legend_items = [
        ((30, 210, 98), "Goal"),
        ((235, 62, 46), "Moving Obstacle"),
        ((42, 145, 242), "Arm Tip Path"),
        ((220, 32, 32), "Red Border = Active Collision"),
    ]
    # Center legend strip horizontally
    widths = []
    for _, txt in legend_items:
        b = draw.textbbox((0, 0), txt, font=f_leg)
        widths.append(28 + 10 + (b[2] - b[0]))
    spacing = 48
    cur_x = (total_w - (sum(widths) + spacing * (len(legend_items) - 1))) // 2
    for (col_rgb, txt), item_w in zip(legend_items, widths):
        cy = y_leg + legend_h // 2
        draw.ellipse([cur_x, cy - 11, cur_x + 22, cy + 11], fill=col_rgb)
        draw.text((cur_x + 32, cy - 15), txt, fill=(240, 244, 250), font=f_leg)
        cur_x += item_w + spacing

    renderer.close()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Render side-by-side MuJoCo comparison videos")
    parser.add_argument("--robot", default="kinova_gen3")
    parser.add_argument("--out", default="results/videos")
    parser.add_argument(
        "--pairs",
        nargs="+",
        default=[
            "dynamic_sweeper:payload_1p5kg",
            "dynamic_sweeper:force_sinusoid",
            "centerline_pillar:payload_1p5kg",
        ],
        help="List of scenario:disturbance pairs to render",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--paper", action="store_true", help="Also render zoomed minimal-text paper figures")
    args = parser.parse_args()

    cfg = get_robot_config(args.robot)
    scen_map = {s.name: s for s in build_scenarios(cfg)}
    dist_map = build_disturbance_suite(seed=args.seed)
    out_dir = Path(args.out)

    for pair in args.pairs:
        s_name, d_name = pair.split(":", 1)
        if s_name not in scen_map or d_name not in dist_map:
            raise ValueError(f"Invalid pair '{pair}'.")
        if args.paper:
            fig_path = out_dir / f"{s_name}_{d_name}_paper.png"
            render_paper_figure(
                cfg,
                scen_map[s_name],
                d_name,
                dist_map[d_name],
                out_path=fig_path,
                seed=args.seed,
            )
            print(f"Rendered paper figure: {fig_path} ({fig_path.stat().st_size // 1024} KB)")
        else:
            paths = render_comparison_video(
                cfg,
                scen_map[s_name],
                d_name,
                dist_map[d_name],
                out_dir=out_dir,
                seed=args.seed,
            )
            print(
                f"Rendered {pair}: "
                f"mp4={paths['mp4']} ({paths['mp4'].stat().st_size // 1024} KB), "
                f"gif={paths['gif']} ({paths['gif'].stat().st_size // 1024} KB), "
                f"keyframe={paths['keyframe']}"
            )


if __name__ == "__main__":
    main()
