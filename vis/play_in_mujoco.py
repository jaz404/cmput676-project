"""Track a TrajOpt joint trajectory in MuJoCo (headless) and report clearance.

Usage:  uv run python vis/play_in_mujoco.py --robot gen3 --scene shelf
        uv run python vis/play_in_mujoco.py --robot panda --scene dynamic --planner both
In dynamic scenes the obstacles move on the same clock as the trajectory.
"""
import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # robots.py, scenes.py live in src/
import robots
import scenes


def obs_speed(args, spec):
    """Obstacle speed: --obs-speed, else whatever the replan was made with, else 1."""
    if args.obs_speed is not None:
        return args.obs_speed
    path = scenes.traj_path(args.scene, spec, "replan")
    return float(np.load(path)["obs_speed"]) if path.exists() else 1.0


def play(spec, scene, traj, speed):
    m = mujoco.MjModel.from_xml_path(str(scenes.write_mjcf(scene, spec)))
    d = mujoco.MjData(m)
    n = spec.dof
    scenes.set_mujoco_obstacles(m, d, scene, 0.0)
    scenes.set_mujoco_state(m, d, spec, traj[0])            # start exactly at the first waypoint

    steps = int(scenes.SEG_TIME / m.opt.timestep)
    clear, worst = [], (np.inf, None, None, 0.0)
    for k in range(steps * (len(traj) - 1) + 500):          # +500 steps to settle at the goal
        if k < steps * (len(traj) - 1):
            i, s = divmod(k, steps)
            a = (s + 1) / steps
            d.ctrl[:n] = (1 - a) * traj[i] + a * traj[i + 1]   # linear joint interpolation
        scenes.set_mujoco_obstacles(m, d, scene, d.time * speed)
        mujoco.mj_step(m, d)
        if k % 10 == 0:
            c = scenes.mujoco_clearance(m, d)
            if c[0] < worst[0]:
                worst = (*c, d.time)
            clear.append(c[0])
    clear = np.array(clear)
    return dict(min=clear.min(), hits=(clear < 0).sum(), n=len(clear), worst=worst,
                err=np.abs(d.qpos[:n] - traj[-1]).max())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", default="panda", choices=list(robots.ROBOTS))
    ap.add_argument("--scene", default="pillar", choices=list(scenes.SCENES))
    ap.add_argument("--planner", default="base", choices=[*scenes.PLANNERS, "both"])
    ap.add_argument("--obs-speed", type=float, default=None,
                    help="obstacle speed scale (default: the one the replan was made with)")
    args = ap.parse_args()

    spec = robots.get(args.robot)
    speed = obs_speed(args, spec)
    planners = scenes.PLANNERS if args.planner == "both" else [args.planner]
    dyn = f" | obs-speed {speed:g}" if scenes.is_dynamic(args.scene) else ""
    for pl in planners:
        r = play(spec, args.scene, scenes.load_traj(args.scene, spec, pl)[0], speed)
        _, link, ob, t = r["worst"]
        print(f"[{args.robot} | {args.scene} | {pl}{dyn}]")
        print(f"  min clearance along executed path: {r['min']:+.4f} m  (negative = collision)")
        print(f"  collision samples: {r['hits']} / {r['n']}")
        print(f"  closest pair: {link} <-> {ob}  at t={t:.2f}s")
        print(f"  final joint error: {r['err']:.4f} rad")
