"""Watch the robot execute a TrajOpt plan in the MuJoCo viewer.

Run with:  uv run python vis/watch_trajopt.py --robot gen3 --scene shelf
           uv run python vis/watch_trajopt.py --robot panda --scene dynamic --planner both
(on macOS it relaunches itself under `mjpython`, which the viewer requires)
  --planner base | replan | both   (both = two arms side by side in one window, same clock;
                                    base on the left, replan on the right, seen from the front)
  - red    = static obstacles, orange = moving obstacles
  - green dots  = planned end-effector path (replan: the waypoints it actually committed to)
  - yellow dots = replan only: the plan made at the current waypoint
  - blue trail  = actual end-effector path in MuJoCo (turns red while the arm is in collision)
Replays in a loop until you close the window. Space pauses (MuJoCo viewer default).
"""
import argparse
import os
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

if sys.platform == "darwin" and not isinstance(getattr(mujoco.viewer, "_MJPYTHON", None),
                                               getattr(mujoco.viewer, "_MjPythonBase", ())):
    mjpython = Path(sys.executable).parent / "mjpython"
    os.execv(mjpython, [str(mjpython), *sys.argv])

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # robots.py, scenes.py live in src/
import robots
import scenes
from play_in_mujoco import obs_speed

ap = argparse.ArgumentParser()
ap.add_argument("--robot", default="panda", choices=list(robots.ROBOTS))
ap.add_argument("--scene", default="pillar", choices=list(scenes.SCENES))
ap.add_argument("--planner", default="base", choices=[*scenes.PLANNERS, "both"])
ap.add_argument("--obs-speed", type=float, default=None,
                help="obstacle speed scale (default: the one the replan was made with)")
args = ap.parse_args()

spec = robots.get(args.robot)
speed = obs_speed(args, spec)
planners = list(scenes.PLANNERS) if args.planner == "both" else [args.planner]
prefixes = [f"{p}/" for p in planners] if len(planners) > 1 else [""]
m, offsets = scenes.compose_mjcf(args.scene, spec, prefixes)
d = mujoco.MjData(m)
n = spec.dof
SEG_TIME = scenes.SEG_TIME
DENSE = 20                                                  # planned-path dots per segment


class Arm:
    """One copy of the robot in the (possibly multi-robot) model, playing one planner's trajectory."""

    def __init__(self, planner, prefix):
        self.planner, self.prefix = planner, prefix
        self.traj, self.plans = scenes.load_traj(args.scene, spec, planner)
        o = offsets[prefix]
        self.q0, self.c0 = o["qpos"], o["ctrl"]
        self.hand = m.body(prefix + spec.ee_body).id
        self.planned = self.ee_path(self.traj)
        self.plan_paths = [self.ee_path(p) for p in self.plans] if self.plans else None

    def ee_path(self, traj):
        """EE positions along a dense linear interpolation of joint waypoints (FK in this copy's frame)."""
        fk = mujoco.MjData(m)
        pts = []
        for i in range(len(traj) - 1):
            for a in np.linspace(0, 1, DENSE, endpoint=False):
                fk.qpos[self.q0:self.q0 + n] = (1 - a) * traj[i] + a * traj[i + 1]
                mujoco.mj_kinematics(m, fk)
                pts.append(fk.xpos[self.hand].copy())
        fk.qpos[self.q0:self.q0 + n] = traj[-1]
        mujoco.mj_kinematics(m, fk)
        return np.array(pts + [fk.xpos[self.hand].copy()])

    def reset(self):
        scenes.set_mujoco_state(m, d, spec, self.traj[0], self.q0, self.c0, forward=False)
        self.trail, self.min_clear = [], np.inf

    def control(self, k, steps_per_seg):
        if k < steps_per_seg * (len(self.traj) - 1):
            i, s = divmod(k, steps_per_seg)
            a = (s + 1) / steps_per_seg
            d.ctrl[self.c0:self.c0 + n] = (1 - a) * self.traj[i] + a * self.traj[i + 1]
        else:
            d.ctrl[self.c0:self.c0 + n] = self.traj[-1]

    def record(self):
        c = scenes.mujoco_clearance(m, d, self.prefix)[0]
        self.min_clear = min(self.min_clear, c)
        self.trail.append((d.xpos[self.hand].copy(), c < 0))

    def draw(self, scn, k, steps_per_seg):
        for p in self.planned:
            add_sphere(scn, p, 0.006, [0.1, 0.9, 0.1, 0.8])
        if self.plan_paths and k < steps_per_seg * len(self.plan_paths):
            for p in self.plan_paths[k // steps_per_seg]:
                add_sphere(scn, p, 0.005, [1.0, 0.85, 0.1, 0.9])
        for p, hit in self.trail:
            add_sphere(scn, p, 0.008, [1.0, 0.1, 0.1, 1.0] if hit else [0.2, 0.4, 1.0, 0.9])
        if len(arms) > 1:   # label above each copy
            add_label(scn, offsets[self.prefix]["origin"] + [0.4, 0, 1.1],
                      f"{self.planner}   min clearance {self.min_clear:+.3f} m")


def add_sphere(scn, pos, radius, rgba):
    if scn.ngeom >= scn.maxgeom:
        return
    mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                        np.array([radius, 0, 0]), pos, np.eye(3).flatten(), np.array(rgba, dtype=np.float32))
    scn.ngeom += 1


def add_label(scn, pos, text):
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_LABEL, np.zeros(3), np.array(pos, float),
                        np.eye(3).flatten(), np.array([1, 1, 1, 1], dtype=np.float32))
    g.label = text
    scn.ngeom += 1


def set_obstacles(t):
    for pre in prefixes:
        scenes.set_mujoco_obstacles(m, d, args.scene, t * speed, pre, offsets[pre]["origin"])


arms = [Arm(p, pre) for p, pre in zip(planners, prefixes)]
steps_per_seg = int(SEG_TIME / m.opt.timestep)
total_steps = steps_per_seg * (max(len(a.traj) for a in arms) - 1)
if scenes.is_dynamic(args.scene):
    print(f"obstacle speed x{speed:g}")

with mujoco.viewer.launch_passive(m, d) as v:
    v.cam.lookat[:] = [0.4, 0.0, 0.4]; v.cam.distance = 1.8 + 1.2 * (len(arms) - 1)
    v.cam.azimuth = 180 if len(arms) > 1 else 140; v.cam.elevation = -25
    while v.is_running():
        mujoco.mj_resetData(m, d)
        for a in arms:
            a.reset()
        set_obstacles(0.0)
        mujoco.mj_forward(m, d)
        for k in range(total_steps + 500):                    # +500 steps to settle at goal
            t0 = time.perf_counter()
            for a in arms:
                a.control(k, steps_per_seg)
            set_obstacles(d.time)
            mujoco.mj_step(m, d)
            if k % 10 == 0:
                for a in arms:
                    a.record()

            if k % 8 == 0:                                    # ~60 fps redraw
                with v.lock():
                    v.user_scn.ngeom = 0
                    for a in arms:
                        a.draw(v.user_scn, k, steps_per_seg)
                v.sync()
            if not v.is_running():
                break
            dt = m.opt.timestep - (time.perf_counter() - t0)  # real time
            if dt > 0:
                time.sleep(dt)
        if v.is_running():
            print("  ".join(f"{a.planner}: min clearance {a.min_clear:+.3f} m" for a in arms))
        time.sleep(1.0)                                       # pause before replay
