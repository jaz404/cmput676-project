"""Watch the MuJoCo Franka execute the TrajOpt plan.

Run with:  uv run mjpython watch_trajopt.py --scene shelf
  - red   = obstacles
  - green dots = planned end-effector path (from TrajOpt waypoints)
  - blue trail = actual end-effector path in MuJoCo
Replays in a loop until you close the window. Space pauses (MuJoCo viewer default).
"""
import argparse
import time
from pathlib import Path
import numpy as np
import mujoco
import mujoco.viewer

import scenes

ap = argparse.ArgumentParser()
ap.add_argument("--scene", default="pillar", choices=list(scenes.SCENES))
args = ap.parse_args()

ROOT = Path(__file__).resolve().parent
traj = np.load(ROOT / f"traj_{args.scene}.npy")              # (N, 7)
m = mujoco.MjModel.from_xml_path(str(scenes.write_mjcf(args.scene)))
d = mujoco.MjData(m)
hand = m.body("hand").id

SEG_TIME = 0.4                                              # s per waypoint segment
DENSE = 20                                                  # planned-path dots per segment

# Planned EE path: FK on a dense interpolation of the waypoints
fk = mujoco.MjData(m)
planned = []
for i in range(len(traj) - 1):
    for a in np.linspace(0, 1, DENSE, endpoint=False):
        fk.qpos[:7] = (1 - a) * traj[i] + a * traj[i + 1]
        mujoco.mj_kinematics(m, fk)
        planned.append(fk.xpos[hand].copy())
planned = np.array(planned)

def add_sphere(scn, pos, radius, rgba):
    if scn.ngeom >= scn.maxgeom:
        return
    mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                        np.array([radius, 0, 0]), pos, np.eye(3).flatten(), np.array(rgba, dtype=np.float32))
    scn.ngeom += 1

def reset():
    mujoco.mj_resetData(m, d)
    d.qpos[:7] = traj[0]; d.qpos[7:9] = 0.04
    d.ctrl[:7] = traj[0]; d.ctrl[7] = 255
    mujoco.mj_forward(m, d)

steps_per_seg = int(SEG_TIME / m.opt.timestep)
total_steps = steps_per_seg * (len(traj) - 1)

with mujoco.viewer.launch_passive(m, d) as v:
    v.cam.lookat[:] = [0.4, 0.0, 0.4]; v.cam.distance = 1.8; v.cam.azimuth = 140; v.cam.elevation = -25
    while v.is_running():
        reset()
        trail = []
        for k in range(total_steps + 500):                    # +500 steps to settle at goal
            t0 = time.perf_counter()
            if k < total_steps:
                i, s = divmod(k, steps_per_seg)
                a = (s + 1) / steps_per_seg
                d.ctrl[:7] = (1 - a) * traj[i] + a * traj[i + 1]
            mujoco.mj_step(m, d)
            if k % 10 == 0:
                trail.append(d.xpos[hand].copy())

            if k % 8 == 0:                                    # ~60 fps redraw
                with v.lock():
                    v.user_scn.ngeom = 0
                    for p in planned:
                        add_sphere(v.user_scn, p, 0.006, [0.1, 0.9, 0.1, 0.8])
                    for p in trail:
                        add_sphere(v.user_scn, p, 0.008, [0.2, 0.4, 1.0, 0.9])
                v.sync()
            if not v.is_running():
                break
            dt = m.opt.timestep - (time.perf_counter() - t0)  # real time
            if dt > 0:
                time.sleep(dt)
        time.sleep(1.0)                                       # pause before replay
