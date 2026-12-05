"""Track a TrajOpt joint trajectory with the MuJoCo Franka and report clearance."""
import argparse
from pathlib import Path
import numpy as np
import mujoco

import scenes

ap = argparse.ArgumentParser()
ap.add_argument("--scene", default="pillar", choices=list(scenes.SCENES))
args = ap.parse_args()

ROOT = Path(__file__).resolve().parent
traj = np.load(ROOT / f"traj_{args.scene}.npy")          # (N, 7) waypoints
m = mujoco.MjModel.from_xml_path(str(scenes.write_mjcf(args.scene)))
d = mujoco.MjData(m)
worst = (np.inf, None, None)

def min_clearance():
    global worst
    c = scenes.mujoco_clearance(m, d)
    worst = min(worst, c, key=lambda x: x[0])
    return c[0]

# Start exactly at the first waypoint
d.qpos[:7] = traj[0]; d.qpos[7:9] = 0.04
d.ctrl[:7] = traj[0]; d.ctrl[7] = 255
mujoco.mj_forward(m, d)

seg_time = 0.4                                            # seconds per waypoint segment
steps = int(seg_time / m.opt.timestep)
clear = []
for i in range(len(traj) - 1):
    for s in range(steps):
        a = (s + 1) / steps
        d.ctrl[:7] = (1 - a) * traj[i] + a * traj[i + 1]  # linear joint interpolation
        mujoco.mj_step(m, d)
        if s % 10 == 0:
            clear.append(min_clearance())
for _ in range(500):                                      # settle at goal
    mujoco.mj_step(m, d)

clear = np.array(clear)
print(f"min clearance along executed path: {clear.min():+.4f} m  (negative = collision)")
print(f"collision samples: {(clear < 0).sum()} / {len(clear)}")
print(f"closest pair: {worst[1]} <-> {worst[2]}")
print(f"final joint error: {np.abs(d.qpos[:7] - traj[-1]).max():.4f} rad")
