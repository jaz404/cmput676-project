"""Single source of truth for obstacle scenes.

Each scene = obstacles + start/goal joint configs. The same definition builds
the MuJoCo MJCF (for sim/metrics) and the Tesseract obstacles (for TrajOpt),
so the two can never drift apart.

Obstacle tuple: (name, kind, size, pos)
  sphere   size = (radius,)
  box      size = (half_x, half_y, half_z)      # MuJoCo convention: HALF sizes
  cylinder size = (radius, half_length)          # axis along z
"""
from pathlib import Path
import numpy as np

SCENES = {
    # Easy: sphere + pillar directly between start and goal
    "pillar": dict(
        obstacles=[
            ("sphere", "sphere", (0.08,), (0.5, 0.0, 0.5)),
            ("pillar", "box", (0.05, 0.05, 0.15), (0.5, 0.0, 0.15)),
        ],
        start=[-0.8, 0.3, 0.0, -1.8, 0.0, 2.1, 0.785],
        goal=[0.8, 0.3, 0.0, -1.8, 0.0, 2.1, 0.785],
    ),
    # Medium: pick from a low bin on the right, place into the middle slot of a shelf
    "shelf": dict(
        obstacles=[
            # shelf (x 0.55..0.90, y -0.30..0.30)
            ("shelf_back",   "box", (0.01, 0.30, 0.45), (0.90, 0.00, 0.45)),
            ("shelf_left",   "box", (0.175, 0.01, 0.45), (0.725, 0.30, 0.45)),
            ("shelf_right",  "box", (0.175, 0.01, 0.45), (0.725, -0.30, 0.45)),
            ("shelf_low",    "box", (0.175, 0.30, 0.01), (0.725, 0.00, 0.22)),
            ("shelf_high",   "box", (0.175, 0.30, 0.01), (0.725, 0.00, 0.68)),
            ("shelf_top",    "box", (0.175, 0.30, 0.01), (0.725, 0.00, 0.90)),
            # bin walls around the start pose (centre ~ (0.22, -0.56))
            ("bin_front",    "box", (0.01, 0.15, 0.06), (0.40, -0.56, 0.06)),
            ("bin_side",     "box", (0.15, 0.01, 0.06), (0.25, -0.75, 0.06)),
            # pole between bin and shelf
            ("pole",         "cylinder", (0.03, 0.40), (0.45, -0.30, 0.40)),
        ],
        start=[-1.2, 0.6, 0.0, -2.0, 0.0, 2.6, 0.785],
        goal=[0.0, 0.5, 0.0, -1.5, 0.0, 2.0, 0.785],
    ),
    # Hard: sweep across the front through a field of spheres and cylinders
    "clutter": dict(
        obstacles=[
            ("c1", "cylinder", (0.04, 0.35), (0.45, -0.25, 0.35)),
            ("c2", "cylinder", (0.04, 0.35), (0.45, 0.25, 0.35)),
            ("s1", "sphere", (0.07,), (0.55, 0.0, 0.40)),
            ("s2", "sphere", (0.06,), (0.35, 0.05, 0.62)),
            ("s3", "sphere", (0.06,), (0.30, -0.15, 0.30)),
            ("s4", "sphere", (0.05,), (0.38, 0.40, 0.45)),
            ("table", "box", (0.30, 0.60, 0.01), (0.55, 0.0, 0.0)),
        ],
        start=[-1.2, 0.6, 0.0, -2.0, 0.0, 2.6, 0.785],
        goal=[1.2, 0.6, 0.0, -2.0, 0.0, 2.6, 0.785],
    ),
}

MODELS = Path(__file__).resolve().parent / "models"


def get(name):
    s = SCENES[name]
    return s["obstacles"], np.array(s["start"]), np.array(s["goal"])


def write_mjcf(name):
    """Write models/franka/scene_<name>.xml and return its path."""
    obstacles, _, _ = get(name)
    geoms = []
    for oname, kind, size, pos in obstacles:
        geoms.append(
            f'      <geom name="obs_{oname}" type="{kind}" size="{" ".join(map(str, size))}" '
            f'pos="{" ".join(map(str, pos))}" contype="0" conaffinity="0" rgba="1 0.2 0.2 0.5"/>'
        )
    path = MODELS / "franka" / f"scene_{name}.xml"
    path.write_text(
        f'<mujoco model="{name}">\n  <include file="scene.xml"/>\n  <worldbody>\n'
        f'    <body name="obstacles">\n' + "\n".join(geoms) + "\n    </body>\n  </worldbody>\n</mujoco>\n"
    )
    return path


def add_to_tesseract(robot, name):
    """Add the scene's obstacles to a tesseract_robotics Robot."""
    from tesseract_robotics.planning import Pose, box, sphere, cylinder, create_obstacle
    obstacles, _, _ = get(name)
    for oname, kind, size, pos in obstacles:
        if kind == "sphere":
            geom = sphere(size[0])
        elif kind == "box":                       # Tesseract boxes use FULL sizes
            geom = box(*(2 * s for s in size))
        elif kind == "cylinder":                  # Tesseract cylinders use FULL length
            geom = cylinder(size[0], 2 * size[1])
        else:
            raise ValueError(kind)
        create_obstacle(robot, f"obs_{oname}", geom, Pose.from_xyz(*pos), parent_link="panda_link0")


def mujoco_clearance(m, d):
    """Min signed distance between Franka collision geoms and obstacles (+ which pair)."""
    import mujoco
    arm = {m.body(f"link{i}").id for i in range(1, 8)} | {m.body(n).id for n in ("hand", "left_finger", "right_finger")}
    robot_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] in arm and m.geom_contype[g] != 0]
    obs = [g for g in range(m.ngeom) if (m.geom(g).name or "").startswith("obs_")]
    fromto = np.zeros(6)
    best = (np.inf, None, None)
    for o in obs:
        for g in robot_geoms:
            dist = mujoco.mj_geomDistance(m, d, g, o, 1.0, fromto)
            if dist < best[0]:
                best = (dist, m.body(m.geom_bodyid[g]).name, m.geom(o).name)
    return best


if __name__ == "__main__":
    # Sanity-check every scene: start/goal must be collision-free in MuJoCo
    import mujoco
    for name in SCENES:
        m = mujoco.MjModel.from_xml_path(str(write_mjcf(name)))
        d = mujoco.MjData(m)
        _, start, goal = get(name)
        for label, q in (("start", start), ("goal", goal)):
            d.qpos[:7] = q; d.qpos[7:9] = 0.04
            mujoco.mj_forward(m, d)
            dist, link, ob = mujoco_clearance(m, d)
            flag = "OK " if dist > 0.02 else "BAD"
            print(f"[{flag}] {name:8s} {label:5s} clearance {dist:+.3f} m  ({link} <-> {ob})")
