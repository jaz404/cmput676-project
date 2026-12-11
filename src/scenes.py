"""Single source of truth for obstacle scenes.

Each scene = obstacles (shared by all robots) + a start/goal joint config per
robot. The same definition builds the MuJoCo MJCF (for sim/metrics) and the
Tesseract obstacles (for TrajOpt), so the two can never drift apart. Obstacle
positions are in the robot base frame (= MuJoCo world origin).

Obstacle tuple: (name, kind, size, pos[, motion])
  sphere   size = (radius,)
  box      size = (half_x, half_y, half_z)      # MuJoCo convention: HALF sizes
  cylinder size = (radius, half_length)          # axis along z
  motion   optional dict making the obstacle move (a "dynamic" scene):
           pos(t) = pos + amp * sin(2*pi*t/period + phase) + vel * t
           keys: amp (xyz, m), period (s), phase (rad), vel (xyz, m/s); all optional.
           t = seconds since the start of execution; the trajectory plays at
           SEG_TIME seconds per waypoint segment, so planner and sim share one clock.
"""
from pathlib import Path

import numpy as np

TRAJ_DIR = Path(__file__).resolve().parents[1] / "trajectories"
SEG_TIME = 0.4          # seconds per waypoint segment when a trajectory is executed

_PILLAR_CONFIGS = {   # robot -> (start, goal); gen3 solved by IK to match the panda TCP poses
    "panda": ([-0.8, 0.3, 0.0, -1.8, 0.0, 2.1, 0.785],
              [0.8, 0.3, 0.0, -1.8, 0.0, 2.1, 0.785]),
    "gen3": ([0.785, 0.916, 3.184, -0.965, -0.035, -1.261, 0.022],
             [-0.832, 0.915, 3.226, -0.966, -0.07, -1.262, 0.041]),
}

SCENES = {
    # Easy: sphere + pillar directly between start and goal
    "pillar": dict(
        obstacles=[
            ("sphere", "sphere", (0.08,), (0.5, 0.0, 0.5)),
            ("pillar", "box", (0.05, 0.05, 0.15), (0.5, 0.0, 0.15)),
        ],
        configs={   # robot -> (start, goal); gen3 solved by IK to match the panda TCP poses
            "panda": ([-0.8, 0.3, 0.0, -1.8, 0.0, 2.1, 0.785],
                      [0.8, 0.3, 0.0, -1.8, 0.0, 2.1, 0.785]),
            "gen3": ([0.785, 0.916, 3.184, -0.965, -0.035, -1.261, 0.022],
                     [-0.832, 0.915, 3.226, -0.966, -0.07, -1.262, 0.041]),
        },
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
        configs={
            "panda": ([-1.2, 0.6, 0.0, -2.0, 0.0, 2.6, 0.785],
                      [0.0, 0.5, 0.0, -1.5, 0.0, 2.0, 0.785]),
            "gen3": ([1.198, 1.174, 3.151, -1.214, -0.012, -0.753, 0.011],
                     [-0.005, 1.135, 3.173, -0.496, -0.029, -1.51, 0.011]),
        },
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
        configs={
            "panda": ([-1.2, 0.6, 0.0, -2.0, 0.0, 2.6, 0.785],
                      [1.2, 0.6, 0.0, -2.0, 0.0, 2.6, 0.785]),
            "gen3": ([1.013, 1.198, 3.531, -1.225, -0.508, -0.814, 0.328],
                     [-1.386, 1.198, 3.531, -1.225, -0.507, -0.813, 0.327]),
        },
    ),
    # Dynamic: the pillar sweep, but a ball flies along -y at path height, head-on into the arm
    # (it meets the arm around t~1.5 s). The base plan only sees t=0, where the ball is still
    # off to the side, and drives into it; the replanner sees it coming and goes around.
    "dynamic": dict(
        obstacles=[
            ("pillar", "box", (0.05, 0.05, 0.15), (0.5, 0.0, 0.15)),
            ("ball", "sphere", (0.08,), (0.6, 0.7, 0.6), dict(vel=(0, -0.3, 0))),
        ],
        configs=_PILLAR_CONFIGS,
    ),
    # Dynamic, hard: same, plus a second ball swinging back and forth in x low across the
    # goal-side half of the path. Past what snapshot replanning can handle.
    "dynamic_hard": dict(
        obstacles=[
            ("pillar", "box", (0.05, 0.05, 0.15), (0.5, 0.0, 0.15)),
            ("ball", "sphere", (0.08,), (0.6, 0.7, 0.6), dict(vel=(0, -0.3, 0))),
            ("swing", "sphere", (0.07,), (0.55, 0.2, 0.35), dict(amp=(0.25, 0, 0), period=3.0)),
        ],
        configs=_PILLAR_CONFIGS,
    ),
}


def motion(ob):
    """The motion dict of an obstacle tuple (None if it is static)."""
    return ob[4] if len(ob) > 4 else None


def obstacle_pos(ob, t=0.0):
    """Position of an obstacle tuple at time t (s)."""
    pos = np.array(ob[3], float)
    mo = motion(ob)
    if mo:
        T = mo.get("period", 1.0)
        pos += np.array(mo.get("amp", (0, 0, 0)), float) * np.sin(2 * np.pi * t / T + mo.get("phase", 0.0))
        pos += np.array(mo.get("vel", (0, 0, 0)), float) * t
    return pos


def is_dynamic(name):
    return any(motion(ob) for ob in SCENES[name]["obstacles"])


def get(name, robot):
    """(obstacles, start, goal) of a scene for a robot (name or robots.Robot)."""
    robot = robot if isinstance(robot, str) else robot.name
    s = SCENES[name]
    if s["configs"].get(robot) is None:
        raise KeyError(f"scene '{name}' has no start/goal for robot '{robot}'")
    start, goal = s["configs"][robot]
    return s["obstacles"], np.array(start, float), np.array(goal, float)


def to_obstacle_specs(name, obs_speed=1.0):
    """Convert SCENES[name]['obstacles'] into list[ObstacleSpec] for MujocoArmEnv / TrajOptPlanner / CollisionBridge."""
    try:
        from src.disturbances import ObstacleSpec
    except ImportError:
        from disturbances import ObstacleSpec

    specs = []
    for ob in SCENES[name]["obstacles"]:
        oname, kind, size, pos = ob[:4]
        mo = motion(ob)
        rgba = (1.0, 0.5, 0.1, 0.65) if mo else (1.0, 0.2, 0.2, 0.6)
        traj_fn = None
        if mo:
            def _make_fn(obs_tuple, spd):
                def _fn(t):
                    return obstacle_pos(obs_tuple, t * spd), np.array([1.0, 0.0, 0.0, 0.0])
                return _fn
            traj_fn = _make_fn(ob, float(obs_speed))
        specs.append(
            ObstacleSpec(
                name=f"obs_{oname}",
                shape=kind,
                size=tuple(float(v) for v in size),
                pos=tuple(float(v) for v in pos),
                rgba=rgba,
                trajectory_fn=traj_fn,
            )
        )
    return specs


PLANNERS = ("base", "replan")


def traj_path(name, robot, planner="base"):
    """Where a planned trajectory for (scene, robot) is stored:
    base   -> trajectories/<robot>/<scene>.npy          (N, dof) waypoints
    replan -> trajectories/<robot>/<scene>_replan.npz   executed waypoints + per-step plans
    """
    robot = robot if isinstance(robot, str) else robot.name
    if planner == "base":
        return TRAJ_DIR / robot / f"{name}.npy"
    return TRAJ_DIR / robot / f"{name}_{planner}.npz"


def load_traj(name, robot, planner="base"):
    """(traj, plans) for a planner. traj = (N, dof) waypoints that get executed;
    plans = list of the plan made at each waypoint (replan only, else None)."""
    path = traj_path(name, robot, planner)
    if not path.exists():
        script = "trajopt_plan.py" if planner == "base" else "trajopt_replan.py"
        raise SystemExit(f"{path} not found; run: uv run python src/{script} --robot "
                         f"{robot if isinstance(robot, str) else robot.name} --scene {name}")
    if planner == "base":
        return np.load(path), None
    z = np.load(path)
    return z["traj"], [z[f"plan_{k}"] for k in range(len(z["traj"]) - 1)]


def write_mjcf(name, robot):
    """Write <robot mjcf_dir>/scene_<name>.xml (robot scene + obstacles) and return its path.
    Moving obstacles become mocap bodies (positioned with set_mujoco_obstacles)."""
    static, moving = [], []
    for ob in SCENES[name]["obstacles"]:
        oname, kind, size = ob[:3]
        rgba = "1 0.5 0.1 0.6" if motion(ob) else "1 0.2 0.2 0.5"      # moving = orange
        geom = (f'<geom name="obs_{oname}" type="{kind}" size="{" ".join(map(str, size))}" '
                f'contype="0" conaffinity="0" rgba="{rgba}"')
        pos = " ".join(f"{v:g}" for v in obstacle_pos(ob, 0.0))
        if motion(ob):
            moving.append(f'    <body name="obs_{oname}" mocap="true" pos="{pos}">\n      {geom}/>\n    </body>')
        else:
            static.append(f'      {geom} pos="{pos}"/>')
    body = "    <body name=\"obstacles\">\n" + "\n".join(static) + "\n    </body>\n"
    path = robot.mjcf_dir / f"scene_{name}.xml"
    path.write_text(
        f'<mujoco model="{name}">\n  <include file="scene.xml"/>\n  <worldbody>\n'
        + body + "".join(m + "\n" for m in moving) + "  </worldbody>\n</mujoco>\n"
    )
    return path


_ARENA = """<mujoco model="compare">
  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <rgba haze="0.15 0.25 0.35 1"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3"
      markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="0.2"/>
  </asset>
  <worldbody>
    <light pos="0 0 2.5"/>
    <light pos="0 0 2" dir="0 0 -1" directional="true"/>
    <geom name="floor" size="0 0 0.05" type="plane" material="groundplane"/>
  </worldbody>
</mujoco>"""


def compose_mjcf(name, robot, prefixes, spacing=1.4):
    """One MuJoCo model holding a copy of (robot + scene obstacles) per prefix, laid out
    side by side along y (first prefix on the left when viewed from the front).

    Returns (model, offsets) where offsets[prefix] = dict(qpos=, ctrl=, origin=) gives where
    that copy's state lives in qpos/ctrl and where its base sits in the world.
    """
    import mujoco
    if len(prefixes) == 1 and not prefixes[0]:
        return mujoco.MjModel.from_xml_path(str(write_mjcf(name, robot))), {"": dict(qpos=0, ctrl=0, origin=np.zeros(3))}
    path = str(write_mjcf(name, robot))
    arena = mujoco.MjSpec.from_string(_ARENA)
    offsets = {}
    for i, pre in enumerate(prefixes):
        child = mujoco.MjSpec.from_file(path)
        arena.option.integrator = child.option.integrator
        for el in [child.geom("floor"), *child.lights, *child.keys]:   # arena has its own
            child.delete(el)
        origin = np.array([0.0, (i - (len(prefixes) - 1) / 2) * spacing, 0.0])   # +y is on the right from the front
        arena.attach(child, prefix=pre, frame=arena.worldbody.add_frame(pos=origin))
        offsets[pre] = dict(origin=origin)
    m = arena.compile()
    for pre in prefixes:   # attached copies are contiguous, so the first joint/actuator gives the offset
        offsets[pre]["qpos"] = m.jnt_qposadr[m.joint(f"{pre}{_first(m.joint, m.njnt, pre)}").id]
        offsets[pre]["ctrl"] = m.actuator(f"{pre}{_first(m.actuator, m.nu, pre)}").id
    return m, offsets


def _first(getter, n, prefix):
    return next(getter(i).name[len(prefix):] for i in range(n) if getter(i).name.startswith(prefix))


def set_mujoco_obstacles(m, d, name, t, prefix="", origin=(0, 0, 0)):
    """Move the scene's mocap obstacles to their pose at time t (call before mj_step/mj_forward).
    prefix/origin select one copy of a compose_mjcf model (mocap_pos is in world coordinates)."""
    for ob in SCENES[name]["obstacles"]:
        if motion(ob):
            mid = m.body_mocapid[m.body(f"{prefix}obs_{ob[0]}").id]
            d.mocap_pos[mid] = obstacle_pos(ob, t) + np.asarray(origin, float)


def add_to_tesseract(tess_robot, name, robot, t=0.0):
    """Add the scene's obstacles (at time t) to a tesseract_robotics Robot, attached to the robot base."""
    from tesseract_robotics.planning import Pose, box, sphere, cylinder, create_obstacle
    for ob in SCENES[name]["obstacles"]:
        oname, kind, size = ob[:3]
        if kind == "sphere":
            geom = sphere(size[0])
        elif kind == "box":                       # Tesseract boxes use FULL sizes
            geom = box(*(2 * s for s in size))
        elif kind == "cylinder":                  # Tesseract cylinders use FULL length
            geom = cylinder(size[0], 2 * size[1])
        else:
            raise ValueError(kind)
        create_obstacle(tess_robot, f"obs_{oname}", geom, Pose.from_xyz(*obstacle_pos(ob, t)),
                        parent_link=robot.base_frame)


def move_tesseract_obstacles(tess_robot, name, t):
    """Move the scene's moving obstacles in a Tesseract environment to their pose at time t."""
    from tesseract_robotics.planning import Pose
    from tesseract_robotics.tesseract_environment import ChangeJointOriginCommand
    for ob in SCENES[name]["obstacles"]:
        if motion(ob):   # create_obstacle attaches link obs_<n> via fixed joint joint_obs_<n>
            cmd = ChangeJointOriginCommand(f"joint_obs_{ob[0]}", Pose.from_xyz(*obstacle_pos(ob, t)))
            if not tess_robot.env.applyCommand(cmd):
                raise RuntimeError(f"could not move obstacle {ob[0]}")


def set_mujoco_state(m, d, robot, q, qpos0=0, ctrl0=0, forward=True):
    """Put the arm at q (and extra joints like the gripper at their fixed values).
    qpos0/ctrl0 offset into qpos/ctrl for one copy of a compose_mjcf model."""
    import mujoco
    d.qpos[qpos0:qpos0 + robot.dof] = q
    d.ctrl[ctrl0:ctrl0 + robot.dof] = q
    for i, v in robot.mujoco_qpos.items():
        d.qpos[qpos0 + i] = v
    for i, v in robot.mujoco_ctrl.items():
        d.ctrl[ctrl0 + i] = v
    if forward:
        mujoco.mj_forward(m, d)


def mujoco_clearance(m, d, prefix=""):
    """Min signed distance between robot collision geoms and obstacles (+ which pair).

    Robot geoms = every collidable geom that isn't on the world body (floor) or an obstacle.
    prefix selects one copy in a multi-robot model (see compose_mjcf), e.g. "replan/".
    """
    import mujoco
    obs = [g for g in range(m.ngeom) if (m.geom(g).name or "").startswith(prefix + "obs_")]
    robot_geoms = [g for g in range(m.ngeom)
                   if m.geom_bodyid[g] != 0 and g not in obs
                   and m.body(m.geom_bodyid[g]).name.startswith(prefix)
                   and (m.geom_contype[g] or m.geom_conaffinity[g])]
    fromto = np.zeros(6)
    best = (np.inf, None, None)
    for o in obs:
        for g in robot_geoms:
            dist = mujoco.mj_geomDistance(m, d, g, o, 1.0, fromto)
            if dist < best[0]:
                best = (dist, m.body(m.geom_bodyid[g]).name, m.geom(o).name)
    return best


if __name__ == "__main__":
    # Sanity-check every scene: start/goal must be collision-free in MuJoCo.
    # Dynamic scenes: the start must be clear for the first segment and the goal for all time
    # (the arm waits there), so check the worst case over a time sweep.
    import mujoco
    import robots
    for rname, robot in robots.ROBOTS.items():
        for name in SCENES:
            if SCENES[name]["configs"].get(rname) is None:
                print(f"[---] {rname:5s} {name:8s} no start/goal defined")
                continue
            m = mujoco.MjModel.from_xml_path(str(write_mjcf(name, robot)))
            d = mujoco.MjData(m)
            _, start, goal = get(name, rname)
            dyn = is_dynamic(name)
            for label, q, times in (("start", start, np.linspace(0, SEG_TIME, 5) if dyn else [0.0]),
                                    ("goal", goal, np.linspace(0, 12, 241) if dyn else [0.0])):
                worst = (np.inf, None, None, 0.0)
                for t in times:
                    set_mujoco_obstacles(m, d, name, t)
                    set_mujoco_state(m, d, robot, q)
                    c = mujoco_clearance(m, d)
                    if c[0] < worst[0]:
                        worst = (*c, t)
                dist, link, ob, t = worst
                flag = "OK " if dist > 0.02 else "BAD"
                when = f" @ t={t:.2f}s" if dyn else ""
                print(f"[{flag}] {rname:5s} {name:8s} {label:5s} clearance {dist:+.3f} m  ({link} <-> {ob}){when}")
