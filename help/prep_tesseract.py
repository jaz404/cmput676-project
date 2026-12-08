"""One-time: build the Tesseract URDF/SRDF (+ plugin configs) for each robot.

  panda  rewrites the example-robot-data Panda URDF (package:// -> absolute file://)
  gen3   generates a URDF straight from the MuJoCo Menagerie Gen3 model, so planner
         and simulator share the exact same links, joints and collision meshes

The generated files contain absolute paths: re-run after moving the repo.
Usage:  uv run python help/prep_tesseract.py [--robot panda|gen3|all]
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # robots.py, scenes.py live in src/
import robots

TESSERACT_NS = 'xmlns:tesseract="http://ros.org/wiki/tesseract" tesseract:make_convex="true"'


def write_plugin_configs(robot):
    """Kinematics (KDL) + collision (Bullet) plugin configs that the SRDF points to."""
    srdf_dir = robot.tesseract_dir / "srdf"
    srdf_dir.mkdir(parents=True, exist_ok=True)
    chain = f"{{base_link: {robot.base_frame}, tip_link: {robot.tcp_frame}}}"
    (srdf_dir / "kinematics.yaml").write_text(f"""kinematic_plugins:
  search_libraries: [tesseract_kinematics_kdl_factories]
  fwd_kin_plugins:
    manipulator:
      default: KDLFwdKinChain
      plugins:
        KDLFwdKinChain:
          class: KDLFwdKinChainFactory
          config: {chain}
  inv_kin_plugins:
    manipulator:
      default: KDLInvKinChainLMA
      plugins:
        KDLInvKinChainLMA:
          class: KDLInvKinChainLMAFactory
          config: {chain}
""")
    (srdf_dir / "contact_managers.yaml").write_text("""contact_manager_plugins:
  search_libraries: [tesseract_collision_bullet_factories]
  discrete_plugins:
    default: BulletDiscreteBVHManager
    plugins:
      BulletDiscreteBVHManager: {class: BulletDiscreteBVHManagerFactory}
  continuous_plugins:
    default: BulletCastBVHManager
    plugins:
      BulletCastBVHManager: {class: BulletCastBVHManagerFactory}
""")


def write_srdf(robot, disabled_pairs):
    d = robot.tesseract_dir / "srdf"
    pairs = "\n".join(f'  <disable_collisions link1="{a}" link2="{b}" reason="{r}"/>' for a, b, r in disabled_pairs)
    robot.srdf.write_text(f"""<?xml version="1.0"?>
<robot name="{robot.name}">
  <group name="manipulator">
    <chain base_link="{robot.base_frame}" tip_link="{robot.tcp_frame}"/>
  </group>
  <kinematics_plugin_config filename="file://{d}/kinematics.yaml"/>
  <contact_managers_plugin_config filename="file://{d}/contact_managers.yaml"/>
{pairs}
</robot>
""")


# --------------------------------------------------------------------------- panda
def prep_panda():
    robot = robots.get("panda")
    D = robot.tesseract_dir
    urdf = (D / "urdf/panda.urdf").read_text()
    urdf = urdf.replace("package://example-robot-data/robots/panda_description/", f"file://{D}/")
    urdf = re.sub(r"<robot([^>]*)>", rf"<robot\1 {TESSERACT_NS}>", urdf, count=1)
    robot.urdf.write_text(urdf)

    write_plugin_configs(robot)
    orig = (D / "srdf/panda.srdf").read_text()
    pairs = re.findall(r'<disable_collisions link1="([^"]+)" link2="([^"]+)" reason="([^"]+)"', orig)
    write_srdf(robot, pairs)
    print("wrote", robot.urdf, "and", robot.srdf)


# --------------------------------------------------------------------------- MJCF -> URDF
def _rpy(quat_wxyz):
    from scipy.spatial.transform import Rotation
    q = np.asarray(quat_wxyz, float)
    return Rotation.from_quat(q / np.linalg.norm(q), scalar_first=True).as_euler("xyz")


def _origin(pos, quat):
    return f'<origin xyz="{" ".join(f"{v:.8g}" for v in pos)}" rpy="{" ".join(f"{v:.8g}" for v in _rpy(quat))}"/>'


def _geometry(spec, mjcf_dir, g):
    import mujoco
    T = mujoco.mjtGeom
    if g.type == T.mjGEOM_MESH:
        f = (mjcf_dir / spec.meshdir / spec.mesh(g.meshname).file).resolve()
        return f'<mesh filename="file://{f}"/>'
    if g.type == T.mjGEOM_BOX:
        return f'<box size="{" ".join(f"{2 * s:.8g}" for s in g.size)}"/>'
    if g.type == T.mjGEOM_SPHERE:
        return f'<sphere radius="{g.size[0]:.8g}"/>'
    if g.type == T.mjGEOM_CYLINDER:
        return f'<cylinder radius="{g.size[0]:.8g}" length="{2 * g.size[1]:.8g}"/>'
    raise NotImplementedError(f"geom type {g.type} in body {g.parent.name}")


def mjcf_to_urdf(robot, mjcf_file, velocity, effort, tcp_site):
    """Convert a serial-chain MuJoCo arm (one hinge per body) to a Tesseract URDF.

    Collision geoms = geoms with contype or conaffinity set. Joints without a
    range in MuJoCo (continuous) get +-2pi limits. Adds a fixed `tcp_frame` link
    at `tcp_site`. Returns the list of (parent, child) link pairs.
    """
    import mujoco
    from scipy.spatial.transform import Rotation
    spec = mujoco.MjSpec.from_file(str(mjcf_file))
    mjcf_dir = mjcf_file.parent
    links, joints, adjacent = [], [], []

    def visit(body, parent):
        # inertial (URDF wants the full tensor in the link frame)
        R = Rotation.from_quat(np.asarray(body.iquat) / np.linalg.norm(body.iquat), scalar_first=True).as_matrix()
        I = R @ np.diag(body.inertia) @ R.T
        geoms = []
        for g in body.geoms:
            if g.contype == 0 and g.conaffinity == 0:
                continue
            geo = _geometry(spec, mjcf_dir, g)
            o = _origin(g.pos, g.quat)
            geoms.append(f"    <visual>{o}<geometry>{geo}</geometry></visual>\n"
                         f"    <collision>{o}<geometry>{geo}</geometry></collision>")
        links.append(
            f'  <link name="{body.name}">\n'
            f'    <inertial><origin xyz="{" ".join(f"{v:.8g}" for v in body.ipos)}" rpy="0 0 0"/>'
            f'<mass value="{body.mass:.8g}"/>'
            f'<inertia ixx="{I[0,0]:.8g}" ixy="{I[0,1]:.8g}" ixz="{I[0,2]:.8g}" '
            f'iyy="{I[1,1]:.8g}" iyz="{I[1,2]:.8g}" izz="{I[2,2]:.8g}"/></inertial>\n'
            + "\n".join(geoms) + "\n  </link>")
        if parent is not None:
            (j,) = body.joints                      # serial chain: exactly one hinge per moving body
            assert j.type == mujoco.mjtJoint.mjJNT_HINGE and not np.any(j.pos), body.name
            lo, hi = (j.range if j.range[1] > j.range[0] else (-2 * np.pi, 2 * np.pi))
            k = len(joints)
            joints.append(
                f'  <joint name="{j.name}" type="revolute">\n'
                f'    <parent link="{parent.name}"/><child link="{body.name}"/>\n'
                f"    {_origin(body.pos, body.quat)}\n"
                f'    <axis xyz="{" ".join(f"{v:.8g}" for v in j.axis)}"/>\n'
                f'    <limit lower="{lo:.8g}" upper="{hi:.8g}" velocity="{velocity[k]}" effort="{effort[k]}"/>\n'
                f"  </joint>")
            adjacent.append((parent.name, body.name))
        for s in body.sites:
            if s.name == tcp_site:
                links.append(f'  <link name="{robot.tcp_frame}"/>')
                joints.append(
                    f'  <joint name="{robot.tcp_frame}_joint" type="fixed">\n'
                    f'    <parent link="{body.name}"/><child link="{robot.tcp_frame}"/>\n'
                    f"    {_origin(s.pos, s.quat)}\n  </joint>")
        for child in body.bodies:
            visit(child, body)

    (root,) = spec.worldbody.bodies
    visit(root, None)
    assert len(joints) - 1 == robot.dof, "joint count mismatch"
    robot.urdf.parent.mkdir(parents=True, exist_ok=True)
    robot.urdf.write_text(f'<?xml version="1.0"?>\n<robot name="{robot.name}" {TESSERACT_NS}>\n'
                          + "\n".join(links) + "\n" + "\n".join(joints) + "\n</robot>\n")
    return adjacent


def always_close_pairs(mjcf_file, adjacent, samples=500, dist=0.05, frac=0.95, seed=0):
    """Non-adjacent link pairs that are within `dist` in >= `frac` of random configs
    (they can never be separated, so Tesseract should not check them)."""
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(mjcf_file))
    d = mujoco.MjData(m)
    rng = np.random.default_rng(seed)
    col = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
    adj = {frozenset(p) for p in adjacent}
    pairs = [(a, b) for i, a in enumerate(col) for b in col[i + 1:]
             if m.geom_bodyid[a] != m.geom_bodyid[b]
             and frozenset((m.body(m.geom_bodyid[a]).name, m.body(m.geom_bodyid[b]).name)) not in adj]
    lo = np.where(m.jnt_limited, m.jnt_range[:, 0], -np.pi)
    hi = np.where(m.jnt_limited, m.jnt_range[:, 1], np.pi)
    close = np.zeros(len(pairs))
    fromto = np.zeros(6)
    for _ in range(samples):
        d.qpos[:] = rng.uniform(lo, hi)
        mujoco.mj_kinematics(m, d)
        for k, (a, b) in enumerate(pairs):
            close[k] += mujoco.mj_geomDistance(m, d, a, b, dist, fromto) < dist
    out = set()
    for k, (a, b) in enumerate(pairs):
        if close[k] / samples >= frac:
            out.add(tuple(sorted((m.body(m.geom_bodyid[a]).name, m.body(m.geom_bodyid[b]).name))))
    return sorted(out)


# --------------------------------------------------------------------------- gen3
def prep_gen3():
    robot = robots.get("gen3")
    mjcf = robot.mjcf_dir / "gen3.xml"
    # Kinova Gen3 7-DoF datasheet: joints 1-4 1.39 rad/s, 39 Nm-class; 5-7 1.22 rad/s. Effort = MJCF forcerange.
    velocity = [1.39] * 4 + [1.22] * 3
    effort = [105] * 4 + [52] * 3
    adjacent = mjcf_to_urdf(robot, mjcf, velocity, effort, tcp_site="pinch_site")
    write_plugin_configs(robot)
    close = always_close_pairs(mjcf, adjacent)
    write_srdf(robot, [(a, b, "Adjacent") for a, b in adjacent] + [(a, b, "Default") for a, b in close])
    print("wrote", robot.urdf, "and", robot.srdf, f"({len(adjacent)} adjacent + {len(close)} always-close pairs disabled)")


PREP = {"panda": prep_panda, "gen3": prep_gen3}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", default="all", choices=[*PREP, "all"])
    args = ap.parse_args()
    for name in (PREP if args.robot == "all" else [args.robot]):
        PREP[name]()
