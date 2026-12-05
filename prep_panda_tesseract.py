"""One-time: make the example-robot-data Panda loadable by Tesseract.
- rewrites package:// mesh paths to absolute file:// paths
- writes an SRDF with a 'manipulator' chain group + the original collision filters
"""
import re
from pathlib import Path

D = Path(__file__).resolve().parent / "models/panda_tesseract"
urdf = (D / "urdf/panda.urdf").read_text()
urdf = urdf.replace("package://example-robot-data/robots/panda_description/", f"file://{D}/")
# Tesseract requires a global make_convex flag on <robot>
urdf = re.sub(r"<robot([^>]*)>", r'<robot\1 xmlns:tesseract="http://ros.org/wiki/tesseract" tesseract:make_convex="true">', urdf, count=1)
(D / "urdf/panda_tesseract.urdf").write_text(urdf)

# Kinematics (KDL) + collision (Bullet) plugin configs that Tesseract's SRDF points to
(D / "srdf/panda_kinematics.yaml").write_text("""kinematic_plugins:
  search_libraries: [tesseract_kinematics_kdl_factories]
  fwd_kin_plugins:
    manipulator:
      default: KDLFwdKinChain
      plugins:
        KDLFwdKinChain:
          class: KDLFwdKinChainFactory
          config: {base_link: panda_link0, tip_link: panda_hand_tcp}
  inv_kin_plugins:
    manipulator:
      default: KDLInvKinChainLMA
      plugins:
        KDLInvKinChainLMA:
          class: KDLInvKinChainLMAFactory
          config: {base_link: panda_link0, tip_link: panda_hand_tcp}
""")
(D / "srdf/panda_contact_managers.yaml").write_text("""contact_manager_plugins:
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

orig = (D / "srdf/panda.srdf").read_text()
pairs = "\n".join("    " + m for m in re.findall(r"<disable_collisions[^>]*/>", orig))
(D / "srdf/panda_tesseract.srdf").write_text(f"""<?xml version="1.0"?>
<robot name="panda">
  <group name="manipulator">
    <chain base_link="panda_link0" tip_link="panda_hand_tcp"/>
  </group>
  <group_state name="ready" group="manipulator">
    <joint name="panda_joint1" value="0"/>
    <joint name="panda_joint2" value="-0.785398"/>
    <joint name="panda_joint3" value="0"/>
    <joint name="panda_joint4" value="-2.35619"/>
    <joint name="panda_joint5" value="0"/>
    <joint name="panda_joint6" value="1.5707"/>
    <joint name="panda_joint7" value="0.785398"/>
  </group_state>
  <kinematics_plugin_config filename="file://{D}/srdf/panda_kinematics.yaml"/>
  <contact_managers_plugin_config filename="file://{D}/srdf/panda_contact_managers.yaml"/>
{pairs}
</robot>
""")
print("wrote", D / "urdf/panda_tesseract.urdf", "and", D / "srdf/panda_tesseract.srdf")
