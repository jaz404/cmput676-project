import argparse
import time
from pathlib import Path
import numpy as np
from tesseract_robotics.planning import (
    Robot, MotionProgram, StateTarget, TaskComposer,
)
import scenes
from tesseract_robotics.planning.profiles import (
    _create_trajopt_profiles, ProfileDictionary, TRAJOPT_DEFAULT_NAMESPACE, TRAJOPT_PROFILE_NAMES,
)
from tesseract_robotics.tesseract_motion_planners_trajopt import (
    ProfileDictionary_addTrajOptCompositeProfile, ProfileDictionary_addTrajOptPlanProfile,
)


def make_profiles(margin):
    """Default TrajOpt profiles, but with a real safety margin (defaults are ~0 m)."""
    composite, plan = _create_trajopt_profiles()
    composite.collision_constraint_config.contact_manager_config.default_margin = margin
    composite.collision_cost_config.contact_manager_config.default_margin = margin + 0.02
    profiles = ProfileDictionary()
    for name in TRAJOPT_PROFILE_NAMES:
        ProfileDictionary_addTrajOptCompositeProfile(profiles, TRAJOPT_DEFAULT_NAMESPACE, name, composite)
        ProfileDictionary_addTrajOptPlanProfile(profiles, TRAJOPT_DEFAULT_NAMESPACE, name, plan)
    return profiles

ap = argparse.ArgumentParser()
ap.add_argument("--scene", default="pillar", choices=list(scenes.SCENES))
ap.add_argument("--margin", type=float, default=0.03, help="hard clearance d_safe (m)")
ap.add_argument("--pipeline", default="TrajOptPipeline",
                help="TrajOptPipeline (straight-line seed) or FreespacePipeline (OMPL seed -> TrajOpt)")
args = ap.parse_args()

ROOT = Path(__file__).resolve().parent
D = ROOT / "models/panda_tesseract"
robot = Robot.from_files(D / "urdf/panda_tesseract.urdf", D / "srdf/panda_tesseract.srdf")
joints = robot.get_joint_names("manipulator")

scenes.add_to_tesseract(robot, args.scene)
scenes.write_mjcf(args.scene)                     # keep the MuJoCo scene in sync
_, start, goal = scenes.get(args.scene)
robot.set_joints(start, joint_names=joints)

program = (MotionProgram("manipulator", tcp_frame="panda_hand_tcp", working_frame="panda_link0")
           .set_joint_names(joints)
           .move_to(StateTarget(start, names=joints))
           .move_to(StateTarget(goal, names=joints)))

profiles = make_profiles(args.margin)
if args.pipeline == "FreespacePipeline":
    from tesseract_robotics.planning.profiles import create_freespace_pipeline_profiles
    profiles = create_freespace_pipeline_profiles()
    # use our margin for the TrajOpt stage too
    composite, plan = _create_trajopt_profiles()
    composite.collision_constraint_config.contact_manager_config.default_margin = args.margin
    composite.collision_cost_config.contact_manager_config.default_margin = args.margin + 0.02
    for name in TRAJOPT_PROFILE_NAMES:
        ProfileDictionary_addTrajOptCompositeProfile(profiles, TRAJOPT_DEFAULT_NAMESPACE, name, composite)
        ProfileDictionary_addTrajOptPlanProfile(profiles, TRAJOPT_DEFAULT_NAMESPACE, name, plan)

composer = TaskComposer.from_config()
t0 = time.perf_counter()
result = composer.plan(robot, program, pipeline=args.pipeline, profiles=profiles)
dt = time.perf_counter() - t0
print(f"[{args.scene} | {args.pipeline} | margin {args.margin}] success={result.successful} "
      f"in {dt:.2f}s, {len(result)} waypoints — {result.message}")
if result.successful:
    traj = np.array([p.positions for p in result.trajectory])
    out = ROOT / f"traj_{args.scene}.npy"
    np.save(out, traj)
    print("saved", out.name)

import os; os._exit(0 if result.successful else 1)   # skip noisy nanobind exit messages
