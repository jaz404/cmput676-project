"""Plan a collision-free joint trajectory with Tesseract TrajOpt (one shot, "base").

Usage:  uv run python src/trajopt_plan.py --robot gen3 --scene shelf
Saves trajectories/<robot>/<scene>.npy, an (N, dof) array of joint waypoints.
In a dynamic scene the plan only sees the obstacles where they are at t=0.
"""
import argparse
import os
import sys
import time

import numpy as np
from tesseract_robotics.planning import MotionProgram, Robot, StateTarget, TaskComposer
from tesseract_robotics.planning.profiles import (
    TRAJOPT_DEFAULT_NAMESPACE, TRAJOPT_PROFILE_NAMES, ProfileDictionary,
    _create_trajopt_profiles, create_freespace_pipeline_profiles,
)
from tesseract_robotics.tesseract_motion_planners_trajopt import (
    ProfileDictionary_addTrajOptCompositeProfile, ProfileDictionary_addTrajOptPlanProfile,
)

import robots
import scenes

PIPELINES = ["TrajOptPipeline", "FreespacePipeline"]


def make_profiles(margin, pipeline):
    """Pipeline's default profiles, with TrajOpt given a real safety margin (defaults are ~0 m):
    a hard constraint at `margin` plus a soft cost pushing out to `margin + 2 cm`."""
    profiles = create_freespace_pipeline_profiles() if pipeline == "FreespacePipeline" else ProfileDictionary()
    composite, plan = _create_trajopt_profiles()
    composite.collision_constraint_config.contact_manager_config.default_margin = margin
    composite.collision_cost_config.contact_manager_config.default_margin = margin + 0.02
    for name in TRAJOPT_PROFILE_NAMES:
        ProfileDictionary_addTrajOptCompositeProfile(profiles, TRAJOPT_DEFAULT_NAMESPACE, name, composite)
        ProfileDictionary_addTrajOptPlanProfile(profiles, TRAJOPT_DEFAULT_NAMESPACE, name, plan)
    return profiles


def setup(robot_name, scene):
    """Tesseract robot with the scene's obstacles (at t=0); returns (spec, robot, start, goal)."""
    spec = robots.get(robot_name)
    robot = Robot.from_files(spec.urdf, spec.srdf)
    scenes.add_to_tesseract(robot, scene, spec)
    scenes.write_mjcf(scene, spec)                   # keep the MuJoCo scene in sync
    _, start, goal = scenes.get(scene, spec)
    if spec.tesseract_fixed:
        robot.set_joints(spec.tesseract_fixed)       # e.g. open gripper
    return spec, robot, start, goal


def plan(composer, spec, robot, start, goal, pipeline, profiles):
    """One TrajOpt solve from start to goal. Returns (traj or None, result)."""
    joints = list(spec.joints)
    robot.set_joints(start, joint_names=joints)
    program = (MotionProgram("manipulator", tcp_frame=spec.tcp_frame, working_frame=spec.base_frame)
               .set_joint_names(joints)
               .move_to(StateTarget(start, names=joints))
               .move_to(StateTarget(goal, names=joints)))
    result = composer.plan(robot, program, pipeline=pipeline, profiles=profiles)
    traj = np.array([p.positions for p in result.trajectory]) if result.successful else None
    return traj, result


def base_args(ap):
    ap.add_argument("--robot", default="panda", choices=list(robots.ROBOTS))
    ap.add_argument("--scene", default="pillar", choices=list(scenes.SCENES))
    ap.add_argument("--margin", type=float, default=0.03, help="hard clearance d_safe (m)")
    return ap


if __name__ == "__main__":
    ap = base_args(argparse.ArgumentParser())
    ap.add_argument("--pipeline", default="TrajOptPipeline", choices=PIPELINES,
                    help="TrajOptPipeline (straight-line seed) or FreespacePipeline (OMPL seed -> TrajOpt)")
    args = ap.parse_args()

    spec, robot, start, goal = setup(args.robot, args.scene)
    composer = TaskComposer.from_config()
    t0 = time.perf_counter()
    traj, result = plan(composer, spec, robot, start, goal, args.pipeline, make_profiles(args.margin, args.pipeline))
    dt = time.perf_counter() - t0
    print(f"[{args.robot} | {args.scene} | {args.pipeline} | margin {args.margin}] success={result.successful} "
          f"in {dt:.2f}s, {len(result)} waypoints — {result.message}")
    if traj is not None:
        out = scenes.traj_path(args.scene, spec)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.save(out, traj)
        print("saved", out.relative_to(scenes.TRAJ_DIR.parent))

    sys.stdout.flush()                               # os._exit skips the normal flush
    os._exit(0 if traj is not None else 1)           # skip noisy nanobind exit messages
