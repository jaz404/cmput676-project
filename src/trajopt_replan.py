"""TrajOpt with replanning at every waypoint (for dynamic scenes).

Usage:  uv run python src/trajopt_replan.py --robot panda --scene dynamic

Shrinking-horizon loop over the same clock as the base plan (N waypoints,
scenes.SEG_TIME seconds per segment, so both arrive at the goal at the same time):

    for k = 0 .. N-2   (t_k = k * SEG_TIME)
        move the obstacles to where they are at t_k (+ --lookahead)
        TrajOpt from q_k to the goal
        resample that plan to the N-k waypoints left; q_{k+1} = its 2nd waypoint

If a solve fails it retries (1) TrajOpt with the hard margin shrunk to --escape-margin, which
lets the arm get out when an obstacle has already crept inside the margin (the start state then
violates the normal constraint), then (2) FreespacePipeline (OMPL seed); if all fail it keeps
following the previous plan. Planning is assumed instantaneous (the clock stops while
solving); solve times are reported so you can see how far from real time this is.

Saves trajectories/<robot>/<scene>_replan.npz: traj (N, dof) executed waypoints,
plan_k (the plan made at waypoint k), solve_time, pipeline (which attempt produced each step),
obs_speed (the viewers replay the obstacles at this speed).
"""
import argparse
import os
import sys
import time

import numpy as np
from tesseract_robotics.planning import TaskComposer

import scenes
from trajopt_plan import PIPELINES, base_args, make_profiles, plan, setup


def resample(path, n):
    """Resample a joint path to n waypoints evenly spaced in joint-space arc length."""
    if n <= 1:
        return path[-1:].copy()
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < 1e-12:
        return np.repeat(path[:1], n, axis=0)
    u = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(u, s, path[:, j]) for j in range(path.shape[1])], axis=1)


def replan(composer, spec, robot, scene, start, goal, N, pipeline="TrajOptPipeline", margin=0.03,
           lookahead=0.0, obs_speed=1.0, escape_margin=0.0, fallback_attempts=True, verbose=True):
    """Run the replanning loop. Returns dict(traj, plans, solve_time, pipeline)."""
    # (label, pipeline, profiles) tried in order until one succeeds
    attempts = [(pipeline, pipeline, make_profiles(margin, pipeline))]
    if fallback_attempts:
        attempts.append((f"escape@{escape_margin:g}m", "TrajOptPipeline", make_profiles(escape_margin, "TrajOptPipeline")))
        if pipeline != "FreespacePipeline":
            attempts.append(("FreespacePipeline", "FreespacePipeline", make_profiles(margin, "FreespacePipeline")))

    q = np.array(start, float)
    executed, plans, times, used = [q.copy()], [], [], []
    fallback = None                        # previous plan's remaining waypoints (starts at q)
    for k in range(N - 1):
        t = k * scenes.SEG_TIME
        scenes.move_tesseract_obstacles(robot, scene, (t + lookahead) * obs_speed)
        left = N - k                       # waypoints from q (inclusive) to the goal
        traj, how, t0 = None, "kept-previous", time.perf_counter()
        for label, pipe, prof in attempts:
            traj, _ = plan(composer, spec, robot, q, goal, pipe, prof)
            if traj is not None:
                how = label
                break
        dt = time.perf_counter() - t0
        if traj is not None:
            path = resample(traj, left)
        elif fallback is not None:
            path = fallback
        else:                              # failed on the very first solve: nothing to follow
            path = resample(np.stack([q, goal]), left)
            how = "straight-line"
        plans.append(path)
        times.append(dt)
        used.append(how)
        q = path[1].copy()
        executed.append(q)
        fallback = path[1:]
        if verbose:
            flag = "" if how == pipeline else "   <-- " + how
            print(f"  k={k:2d} t={t:4.1f}s  solve {dt:5.2f}s  {len(traj) if traj is not None else 0:3d} wp -> "
                  f"{left - 1:2d} left{flag}")
    executed = np.array(executed)
    executed[-1] = goal                    # last resample lands on the goal; remove float noise
    return dict(traj=executed, plans=plans, solve_time=np.array(times), pipeline=used)


if __name__ == "__main__":
    ap = base_args(argparse.ArgumentParser())
    ap.add_argument("--pipeline", default="TrajOptPipeline", choices=PIPELINES,
                    help="pipeline for each replan (FreespacePipeline is always the fallback)")
    ap.add_argument("--steps", type=int, default=None,
                    help="number of executed waypoints N (default: same as the base plan, else 11)")
    ap.add_argument("--lookahead", type=float, default=0.0,
                    help="plan against obstacles where they will be this many seconds later "
                         "(0 = current snapshot, SEG_TIME = end of the next segment)")
    ap.add_argument("--obs-speed", type=float, default=1.0,
                    help="scale how fast the obstacles move (2 = twice as fast); use it to find the limit")
    ap.add_argument("--escape-margin", type=float, default=0.0,
                    help="hard margin for the first retry after a failed solve (m)")
    ap.add_argument("--no-fallback", action="store_true", help="no retries: keep the previous plan on failure")
    args = ap.parse_args()

    spec, robot, start, goal = setup(args.robot, args.scene)
    if args.steps:
        N = args.steps
    elif scenes.traj_path(args.scene, spec).exists():
        N = len(np.load(scenes.traj_path(args.scene, spec)))
    else:
        N = 11
    if not scenes.is_dynamic(args.scene):
        print(f"note: '{args.scene}' is static, replanning will just re-solve the same problem")

    print(f"[{args.robot} | {args.scene} | replan x{N - 1} | {args.pipeline} | margin {args.margin} | "
          f"lookahead {args.lookahead}s | obs-speed {args.obs_speed}]")
    r = replan(TaskComposer.from_config(), spec, robot, args.scene, start, goal, N, args.pipeline, args.margin,
               args.lookahead, args.obs_speed, args.escape_margin, not args.no_fallback)
    times, used = r["solve_time"], r["pipeline"]
    n_fail = sum(u != args.pipeline for u in used)
    print(f"solve time: mean {times.mean():.2f}s  max {times.max():.2f}s  (segment = {scenes.SEG_TIME}s, "
          f"real-time would need solve < segment)")
    print(f"{n_fail}/{len(used)} replans did not use {args.pipeline}: {sorted(set(used) - {args.pipeline}) or '-'}")

    out = scenes.traj_path(args.scene, spec, "replan")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, traj=r["traj"], solve_time=times, pipeline=np.array(used), seg_time=scenes.SEG_TIME,
             lookahead=args.lookahead, obs_speed=args.obs_speed, **{f"plan_{k}": p for k, p in enumerate(r["plans"])})
    print("saved", out.relative_to(scenes.TRAJ_DIR.parent))

    sys.stdout.flush()
    os._exit(0)                                # skip noisy nanobind exit messages
