# oloa-trajopt

TrajOpt motion planning (via [Tesseract](https://github.com/tesseract-robotics)) for the Franka Panda
and the Kinova Gen3 (7-DoF, no gripper), with the planned trajectories executed and checked in
[MuJoCo](https://mujoco.org).

## Installation

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12 (uv will fetch it if needed). Tested on macOS (Apple Silicon).

```bash
# 1. Install uv (skip if you already have it)
curl -LsSf https://astral.sh/uv/install.sh | sh     # or: brew install uv

# 2. Clone and install dependencies into .venv
git clone <repo-url> oloa-trajopt
cd oloa-trajopt
uv sync

#    If `uv sync` doesn't work, set up the environment manually instead:
#      uv init --python 3.12
#      uv add mujoco numpy scipy osqp matplotlib robot_descriptions "tesseract-robotics-nanobind==0.35.0.8"
#      uv add gurobipy        # optional; needs a Gurobi license (~/gurobi.lic)

# 3. One-time: generate the Tesseract URDF/SRDF for both robots
#    (uses absolute mesh paths, so re-run if you move the repo)
uv run python help/prep_tesseract.py            # or --robot panda / --robot gen3

# 4. (Optional) sanity-check that every scene's start/goal is collision-free
uv run python src/scenes.py
```

## Usage

Every script takes `--robot panda|gen3` (default `panda`) and `--scene pillar|shelf|clutter|dynamic|dynamic_hard`
(easy / medium / hard static scenes, plus two with moving obstacles; defined in `src/scenes.py`).

```bash
# Plan with TrajOpt -> saves trajectories/<robot>/<scene>.npy
uv run python src/trajopt_plan.py --robot gen3 --scene shelf --pipeline FreespacePipeline
#   --margin 0.03                    hard collision clearance (m)
#   --pipeline TrajOptPipeline       straight-line seed (default; only solves panda/pillar)
#   --pipeline FreespacePipeline     OMPL seed + TrajOpt (needed for the other scenes)

# Track the plan in MuJoCo (headless) and print clearance / tracking error
uv run python vis/play_in_mujoco.py --robot gen3 --scene shelf

# Watch it in the MuJoCo viewer (on macOS it relaunches itself under `mjpython`)
uv run python vis/watch_trajopt.py --robot gen3 --scene shelf
```

In the viewer, red shapes are obstacles, green dots show the planned end-effector path and the blue
trail shows the path the arm actually followed. It replays in a loop; press Space to pause.

### Dynamic scene and replanning

In `dynamic` and `dynamic_hard` the obstacles move (orange in the viewer). Time runs at `SEG_TIME` = 0.4 s per waypoint
segment, the same clock in the planner and in MuJoCo. The base plan only sees where the obstacles
are at t=0. The replanner re-runs TrajOpt at every waypoint against where the obstacles are now:

```bash
uv run python src/trajopt_plan.py   --robot panda --scene dynamic     # base (t=0 snapshot)
uv run python src/trajopt_replan.py --robot panda --scene dynamic     # replan at every waypoint
#   --obs-speed 2       obstacles move 2x faster (raise it to find where replanning breaks)
#   --lookahead 0.4     plan against where the obstacles will be 0.4 s later
#   --steps 21          more, shorter segments = more replans (default: same N as the base plan)

# Both side by side in one MuJoCo window (base left, replan right), plus headless metrics
uv run python vis/watch_trajopt.py  --robot panda --scene dynamic --planner both
uv run python vis/play_in_mujoco.py --robot panda --scene dynamic --planner both
```

The replanner uses a shrinking horizon: at waypoint k it plans from q_k to the goal, resamples
that plan to the N-k waypoints left and moves to the next one, so it reaches the goal at the same
time as the base plan. If a solve fails it retries with the hard margin dropped to 0, then with
`FreespacePipeline`, and otherwise keeps following its last plan. Solving is treated as instant
(the clock pauses), and solve times are printed so you can compare them with the 0.4 s segment.
The viewers replay the obstacles at the `--obs-speed` the replan was made with. In the viewer the
yellow dots are the plan made at the current waypoint, and the trail turns red during collisions.

To add motion to an obstacle, give its tuple a fifth element, e.g.
`dict(vel=(0, -0.3, 0))` or `dict(amp=(0.25, 0, 0), period=3.0, phase=0.0)` (see `src/scenes.py`).

### Online Learning Control (OLC) & Disturbance Benchmark

This repository includes a torque-controlled / 500 Hz computed-torque MuJoCo environment
(`src/env.py`) with physical disturbance injection (`src/disturbances.py`: unmodeled payload mass,
sinusoidal/Gaussian/adversarial external wrenches, communication delays, and moving obstacles),
a Tesseract discrete/swept-volume `CollisionBridge` (`src/planning/collision_bridge.py`), and
three compared control approaches (`src/control/`):

- `OfflinePidController`: offline TrajOpt + delay-tolerant PID tracking
- `TrajOptReplanController`: online TrajOpt replanning with escape-margin & OMPL fallbacks, optional obstacle lookahead, and wall-clock latency modeling
- `OLCController`: inner-loop Online Learning Control (both Snyder et al. quadratic min-max trust-region and TrajOpt L1-hinge OSQP modes, with discrete or swept-volume collision checks)

```bash
# Run the unified benchmark on Kinova Gen3 or Franka Panda
python -m src.eval.run_benchmark --robot gen3 --quick
python -m src.eval.run_benchmark --robot panda --scenes pillar shelf dynamic --seeds 0 1 2

# Run unit and smoke tests (both gen3 and panda)
pytest -v tests/
```

**Implementation notes:**
- `src/__init__.py` sets `OPENBLAS_NUM_THREADS=1` / `OMP_NUM_THREADS=1` by default to prevent multi-thread contention on the small ($154 \times 154$) trust-region eigendecomposition, reducing per-solve time from ~52 ms to ~1.2 ms.
- `src/env.py` programmatically converts Menagerie MJCFs to direct torque actuation via `mujoco.MjSpec`, attaches payload bodies to `ee_body`, and slices the $7 \times 7$ arm submatrix from the full $n_v \times n_v$ mass matrix so both 7-DoF Gen3 and 9-DoF Panda (with fixed open fingers) share one environment.
- `src/eval/run_benchmark.py` computes one shared initial nominal `TrajOptPlan` per `(robot, scene)` so all controllers start from the exact same trajectory.

## Adding a robot

1. Put its MuJoCo model (with a `scene.xml`) under `models/`.
2. Add a `Robot` entry in `src/robots.py` (joint names, base/TCP frames, gripper state).
3. Add a `prep_<robot>()` to `help/prep_tesseract.py`. `mjcf_to_urdf()` turns a serial-chain
   MJCF into a Tesseract URDF; that's how the Gen3 is built.
4. Give each scene in `src/scenes.py` a start/goal for it, then check with `uv run python src/scenes.py`.
