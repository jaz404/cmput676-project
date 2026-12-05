# oloa-trajopt

TrajOpt motion planning (via [Tesseract](https://github.com/tesseract-robotics)) for the Franka Panda,
with the planned trajectories executed and checked in [MuJoCo](https://mujoco.org).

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

# 3. One-time: generate the Tesseract URDF/SRDF for this machine
#    (rewrites mesh paths to absolute paths, so re-run if you move the repo)
uv run python prep_panda_tesseract.py

# 4. (Optional) sanity-check that every scene's start/goal is collision-free
uv run python scenes.py
```

## Usage

There are three scenes, all defined in `scenes.py`: `pillar` (easy), `shelf` (medium) and `clutter` (hard).

```bash
# Plan with TrajOpt -> saves traj_<scene>.npy
uv run python trajopt_panda.py --scene shelf
#   --margin 0.03                    hard collision clearance (m)
#   --pipeline FreespacePipeline     OMPL seed + TrajOpt (default: TrajOptPipeline)

# Track the plan in MuJoCo (headless) and print clearance / tracking error
uv run python play_in_mujoco.py --scene shelf

# Watch it in the MuJoCo viewer (on macOS the viewer needs `mjpython`)
uv run mjpython watch_trajopt.py --scene shelf
```

In the viewer, red shapes are obstacles, green dots show the planned end-effector path and the blue
trail shows the path the arm actually followed. It replays in a loop; press Space to pause.