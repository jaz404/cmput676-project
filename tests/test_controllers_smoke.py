import numpy as np
import pytest

from src import robots, scenes
from src.control import (
    OLCConfig,
    OLCController,
    OfflinePidController,
    TrajOptReplanController,
)
from src.disturbances import DisturbanceConfig, ExternalForceSpec
from src.env import MujocoArmEnv
from src.planning import CollisionBridge, TrajOptPlanner


def _make_setup(robot_name: str, scene_name: str = "pillar", disturbance_cfg=None):
    cfg = robots.get(robot_name)
    _, q_start, q_goal = scenes.get(scene_name, cfg)
    obs = scenes.to_obstacle_specs(scene_name)
    dt = 0.02
    env = MujocoArmEnv(cfg, obstacles=obs, control_dt=dt, disturbance_cfg=disturbance_cfg)
    planner = TrajOptPlanner(cfg, obstacles=obs, control_dt=dt, safety_margin=0.03)
    bridge = CollisionBridge(cfg, obstacles=obs, d_safe=0.03, d_check=0.20, max_pairs=6)
    return env, planner, bridge, q_start, q_goal


@pytest.mark.parametrize("robot_name", ["gen3", "panda"])
def test_controllers_smoke_and_timing(robot_name):
    dist = DisturbanceConfig(
        payload_mass=1.2,
        external_force=ExternalForceSpec(mode="sinusoidal", force_amplitude=8.0, freq_hz=1.0),
    )

    # 1. Offline PID
    env1, planner1, bridge1, q0, qg = _make_setup(robot_name, "pillar", dist)
    res_pid = OfflinePidController(planner1).run(env1, q0, qg, collision_bridge=bridge1)
    assert len(res_pid.q_traj) > 10
    assert res_pid.total_task_time_s > res_pid.sim_time_s

    # 2. TrajOpt Replanning (inner-loop compute excludes TrajOpt solve latency)
    env2, planner2, bridge2, q0, qg = _make_setup(robot_name, "dynamic", dist)
    res_rep = TrajOptReplanController(planner2, err_thresh=0.12, lookahead_s=0.12).run(
        env2, q0, qg, collision_bridge=bridge2
    )
    assert len(res_rep.q_traj) > 10
    # Inner-loop PD compute must be tiny (< 10 ms/step), NOT contaminated by TrajOpt solve times
    assert float(np.mean(res_rep.per_step_compute_ms)) < 5.0
    assert res_rep.control_compute_time_s < 1.0

    # 3. OLC L1 Hinge (swept)
    env3, planner3, bridge3, q0, qg = _make_setup(robot_name, "dynamic", dist)
    olc_l1 = OLCController(planner3, bridge3, OLCConfig(objective_mode="l1_hinge", swept_collision=True))
    res_l1 = olc_l1.run(env3, q0, qg)
    assert len(res_l1.q_traj) > 10
    assert float(np.mean(res_l1.per_step_compute_ms)) < 25.0

    # 4. OLC Quadratic (Alg. 2 trust region + swept)
    env4, planner4, bridge4, q0, qg = _make_setup(robot_name, "pillar", dist)
    olc_q = OLCController(planner4, bridge4, OLCConfig(objective_mode="quadratic", swept_collision=True))
    res_q = olc_q.run(env4, q0, qg)
    assert len(res_q.q_traj) > 10
    assert float(np.mean(res_q.per_step_compute_ms)) < 25.0


def test_comm_delay_stability():
    """Verify delay-tolerant gains prevent runaway oscillation under 1-step obs + act delay."""
    dist = DisturbanceConfig(payload_mass=1.0, obs_delay_steps=1, act_delay_steps=1)
    env, planner, bridge, q0, qg = _make_setup("gen3", "pillar", dist)
    olc_l1 = OLCController(planner, bridge, OLCConfig(objective_mode="l1_hinge", swept_collision=True))
    res = olc_l1.run(env, q0, qg)
    joint_len = float(np.sum(np.linalg.norm(env.cfg.wrap_joint_error(np.diff(res.q_traj, axis=0)), axis=1)))
    assert joint_len < 15.0, f"Excessive oscillation under comm_delay: joint_len={joint_len:.2f} rad"
