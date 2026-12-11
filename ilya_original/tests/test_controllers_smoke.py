import numpy as np
from src.config import KINOVA_GEN3
from src.control import (
    OLCConfig,
    OLCController,
    OfflinePidController,
    TrajOptReplanController,
)
from src.env import DisturbanceConfig, ExternalForceSpec, MujocoArmEnv, ObstacleSpec
from src.planning import CollisionBridge, TrajOptPlanner


def _make_setup(disturbance_cfg=None, obstacles=None):
    obs = obstacles or [
        ObstacleSpec(name="pillar", shape="sphere", size=(0.09,), pos=(0.45, 0.0, 0.45))
    ]
    dt = 0.02  # 50 Hz inner loop
    env = MujocoArmEnv(KINOVA_GEN3, obstacles=obs, control_dt=dt, disturbance_cfg=disturbance_cfg)
    planner = TrajOptPlanner(KINOVA_GEN3, obstacles=obs, control_dt=dt)
    bridge = CollisionBridge(KINOVA_GEN3, obstacles=obs, d_safe=0.03, d_check=0.25, max_pairs=6)
    q_start = KINOVA_GEN3.default_home.copy(); q_start[0] = -0.5
    q_goal = KINOVA_GEN3.default_home.copy(); q_goal[0] = 0.5
    return env, planner, bridge, q_start, q_goal


def test_controllers_smoke_and_timing():
    dist = DisturbanceConfig(
        payload_mass=1.5,
        external_force=ExternalForceSpec(mode="sinusoidal", force_amplitude=10.0, freq_hz=1.0),
    )

    # 1. Offline PID
    env1, planner1, bridge1, q0, qg = _make_setup(dist)
    res_pid = OfflinePidController(planner1).run(env1, q0, qg, collision_bridge=bridge1)
    assert len(res_pid.q_traj) > 10
    assert res_pid.total_task_time_s > res_pid.sim_time_s

    # 2. TrajOpt Replanning
    env2, planner2, bridge2, q0, qg = _make_setup(dist)
    res_rep = TrajOptReplanController(planner2, err_thresh=0.05).run(
        env2, q0, qg, collision_bridge=bridge2
    )
    assert len(res_rep.q_traj) > 10
    assert res_rep.total_task_time_s > 0.0

    # 3. OLC Quadratic (Alg. 2 trust region + swept collision)
    env3, planner3, bridge3, q0, qg = _make_setup(dist)
    olc_quad = OLCController(planner3, bridge3, OLCConfig(objective_mode="quadratic", swept_collision=True))
    res_olc_q = olc_quad.run(env3, q0, qg)
    assert len(res_olc_q.q_traj) > 10
    mean_ms = float(np.mean(res_olc_q.per_step_compute_ms))
    print(f"OLC quadratic mean step compute: {mean_ms:.2f} ms, collisions={res_olc_q.n_collisions}, min_clear={res_olc_q.min_clearance_m:.4f}")
    assert mean_ms < 25.0  # Keep inner-loop fast

    # 4. OLC L1 Hinge Ablation (discrete collision)
    env4, planner4, bridge4, q0, qg = _make_setup(dist)
    olc_l1 = OLCController(planner4, bridge4, OLCConfig(objective_mode="l1_hinge", swept_collision=False))
    res_olc_l1 = olc_l1.run(env4, q0, qg)
    assert len(res_olc_l1.q_traj) > 10
