import numpy as np
from src.config import KINOVA_GEN3
from src.env import DisturbanceConfig, ExternalForceSpec, MujocoArmEnv, ObstacleSpec


def test_fk_and_rotation_parity():
    t_robot = KINOVA_GEN3.load_tesseract_robot()
    env = MujocoArmEnv(KINOVA_GEN3, control_dt=0.01)

    rng = np.random.default_rng(123)
    for _ in range(20):
        q = rng.uniform(
            np.maximum(KINOVA_GEN3.joint_lower, -np.pi),
            np.minimum(KINOVA_GEN3.joint_upper, np.pi),
        )
        state = env.reset(q0=q)
        pose_t = t_robot.fk(KINOVA_GEN3.group_name, q)
        assert np.linalg.norm(state.ee_pos - np.asarray(pose_t.translation)) < 1e-10
        assert np.linalg.norm(state.ee_rot - np.asarray(pose_t.rotation)) < 1e-10


def test_zero_disturbance_inverse_dynamics_tracking():
    dt = 0.01
    env = MujocoArmEnv(KINOVA_GEN3, control_dt=dt)
    q0 = KINOVA_GEN3.default_home.copy()
    state = env.reset(q0=q0)

    amp = np.array([0.2, 0.15, 0.2, 0.15, 0.2, 0.15, 0.2])
    omega = 2.0 * np.pi * 0.5

    A0 = np.block([[np.eye(7), dt * np.eye(7)], [np.zeros((7, 7)), np.eye(7)]])
    B = np.vstack([0.5 * (dt**2) * np.eye(7), dt * np.eye(7)])
    K = -np.hstack([60.0 * np.eye(7), 15.0 * np.eye(7)])

    # Build discrete double-integrator reference consistent with ZOH acceleration
    T = 101
    qs = np.zeros((T, 7))
    dqs = np.zeros((T, 7))
    ddqs = np.zeros((T - 1, 7))
    qs[0] = q0
    for k in range(T - 1):
        ddqs[k] = amp * (omega**2) * np.cos(omega * k * dt)
        qs[k + 1] = qs[k] + dt * dqs[k] + 0.5 * (dt**2) * ddqs[k]
        dqs[k + 1] = dqs[k] + dt * ddqs[k]

    max_w_norm = 0.0
    max_q_err = 0.0
    x_prev = np.zeros(14)
    u_prev = np.zeros(7)

    for k in range(T - 1):
        x = np.concatenate([KINOVA_GEN3.wrap_joint_error(state.q - qs[k]), state.dq - dqs[k]])
        if k > 0:
            w = x - (A0 @ x_prev + B @ u_prev)
            max_w_norm = max(max_w_norm, float(np.linalg.norm(w)))

        u = K @ x
        state = env.step_accel(ddqs[k] + u)
        max_q_err = max(max_q_err, float(np.linalg.norm(state.q - qs[k + 1])))
        x_prev = x
        u_prev = u

    assert max_q_err < 3e-3, f"Expected tight nominal tracking, got {max_q_err}"
    assert max_w_norm < 3e-3, f"Expected near-zero disturbance, got {max_w_norm}"


def test_disturbance_injectors_and_moving_obstacle_collision():
    dt = 0.01
    # 1. Payload + external force produce measurable perturbation w
    dist_cfg = DisturbanceConfig(
        payload_mass=2.0,
        external_force=ExternalForceSpec(mode="sinusoidal", force_amplitude=15.0, freq_hz=1.0),
        obs_delay_steps=2,
        act_delay_steps=2,
    )
    moving_obs = ObstacleSpec(
        name="mover",
        shape="sphere",
        size=(0.08,),
        pos=(0.5, 0.0, 0.5),
        trajectory_fn=lambda t: (np.array([0.5 - 0.1 * t, 0.0, 0.5]), np.array([1.0, 0.0, 0.0, 0.0])),
    )
    env = MujocoArmEnv(KINOVA_GEN3, obstacles=[moving_obs], control_dt=dt, disturbance_cfg=dist_cfg)
    q0 = KINOVA_GEN3.default_home.copy()
    state0 = env.reset(q0=q0)

    # First 2 steps should return delayed initial observation
    for _ in range(2):
        tau = env.nominal_inverse_dynamics(state0.q, state0.dq, np.zeros(7))
        s = env.step(tau)
        assert np.allclose(s.q, q0)

    # Step further and check moving obstacle moved and arm deviated under payload+force
    for _ in range(25):
        tau = env.nominal_inverse_dynamics(s.q, s.dq, np.zeros(7))
        s = env.step(tau)
    assert s.obstacle_poses["mover"][0][0] < 0.49
    assert np.linalg.norm(s.q_true - q0) > 1e-3

    # 2. Direct obstacle overlap reports collision
    state_ee = env.reset(q0=q0)
    obs_at_ee = ObstacleSpec(name="hit", shape="sphere", size=(0.12,), pos=tuple(state_ee.ee_pos))
    env_hit = MujocoArmEnv(KINOVA_GEN3, obstacles=[obs_at_ee], control_dt=dt)
    s_hit = env_hit.reset(q0=q0)
    assert s_hit.in_collision
    assert s_hit.min_obstacle_dist < 0.0
