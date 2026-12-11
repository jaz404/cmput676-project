from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from src.config.robots import RobotConfig
from src.env.disturbances import DisturbanceConfig, ExternalForceSpec, ObstacleSpec


@dataclass
class BenchmarkScenario:
    """Task definition: start/goal joint configs and static/dynamic obstacles."""

    name: str
    q_start: np.ndarray
    q_goal: np.ndarray
    obstacles: list[ObstacleSpec]
    description: str


def build_scenarios(cfg: RobotConfig) -> list[BenchmarkScenario]:
    home = cfg.default_home.copy()

    # Scenario A: Centerline pillar between start and goal (3D analog of [2] Sec. 5.1)
    q_a_start = home.copy(); q_a_start[0] = -0.55; q_a_start[1] = 0.35
    q_a_goal = home.copy(); q_a_goal[0] = 0.55; q_a_goal[1] = 0.35
    scen_a = BenchmarkScenario(
        name="centerline_pillar",
        q_start=q_a_start,
        q_goal=q_a_goal,
        obstacles=[
            ObstacleSpec(name="center_pillar", shape="sphere", size=(0.10,), pos=(0.43, 0.0, 0.44)),
        ],
        description="Reach around a central obstacle positioned along the straight-line path.",
    )

    # Scenario B: Narrow passage / shelf + side post requiring tight 3D clearance
    q_b_start = home.copy(); q_b_start[0] = -0.60; q_b_start[1] = 0.25; q_b_start[3] = -2.15
    q_b_goal = home.copy(); q_b_goal[0] = 0.60; q_b_goal[1] = 0.35; q_b_goal[3] = -2.00
    scen_b = BenchmarkScenario(
        name="narrow_passage",
        q_start=q_b_start,
        q_goal=q_b_goal,
        obstacles=[
            ObstacleSpec(name="low_post", shape="cylinder", size=(0.055, 0.16), pos=(0.40, -0.02, 0.20)),
            ObstacleSpec(name="overhead_beam", shape="box", size=(0.16, 0.22, 0.035), pos=(0.44, 0.02, 0.72)),
        ],
        description="Navigate between an upright post and an overhead shelf beam.",
    )

    # Scenario C: Dynamic obstacle crossing the nominal corridor mid-motion
    q_c_start = home.copy(); q_c_start[0] = -0.55; q_c_start[1] = 0.35
    q_c_goal = home.copy(); q_c_goal[0] = 0.55; q_c_goal[1] = 0.35
    scen_c = BenchmarkScenario(
        name="dynamic_sweeper",
        q_start=q_c_start,
        q_goal=q_c_goal,
        obstacles=[
            ObstacleSpec(
                name="sweeper",
                shape="sphere",
                size=(0.08,),
                pos=(0.68, -0.22, 0.44),
                trajectory_fn=lambda t: (
                    np.array([0.68 - 0.15 * min(t, 1.8), -0.22 + 0.15 * min(t, 1.8), 0.44]),
                    np.array([1.0, 0.0, 0.0, 0.0]),
                ),
            ),
        ],
        description="Moving sphere obstacle sweeping into the nominal corridor during execution.",
    )

    return [scen_a, scen_b, scen_c]


def build_disturbance_suite(seed: int = 0) -> dict[str, DisturbanceConfig]:
    """Return the disturbance regimes for evaluation."""
    return {
        "nominal": DisturbanceConfig(),
        "payload_1p5kg": DisturbanceConfig(payload_mass=1.5),
        "force_sinusoid": DisturbanceConfig(
            external_force=ExternalForceSpec(
                mode="sinusoidal", force_amplitude=12.0, freq_hz=1.2, direction=(1.0, 0.5, 0.2), target_body="forearm_link", seed=seed
            )
        ),
        "force_gaussian": DisturbanceConfig(
            external_force=ExternalForceSpec(
                mode="gaussian", force_amplitude=10.0, target_body="forearm_link", seed=seed
            )
        ),
        "force_adversarial": DisturbanceConfig(
            external_force=ExternalForceSpec(
                mode="adversarial", force_amplitude=12.0, direction=(-1.0, 0.0, -0.3), target_body="forearm_link", seed=seed
            )
        ),
        "comm_delay": DisturbanceConfig(
            payload_mass=1.0,
            obs_delay_steps=1,
            act_delay_steps=1,
        ),
        "combined_hard": DisturbanceConfig(
            payload_mass=1.2,
            external_force=ExternalForceSpec(
                mode="sinusoidal", force_amplitude=10.0, freq_hz=1.0, direction=(1.0, 0.4, 0.0), target_body="forearm_link", seed=seed
            ),
            obs_delay_steps=1,
            act_delay_steps=1,
        ),
    }
