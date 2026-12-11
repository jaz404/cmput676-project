"""Obstacle and disturbance specifications shared between MuJoCo and Tesseract."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable
import numpy as np


@dataclass
class ObstacleSpec:
    """Obstacle specification shared between MuJoCo and Tesseract."""

    name: str
    shape: str  # "sphere", "box", "cylinder"
    size: tuple[float, ...]  # sphere:(r,), box:(hx,hy,hz), cylinder:(r,half_len)
    pos: tuple[float, float, float]
    quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)  # w, x, y, z
    rgba: tuple[float, float, float, float] = (0.85, 0.25, 0.2, 0.85)
    trajectory_fn: Callable[[float], tuple[np.ndarray, np.ndarray]] | None = None

    @property
    def is_moving(self) -> bool:
        return self.trajectory_fn is not None

    def pose_at(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        if self.trajectory_fn is not None:
            pos, quat = self.trajectory_fn(t)
            return np.asarray(pos, dtype=float), np.asarray(quat, dtype=float)
        return np.asarray(self.pos, dtype=float), np.asarray(self.quat, dtype=float)


@dataclass
class ExternalForceSpec:
    """External Cartesian wrench applied to a manipulator body in MuJoCo."""

    mode: str = "none"  # "none", "constant", "gaussian", "sinusoidal", "adversarial"
    force_amplitude: float = 0.0
    torque_amplitude: float = 0.0
    freq_hz: float = 1.0
    direction: tuple[float, float, float] = (0.0, 1.0, 0.0)
    target_body: str | None = None
    seed: int = 0

    def create_generator(self) -> np.random.Generator:
        return np.random.default_rng(self.seed)

    def sample_wrench(
        self,
        t: float,
        rng: np.random.Generator,
        vel_dir: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return 6D spatial wrench [fx, fy, fz, tx, ty, tz] in world frame."""
        wrench = np.zeros(6, dtype=float)
        if self.mode == "none" or (self.force_amplitude == 0.0 and self.torque_amplitude == 0.0):
            return wrench

        d = np.asarray(self.direction, dtype=float)
        d_norm = np.linalg.norm(d)
        u_dir = d / d_norm if d_norm > 1e-8 else np.array([0.0, 1.0, 0.0])

        if self.mode == "constant":
            wrench[:3] = self.force_amplitude * u_dir
            wrench[3:] = self.torque_amplitude * u_dir
        elif self.mode == "sinusoidal":
            s = np.sin(2.0 * np.pi * self.freq_hz * t)
            wrench[:3] = self.force_amplitude * s * u_dir
            wrench[3:] = self.torque_amplitude * s * u_dir
        elif self.mode == "gaussian":
            wrench[:3] = rng.normal(0.0, self.force_amplitude, size=3)
            wrench[3:] = rng.normal(0.0, self.torque_amplitude, size=3)
        elif self.mode == "adversarial":
            push_dir = u_dir if vel_dir is None else vel_dir
            nrm = np.linalg.norm(push_dir)
            push_dir = push_dir / nrm if nrm > 1e-8 else u_dir
            wrench[:3] = self.force_amplitude * push_dir
            wrench[3:] = self.torque_amplitude * push_dir
        else:
            raise ValueError(f"Unknown external force mode: {self.mode}")
        return wrench


@dataclass
class DisturbanceConfig:
    """Bundle of physical and communication disturbances for an evaluation episode."""

    payload_mass: float = 0.0
    payload_com_offset: tuple[float, float, float] = (0.0, 0.0, 0.03)
    external_force: ExternalForceSpec = field(default_factory=ExternalForceSpec)
    obs_delay_steps: int = 0
    act_delay_steps: int = 0


def build_disturbance_suite(seed: int = 0) -> dict[str, DisturbanceConfig]:
    """Return the standard disturbance regimes for evaluation."""
    return {
        "nominal": DisturbanceConfig(),
        "payload_1p5kg": DisturbanceConfig(payload_mass=1.5),
        "force_sinusoid": DisturbanceConfig(
            external_force=ExternalForceSpec(
                mode="sinusoidal",
                force_amplitude=12.0,
                freq_hz=1.2,
                direction=(1.0, 0.5, 0.2),
                seed=seed,
            )
        ),
        "force_gaussian": DisturbanceConfig(
            external_force=ExternalForceSpec(
                mode="gaussian",
                force_amplitude=10.0,
                seed=seed,
            )
        ),
        "force_adversarial": DisturbanceConfig(
            external_force=ExternalForceSpec(
                mode="adversarial",
                force_amplitude=12.0,
                direction=(-1.0, 0.0, -0.3),
                seed=seed,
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
                mode="sinusoidal",
                force_amplitude=10.0,
                freq_hz=1.0,
                direction=(1.0, 0.4, 0.0),
                seed=seed,
            ),
            obs_delay_steps=1,
            act_delay_steps=1,
        ),
    }
