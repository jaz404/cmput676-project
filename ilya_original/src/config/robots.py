from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
from tesseract_robotics.planning import Robot

MODELS_DIR = Path(__file__).resolve().parent.parent / "env" / "models"


@dataclass(frozen=True)
class RobotConfig:
    """Arm-agnostic configuration pairing a Tesseract URDF/SRDF with a MuJoCo MJCF."""

    name: str
    n_dof: int
    group_name: str
    base_link: str
    tcp_frame: str
    mjcf_site: str
    mjcf_path: Path
    urdf_path: Path | None
    srdf_path: Path | None
    tesseract_support_name: str | None
    continuous_joint_mask: tuple[bool, ...]
    joint_lower: np.ndarray
    joint_upper: np.ndarray
    vel_limits: np.ndarray
    acc_limits: np.ndarray
    torque_limits: np.ndarray
    default_home: np.ndarray
    payload_body_name: str
    default_force_body: str

    def wrap_joint_error(self, dq: np.ndarray) -> np.ndarray:
        """Wrap continuous joint position differences into (-pi, pi]."""
        out = np.asarray(dq, dtype=float).copy()
        mask = np.asarray(self.continuous_joint_mask, dtype=bool)
        if np.any(mask):
            out[..., mask] = (out[..., mask] + np.pi) % (2.0 * np.pi) - np.pi
        return out

    def load_tesseract_robot(self) -> Robot:
        """Instantiate the Tesseract Robot corresponding to this configuration."""
        if self.urdf_path is not None and self.srdf_path is not None:
            return Robot.from_urdf(str(self.urdf_path), str(self.srdf_path))
        if self.tesseract_support_name is not None:
            return Robot.from_tesseract_support(self.tesseract_support_name)
        raise ValueError(f"RobotConfig '{self.name}' lacks URDF/SRDF or support name")


_GEN3_DIR = MODELS_DIR / "kinova_gen3"

KINOVA_GEN3 = RobotConfig(
    name="kinova_gen3",
    n_dof=7,
    group_name="manipulator",
    base_link="base_link",
    tcp_frame="end_effector_link",
    mjcf_site="pinch_site",
    mjcf_path=_GEN3_DIR / "gen3_torque.xml",
    urdf_path=_GEN3_DIR / "gen3.urdf",
    srdf_path=_GEN3_DIR / "gen3.srdf",
    tesseract_support_name=None,
    continuous_joint_mask=(True, False, True, False, True, False, True),
    joint_lower=np.array([-2 * np.pi, -2.24, -2 * np.pi, -2.57, -2 * np.pi, -2.09, -2 * np.pi]),
    joint_upper=np.array([2 * np.pi, 2.24, 2 * np.pi, 2.57, 2 * np.pi, 2.09, 2 * np.pi]),
    vel_limits=np.array([1.3963, 1.3963, 1.3963, 1.3963, 1.2218, 1.2218, 1.2218]),
    acc_limits=np.array([2.5, 2.5, 2.5, 2.5, 3.0, 3.0, 3.0]),
    torque_limits=np.array([105.0, 105.0, 105.0, 105.0, 52.0, 52.0, 52.0]),
    default_home=np.array([0.0, 0.26179939, np.pi, -2.26892803, 0.0, 0.95993109, np.pi / 2]),
    payload_body_name="payload_mount",
    default_force_body="bracelet_link",
)

ROBOT_REGISTRY: dict[str, RobotConfig] = {
    "kinova_gen3": KINOVA_GEN3,
}


def get_robot_config(name: str) -> RobotConfig:
    if name not in ROBOT_REGISTRY:
        raise KeyError(f"Unknown robot '{name}'. Available: {list(ROBOT_REGISTRY)}")
    return ROBOT_REGISTRY[name]
