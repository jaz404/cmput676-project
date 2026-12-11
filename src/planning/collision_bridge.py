"""Bridge between Tesseract Discrete/Continuous contact managers and OLC Jacobians.

Works for any Robot (Franka Panda with fixed open gripper, Kinova Gen3, etc.)
and attaches obstacles on `robot_cfg.base_frame`.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from tesseract_robotics.planning import Pose
from tesseract_robotics.tesseract_collision import (
    ContactRequest,
    ContactResultMap,
    ContactResultVector,
    ContactTestType_ALL,
)
from tesseract_robotics.tesseract_common import CollisionMarginData, Isometry3d

from src.disturbances import ObstacleSpec
from src.planning.trajopt_planner import _quat_wxyz_to_xyzw, add_obstacles_to_robot
from src.robots import Robot


@dataclass
class ContactPairInfo:
    """Linearized contact geometry & Jacobian for one link-obstacle or link-link pair."""

    link_a: str
    link_b: str
    is_self_collision: bool
    distance: float         # Signed distance sd_m (negative = penetration)
    normal_out: np.ndarray  # (3,) unit vector: moving link_a along +normal_out increases distance
    p_a_world: np.ndarray   # (3,) closest point on link_a in world frame
    p_b_world: np.ndarray   # (3,) closest point on link_b in world frame
    jac_pos: np.ndarray     # (3, n_dof) effective 3D point Jacobian
    jac_sd: np.ndarray      # (n_dof,) grad_q sd_m(q) = normal_out^T @ jac_pos


class CollisionBridge:
    """Queries Tesseract Discrete/Continuous contact managers and computes TrajOpt Jacobians."""

    def __init__(
        self,
        robot_cfg: Robot,
        obstacles: list[ObstacleSpec] | None = None,
        d_safe: float = 0.03,
        d_check: float = 0.25,
        max_pairs: int = 8,
    ) -> None:
        self.cfg = robot_cfg
        self.obstacles = list(obstacles or [])
        self.obstacle_names = {obs.name for obs in self.obstacles}
        self.d_safe = float(d_safe)
        self.d_check = float(d_check)
        self.max_pairs = int(max_pairs)

        self.robot = self.cfg.load_tesseract_robot()
        if self.obstacles:
            add_obstacles_to_robot(self.robot, self.obstacles, parent_link=self.cfg.base_frame)

        self.joint_names = list(self.cfg.joints)
        self._fixed_names = list(self.cfg.tesseract_fixed.keys())
        self._fixed_vals = np.array([self.cfg.tesseract_fixed[k] for k in self._fixed_names], dtype=float)
        self._all_joint_names = self.joint_names + self._fixed_names

        self.active_links = set(self.robot.env.getActiveLinkNames())
        self.kin_group = self.robot.env.getKinematicGroup(self.cfg.group_name)
        self.kin_links = set(self.kin_group.getLinkNames())
        self.state_solver = self.robot.env.getStateSolver()

        self.discrete_cm = self.robot.env.getDiscreteContactManager()
        self.discrete_cm.setActiveCollisionObjects(list(self.active_links))
        self.discrete_cm.setCollisionMarginData(CollisionMarginData(self.d_check))

        self.continuous_cm = self.robot.env.getContinuousContactManager()
        self.continuous_cm.setActiveCollisionObjects(list(self.active_links))
        self.continuous_cm.setCollisionMarginData(CollisionMarginData(self.d_check))
        self._cast_collision_links = [
            name for name in self.continuous_cm.getCollisionObjects() if name in self.active_links
        ]
        self._discrete_robot_links = [
            name
            for name in self.discrete_cm.getCollisionObjects()
            if name in self.active_links or name == self.cfg.base_frame
        ]
        self._obs_transforms: dict[str, Isometry3d] = {
            obs.name: Isometry3d(
                Pose.from_xyz_quat(list(obs.pos), _quat_wxyz_to_xyzw(obs.quat)).matrix
            )
            for obs in self.obstacles
        }

    def _get_state(self, q_arr: np.ndarray):
        if self._fixed_names:
            full_q = np.concatenate([q_arr, self._fixed_vals])
            return self.state_solver.getState(self._all_joint_names, full_q)
        return self.state_solver.getState(self.joint_names, q_arr)

    def _calc_point_jacobian(self, q_arr: np.ndarray, link_name: str, state, p_world: np.ndarray) -> np.ndarray | None:
        """Compute 3 x n_dof translational Jacobian for `p_world` attached to `link_name`.

        Falls back to `tcp_frame` when `link_name` is a rigidly attached end-effector child
        (e.g. Panda fingers) not directly in the arm kinematic chain.
        """
        jac_link = link_name if link_name in self.kin_links else self.cfg.tcp_frame
        if jac_link not in state.link_transforms:
            return None
        T_link = state.link_transforms[jac_link].matrix
        p_local = self._world_to_local_point(T_link, p_world)
        return self.kin_group.calcJacobianWithPoint(q_arr, jac_link, p_local)[:3, :]

    def update_obstacles(self, obstacle_poses: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
        """Sync moving obstacle transforms into the discrete and continuous contact managers."""
        for name, (pos, quat_wxyz) in obstacle_poses.items():
            if name not in self.obstacle_names:
                continue
            iso = Isometry3d(
                Pose.from_xyz_quat(
                    [float(v) for v in pos],
                    _quat_wxyz_to_xyzw(quat_wxyz),
                ).matrix
            )
            self._obs_transforms[name] = iso
            self.discrete_cm.setCollisionObjectsTransform(name, iso)
            self.continuous_cm.setCollisionObjectsTransform(name, iso)

    @staticmethod
    def _world_to_local_point(T_world_link: np.ndarray, p_world: np.ndarray) -> np.ndarray:
        R = T_world_link[:3, :3]
        t = T_world_link[:3, 3]
        return R.T @ (p_world - t)

    def _build_pair_info(
        self,
        c,
        q_a: np.ndarray,
        state_a,
        q_b: np.ndarray | None = None,
        state_b=None,
        alpha: float = 1.0,
        include_self: bool = True,
    ) -> ContactPairInfo | None:
        l0, l1 = c.link_names[0], c.link_names[1]
        is_obs_0 = l0 in self.obstacle_names
        is_obs_1 = l1 in self.obstacle_names
        is_self = (not is_obs_0) and (not is_obs_1)

        if is_self and not include_self:
            return None
        # Ignore fixed base link vs obstacles
        if (l0 == self.cfg.base_frame and is_obs_1) or (l1 == self.cfg.base_frame and is_obs_0):
            return None

        p0_world = np.asarray(c.nearest_points[0], dtype=float)
        p1_world = np.asarray(c.nearest_points[1], dtype=float)
        normal = np.asarray(c.normal, dtype=float)  # link_names[0] -> link_names[1]

        if is_obs_1:
            rob_link, other_link = l0, l1
            p_rob_world, p_other_world = p0_world, p1_world
            normal_out = -normal
        elif is_obs_0:
            rob_link, other_link = l1, l0
            p_rob_world, p_other_world = p1_world, p0_world
            normal_out = normal
        else:
            rob_link, other_link = l0, l1
            p_rob_world, p_other_world = p0_world, p1_world
            normal_out = -normal

        n_norm = np.linalg.norm(normal_out)
        if n_norm < 1e-9:
            return None
        normal_out = normal_out / n_norm

        J_a = self._calc_point_jacobian(q_a, rob_link, state_a, p_rob_world)
        if J_a is None:
            return None

        if is_self:
            if other_link in self.active_links:
                J_other = self._calc_point_jacobian(q_a, other_link, state_a, p_other_world)
                J_eff = J_a - J_other if J_other is not None else J_a
            else:
                J_eff = J_a
        elif q_b is not None and state_b is not None and alpha < 1.0:
            J_b = self._calc_point_jacobian(q_b, rob_link, state_b, p_rob_world)
            J_eff = (alpha * J_a + (1.0 - alpha) * J_b) if J_b is not None else J_a
        else:
            J_eff = J_a

        jac_sd = normal_out @ J_eff
        return ContactPairInfo(
            link_a=rob_link,
            link_b=other_link,
            is_self_collision=is_self,
            distance=float(c.distance),
            normal_out=normal_out,
            p_a_world=p_rob_world,
            p_b_world=p_other_world,
            jac_pos=J_eff,
            jac_sd=jac_sd,
        )

    def query_discrete(
        self,
        q: np.ndarray,
        include_self: bool = True,
        d_limit: float | None = None,
    ) -> list[ContactPairInfo]:
        """Query discrete signed distances & Jacobians for pairs within d_check."""
        q_arr = np.asarray(q, dtype=float)
        state = self._get_state(q_arr)
        for name in self._discrete_robot_links:
            if name in state.link_transforms:
                self.discrete_cm.setCollisionObjectsTransform(name, state.link_transforms[name])
        for obs_name, iso in self._obs_transforms.items():
            self.discrete_cm.setCollisionObjectsTransform(obs_name, iso)

        results = ContactResultMap()
        self.discrete_cm.contactTest(results, ContactRequest(ContactTestType_ALL))
        rv = ContactResultVector()
        results.flattenMoveResults(rv)

        thresh = self.d_check if d_limit is None else float(d_limit)
        pairs: list[ContactPairInfo] = []
        for i in range(len(rv)):
            c = rv[i]
            if c.distance > thresh:
                continue
            info = self._build_pair_info(c, q_arr, state, include_self=include_self)
            if info is not None:
                pairs.append(info)

        pairs.sort(key=lambda p: p.distance)
        return pairs[: self.max_pairs]

    def query_swept(
        self,
        q_prev: np.ndarray,
        q_curr: np.ndarray,
        include_self: bool = True,
        d_limit: float | None = None,
    ) -> list[ContactPairInfo]:
        """Query swept-volume continuous collision between q_prev and q_curr (TrajOpt Sec. V)."""
        q0 = np.asarray(q_prev, dtype=float)
        q1 = np.asarray(q_curr, dtype=float)
        s0 = self._get_state(q0)
        s1 = self._get_state(q1)
        for name in self._cast_collision_links:
            self.continuous_cm.setCollisionObjectsTransformCast(
                name, s0.link_transforms[name], s1.link_transforms[name]
            )
        for obs_name, iso in self._obs_transforms.items():
            self.continuous_cm.setCollisionObjectsTransform(obs_name, iso)

        results = ContactResultMap()
        self.continuous_cm.contactTest(results, ContactRequest(ContactTestType_ALL))
        rv = ContactResultVector()
        results.flattenMoveResults(rv)

        thresh = self.d_check if d_limit is None else float(d_limit)
        pairs: list[ContactPairInfo] = []
        for i in range(len(rv)):
            c = rv[i]
            if c.distance > thresh:
                continue
            l0, l1 = c.link_names[0], c.link_names[1]
            rob_link = l0 if l1 in self.obstacle_names or l0 in self.active_links else l1
            p_swept = np.asarray(c.nearest_points[0] if rob_link == l0 else c.nearest_points[1], dtype=float)
            p_pos0 = np.asarray(s0.link_transforms[rob_link].translation, dtype=float)
            p_pos1 = np.asarray(s1.link_transforms[rob_link].translation, dtype=float)
            d0 = float(np.linalg.norm(p_pos0 - p_swept))
            d1 = float(np.linalg.norm(p_pos1 - p_swept))
            alpha = d1 / (d0 + d1) if (d0 + d1) > 1e-8 else 0.5
            info = self._build_pair_info(
                c, q0, s0, q_b=q1, state_b=s1, alpha=alpha, include_self=include_self
            )
            if info is not None:
                pairs.append(info)

        pairs.sort(key=lambda p: p.distance)
        return pairs[: self.max_pairs]
