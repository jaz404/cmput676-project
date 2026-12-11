import numpy as np
from src.config import KINOVA_GEN3
from src.env import ObstacleSpec
from src.planning import CollisionBridge, TrajOptPlanner


def test_discrete_signed_distance_gradients():
    obs = [
        ObstacleSpec(name="pillar", shape="sphere", size=(0.10,), pos=(0.45, 0.0, 0.45)),
        ObstacleSpec(name="table_box", shape="box", size=(0.20, 0.25, 0.05), pos=(0.35, 0.25, 0.25)),
    ]
    bridge = CollisionBridge(KINOVA_GEN3, obstacles=obs, d_safe=0.03, d_check=0.45, max_pairs=12)
    q = KINOVA_GEN3.default_home.copy()
    pairs = bridge.query_discrete(q, include_self=True)
    assert len(pairs) > 0

    eps = 1e-5
    checked = 0
    for p in pairs[:4]:
        fd = np.zeros(KINOVA_GEN3.n_dof)
        for j in range(KINOVA_GEN3.n_dof):
            qp = q.copy(); qp[j] += eps
            qm = q.copy(); qm[j] -= eps
            pp = bridge.query_discrete(qp, include_self=True, d_limit=0.6)
            pm = bridge.query_discrete(qm, include_self=True, d_limit=0.6)
            dp = [x.distance for x in pp if {x.link_a, x.link_b} == {p.link_a, p.link_b}]
            dm = [x.distance for x in pm if {x.link_a, x.link_b} == {p.link_a, p.link_b}]
            if dp and dm:
                fd[j] = (dp[0] - dm[0]) / (2.0 * eps)
        err = float(np.linalg.norm(fd - p.jac_sd))
        assert err < 1e-3, f"Gradient mismatch for {(p.link_a, p.link_b)}: {err}"
        checked += 1
    assert checked >= 2


def test_swept_volume_catches_thin_obstacle_between_waypoints():
    # Thin wall along y=0 placed between two collision-free waypoints on opposite sides
    thin_wall = ObstacleSpec(name="thin_wall", shape="box", size=(0.18, 0.008, 0.25), pos=(0.40, 0.0, 0.45))
    bridge = CollisionBridge(KINOVA_GEN3, obstacles=[thin_wall], d_safe=0.02, d_check=0.35, max_pairs=12)

    q_left = KINOVA_GEN3.default_home.copy()
    q_left[0] = -0.6
    q_right = KINOVA_GEN3.default_home.copy()
    q_right[0] = 0.6

    d_left = min(p.distance for p in bridge.query_discrete(q_left, include_self=False))
    d_right = min(p.distance for p in bridge.query_discrete(q_right, include_self=False))
    assert d_left > 0.05 and d_right > 0.05

    swept_pairs = bridge.query_swept(q_left, q_right, include_self=False)
    wall_hits = [p for p in swept_pairs if p.link_b == "thin_wall"]
    assert len(wall_hits) > 0
    assert min(p.distance for p in wall_hits) < 0.01


def test_trajopt_planner_produces_collision_free_trajectory():
    obs = [ObstacleSpec(name="pillar", shape="sphere", size=(0.10,), pos=(0.45, 0.0, 0.45))]
    planner = TrajOptPlanner(KINOVA_GEN3, obstacles=obs, control_dt=0.01)

    q_start = KINOVA_GEN3.default_home.copy(); q_start[0] = -0.6
    q_goal = KINOVA_GEN3.default_home.copy(); q_goal[0] = 0.6
    plan = planner.plan_to_joint_goal(q_start, q_goal)
    assert plan.successful, plan.message
    assert len(plan.qs) > 50

    bridge = CollisionBridge(KINOVA_GEN3, obstacles=obs, d_safe=0.02, d_check=0.25)
    min_sd = min(
        min((p.distance for p in bridge.query_discrete(q, include_self=False)), default=1.0)
        for q in plan.qs[::5]
    )
    assert min_sd > 0.0, f"TrajOpt trajectory collided with obstacle: min_sd={min_sd}"
