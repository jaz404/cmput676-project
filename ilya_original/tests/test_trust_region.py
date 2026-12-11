import numpy as np
from scipy.optimize import minimize

from src.control.trust_region import solve_trust_region_max


def _brute_verify_trust_region(P: np.ndarray, p: np.ndarray, radius: float) -> float:
    d = len(p)

    def neg_obj(m):
        return -(float(m @ P @ m + p @ m))

    cons = {"type": "ineq", "fun": lambda m: radius**2 - float(m @ m)}
    best_val = -np.inf
    rng = np.random.default_rng(7)
    for _ in range(10):
        x0 = rng.normal(size=d)
        x0 = x0 / max(1.0, np.linalg.norm(x0)) * (0.5 * radius)
        res = minimize(neg_obj, x0, constraints=cons, method="SLSQP", options={"ftol": 1e-12, "maxiter": 300})
        x = res.x.copy()
        if np.linalg.norm(x) > radius:
            x = x * (radius / np.linalg.norm(x))
        val = float(x @ P @ x + p @ x)
        best_val = max(best_val, val)
    return best_val


def test_trust_region_indefinite_and_interior_and_hard_case():
    rng = np.random.default_rng(42)

    # 1. Random indefinite P matrices (typical in Alg. 2!)
    for _ in range(10):
        A = rng.normal(size=(8, 8))
        P = 0.5 * (A + A.T)
        p = rng.normal(size=8)
        R = 2.5
        m = solve_trust_region_max(P, p, R)
        assert np.linalg.norm(m) <= R + 1e-9
        val = float(m @ P @ m + p @ m)
        ref_val = _brute_verify_trust_region(P, p, R)
        assert val >= ref_val - 1e-5, f"Secular solver suboptimal: {val} vs {ref_val}"

    # 2. Negative definite P with interior optimum
    P_nd = -np.diag([2.0, 4.0, 6.0, 8.0])
    p_small = np.array([0.4, -0.8, 0.6, -0.4])
    m_int = solve_trust_region_max(P_nd, p_small, 5.0)
    m_exact = -np.linalg.solve(2.0 * P_nd, p_small)
    assert np.allclose(m_int, m_exact, atol=1e-9)

    # 3. Hard case: P has repeated top eigenvalue (H has repeated lam_min) and p orthogonal to it
    P_hc = np.diag([3.0, 3.0, -1.0, -2.0])
    p_hc = np.array([0.0, 0.0, 0.5, -0.5])
    m_hc = solve_trust_region_max(P_hc, p_hc, 2.0)
    assert np.isclose(np.linalg.norm(m_hc), 2.0, atol=1e-8)
    val_hc = float(m_hc @ P_hc @ m_hc + p_hc @ m_hc)
    ref_hc = _brute_verify_trust_region(P_hc, p_hc, 2.0)
    assert val_hc >= ref_hc - 1e-6
