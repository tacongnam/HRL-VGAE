import numpy as np
from typing import Any, Dict, List, Optional, Tuple, Union


def normalize_pareto_objectives(
    points: np.ndarray,
    cost_min: float,
    cost_max: float,
) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(1, -1)
    # AR is in [0,1]; f1 = 1 - AR
    f1 = 1.0 - pts[:, 0]
    # f2 = normalized cost (minimization)
    denom = float(cost_max) - float(cost_min)
    if denom < 0.0:
        raise ValueError("cost_max must be >= cost_min.")
    if denom <= 1e-12:
        f2 = np.zeros(len(pts))
    else:
        f2 = np.clip((pts[:, 1] - cost_min) / denom, 0.0, 1.0)
    return np.stack([f1, f2], axis=1)


def _make_weight_vectors(n: int = 101) -> np.ndarray:
    w = np.linspace(0.0, 1.0, n)
    return np.stack([w, 1.0 - w], axis=1)


def compute_r2(
    pareto_set_norm: np.ndarray,
    ideal_point: np.ndarray,
    n_weights: int = 101,
) -> float:
    if pareto_set_norm.shape[0] == 0:
        return float("inf")
    lambdas = _make_weight_vectors(n_weights)
    z = np.asarray(ideal_point, dtype=np.float64)
    total = 0.0
    for lam in lambdas:
        diffs = np.abs(pareto_set_norm - z)
        g = np.max(lam * diffs, axis=1)
        total += np.min(g)
    return float(total / len(lambdas))


def compute_igd_plus(
    pareto_set_norm: np.ndarray,
    reference_front_norm: np.ndarray,
) -> float:
    if reference_front_norm.shape[0] == 0 or pareto_set_norm.shape[0] == 0:
        return float("inf")
    total = 0.0
    for r in reference_front_norm:
        diff = pareto_set_norm - r
        contrib = np.sqrt(np.sum(np.maximum(diff, 0.0) ** 2, axis=1))
        total += np.min(contrib)
    return float(total / len(reference_front_norm))


def build_pareto_set_from_scan(scan_results: list) -> np.ndarray:
    if not scan_results:
        return np.empty((0, 2))
    if any(r.get("normalized_cost") is None for r in scan_results):
        raise ValueError("Pareto scans must include normalized_cost from fixed scenario references.")
    pts = np.array(
        [[r["acc_ratio"], r["normalized_cost"]] for r in scan_results],
        dtype=np.float64,
    )
    pts = np.unique(pts, axis=0)
    # non-dominated: maximize AR, minimize cost -> transform to minimization
    neg_ar = -pts[:, 0]
    cost = pts[:, 1]
    n = len(pts)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if neg_ar[j] <= neg_ar[i] and cost[j] <= cost[i] and (neg_ar[j] < neg_ar[i] or cost[j] < cost[i]):
                keep[i] = False
                break
    return pts[keep]


def build_empirical_reference_front(pareto_sets: List[np.ndarray]) -> np.ndarray:
    if not pareto_sets:
        return np.empty((0, 2))
    combined = np.concatenate([p for p in pareto_sets if len(p) > 0], axis=0)
    if len(combined) == 0:
        return np.empty((0, 2))
    combined = np.unique(combined, axis=0)
    neg_ar = -combined[:, 0]
    cost = combined[:, 1]
    n = len(combined)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if neg_ar[j] <= neg_ar[i] and cost[j] <= cost[i] and (neg_ar[j] < neg_ar[i] or cost[j] < cost[i]):
                keep[i] = False
                break
    return combined[keep]


def compute_hv_normalized(
    pareto_set_norm: np.ndarray,
    ref_point: np.ndarray = None,
) -> float:
    from utils.pareto import compute_hypervolume, non_dominated_2d_fast
    if pareto_set_norm.shape[0] == 0:
        return 0.0
    if ref_point is None:
        ref_point = np.array([1.1, 1.1])
    # For HV in minimization space, convert to maximization: negate
    pts_max = -pareto_set_norm
    ref_max = -np.asarray(ref_point)
    nd = non_dominated_2d_fast(pts_max)
    return compute_hypervolume(nd, ref_max)


def compute_additive_epsilon(approx: np.ndarray, ref: np.ndarray) -> float:
    """Additive epsilon indicator I_eps+(A, B) for minimization objectives."""
    a = np.asarray(approx, dtype=np.float64)
    b = np.asarray(ref, dtype=np.float64)
    if b.size == 0:
        return 0.0
    if a.size == 0:
        return float("inf")
    if a.ndim == 1:
        a = a.reshape(1, -1)
    if b.ndim == 1:
        b = b.reshape(1, -1)
    # diff[i, k, j] = a[k, j] - b[i, j]
    diff = a[None, :, :] - b[:, None, :]
    max_j = np.max(diff, axis=2)
    min_a = np.min(max_j, axis=1)
    return float(np.max(min_a))


def compute_eaf(
    runs: List[np.ndarray],
    grid_x: Optional[np.ndarray] = None,
    grid_y: Optional[np.ndarray] = None,
    n_grid: int = 50,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Empirical Attainment Function alpha_hat(z) over a 2D minimization grid."""
    if grid_x is None:
        grid_x = np.linspace(0.0, 1.0, n_grid, dtype=np.float64)
    if grid_y is None:
        grid_y = np.linspace(0.0, 1.0, n_grid, dtype=np.float64)
    if not runs:
        return grid_x, grid_y, np.zeros((len(grid_x), len(grid_y)), dtype=np.float64)

    gx = grid_x[:, None, None]
    gy = grid_y[None, :, None]
    attained_counts = np.zeros((len(grid_x), len(grid_y)), dtype=np.float64)
    for run_pts in runs:
        pts = np.asarray(run_pts, dtype=np.float64)
        if pts.size == 0:
            continue
        if pts.ndim == 1:
            pts = pts.reshape(1, -1)
        # exists a in A_k : a_0 <= z_0 and a_1 <= z_1
        cond = (pts[None, None, :, 0] <= gx) & (pts[None, None, :, 1] <= gy)
        attained_counts += np.any(cond, axis=2).astype(np.float64)
    return grid_x, grid_y, attained_counts / float(len(runs))


def compute_eaf_diff(
    runs_a: List[np.ndarray],
    runs_b: List[np.ndarray],
    grid_x: Optional[np.ndarray] = None,
    grid_y: Optional[np.ndarray] = None,
    n_grid: int = 50,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pairwise EAF difference: alpha_hat_A(z) - alpha_hat_B(z)."""
    gx, gy, eaf_a = compute_eaf(runs_a, grid_x=grid_x, grid_y=grid_y, n_grid=n_grid)
    _, _, eaf_b = compute_eaf(runs_b, grid_x=gx, grid_y=gy, n_grid=n_grid)
    return gx, gy, eaf_a - eaf_b


def compute_ttt(
    histories: List[List[Tuple[float, float]]],
    target: float,
    max_horizon: float,
    minimize: bool = True,
) -> Dict[str, Any]:
    """Time-to-Target (TTT) from timestamped quality histories [(t, val), ...]."""
    times = []
    attained = 0
    for hist in histories:
        t_hit = None
        for t_val, q_val in hist:
            if (q_val <= target) if minimize else (q_val >= target):
                t_hit = float(t_val)
                break
        if t_hit is not None:
            attained += 1
            times.append(t_hit)
        else:
            times.append(float(max_horizon))
    n = len(histories)
    arr = np.asarray(times, dtype=np.float64)
    return {
        "target": float(target),
        "max_horizon": float(max_horizon),
        "n_runs": n,
        "attained_count": attained,
        "attainment_prob": (attained / n) if n > 0 else 0.0,
        "times": times,
        "mean_time": float(np.mean(arr)) if n > 0 else float(max_horizon),
        "median_time": float(np.median(arr)) if n > 0 else float(max_horizon),
    }
