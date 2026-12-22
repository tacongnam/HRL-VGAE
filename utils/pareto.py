import random
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
from config import Config


def dominates(a: np.ndarray, b: np.ndarray) -> bool:
    return bool((a[0] >= b[0] and a[1] >= b[1]) and (a[0] > b[0] or a[1] > b[1]))


def non_dominated_2d_fast(points: np.ndarray) -> np.ndarray:
    n = points.shape[0]
    if n <= 1:
        return points
    order = np.lexsort((-points[:, 1], -points[:, 0]))
    pts = points[order]
    keep = np.zeros(n, dtype=bool)
    max_y = -np.inf
    for i in range(n):
        y = pts[i, 1]
        if y > max_y:
            keep[i] = True
            max_y = y
    return pts[keep]


def non_dominated_indices(points: np.ndarray) -> List[int]:
    n = points.shape[0]
    if n <= 1:
        return list(range(n))
    order = np.lexsort((-points[:, 1], -points[:, 0]))
    pts = points[order]
    survivors = []
    max_y = -np.inf
    for idx, (_, y) in enumerate(pts):
        if y > max_y:
            survivors.append(order[idx])
            max_y = y
    return sorted(survivors)


def non_dominated(vectors: List[np.ndarray]) -> List[np.ndarray]:
    if not vectors:
        return []
    pts = np.asarray(vectors, dtype=np.float64)
    if pts.ndim == 1:
        return [vectors[0]]
    if len(vectors) == 1:
        return vectors
    res = non_dominated_2d_fast(pts)
    return [res[i] for i in range(res.shape[0])]


def _hv_2d(points: np.ndarray, ref: np.ndarray) -> float:
    order = np.argsort(-points[:, 0])
    pts = points[order]
    hv = 0.0
    prev_y = ref[1]
    for i in range(pts.shape[0]):
        y = pts[i, 1]
        if y > prev_y:
            hv += (pts[i, 0] - ref[0]) * (y - prev_y)
            prev_y = y
    return float(hv)


def compute_hypervolume(points: np.ndarray, reference_point: np.ndarray) -> float:
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(1, -1)
    ref = np.asarray(reference_point, dtype=np.float64)
    valid_mask = (pts[:, 0] > ref[0]) & (pts[:, 1] > ref[1])
    pts = pts[valid_mask]
    if pts.shape[0] == 0:
        return 0.0
    return _hv_2d(pts, ref)


def hypervolume_contribution(points: np.ndarray, idx: int, reference_point: np.ndarray) -> float:
    hv_all = compute_hypervolume(points, reference_point)
    pts_without = np.delete(points, idx, axis=0)
    if pts_without.shape[0] == 0:
        return hv_all
    return hv_all - compute_hypervolume(pts_without, reference_point)


def prune_by_hypervolume_fast(points: np.ndarray, max_size: int, reference_point: np.ndarray) -> np.ndarray:
    if points.shape[0] <= max_size:
        return points
    pts = points.copy()
    ref = np.asarray(reference_point, dtype=np.float64)
    while pts.shape[0] > max_size:
        n = pts.shape[0]
        hv_all = _hv_2d(pts[(pts[:, 0] > ref[0]) & (pts[:, 1] > ref[1])], ref)
        min_c = np.inf
        min_i = 0
        for i in range(n):
            sub = np.delete(pts, i, axis=0)
            sub_valid = sub[(sub[:, 0] > ref[0]) & (sub[:, 1] > ref[1])]
            c = hv_all - (_hv_2d(sub_valid, ref) if sub_valid.shape[0] > 0 else 0.0)
            if c < min_c:
                min_c = c
                min_i = i
        pts = np.delete(pts, min_i, axis=0)
    return pts


def prune_by_hypervolume(
    vectors: List[np.ndarray], max_size: int, reference_point: np.ndarray
) -> List[np.ndarray]:
    if not vectors:
        return []
    pts = non_dominated_2d_fast(np.asarray(vectors, dtype=np.float64))
    res = prune_by_hypervolume_fast(pts, max_size, reference_point)
    return [res[i] for i in range(res.shape[0])]


def hv_score_for_action(q_vectors: List[np.ndarray], reference_point: np.ndarray) -> float:
    if not q_vectors:
        return 0.0
    pts = np.asarray(q_vectors, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(1, -1)
    pts_nd = non_dominated_2d_fast(pts)
    return compute_hypervolume(pts_nd, reference_point)


def select_by_hypervolume(
    q_sets: List[List[np.ndarray]],
    valid_mask: np.ndarray,
    reference_point: np.ndarray,
    tie_break_rng: Optional[random.Random] = None,
) -> int:
    valid_indices = np.flatnonzero(valid_mask)
    if valid_indices.size == 0:
        raise ValueError("No valid action available")
    if valid_indices.size == 1:
        return int(valid_indices[0])
    hv_scores = np.array(
        [hv_score_for_action(q_sets[i], reference_point) for i in valid_indices],
        dtype=np.float64,
    )
    best_hv = np.max(hv_scores)
    tied = valid_indices[hv_scores >= best_hv - 1e-12]
    if len(tied) == 1:
        return int(tied[0])
    best_cost = -np.inf
    best_tied = tied[0]
    for idx in tied:
        if q_sets[idx]:
            mco = float(np.mean([v[0] for v in q_sets[idx]]))
            if mco > best_cost:
                best_cost = mco
                best_tied = idx
    cost_winners = [
        idx
        for idx in tied
        if q_sets[idx] and abs(float(np.mean([v[0] for v in q_sets[idx]])) - best_cost) < 1e-12
    ]
    if not cost_winners:
        cost_winners = list(tied)
    if len(cost_winners) == 1:
        return int(cost_winners[0])
    rng = tie_break_rng or random.Random(42)
    return int(rng.choice(cost_winners))


def build_target_q_set_fast(
    r_vec: np.ndarray,
    cand_q_matrix: np.ndarray,
    gamma: float,
    max_size: int,
    reference_point: np.ndarray,
    done: bool = False,
) -> np.ndarray:
    if done or cand_q_matrix.size == 0:
        return r_vec.reshape(1, -1)
    nd_next = non_dominated_2d_fast(cand_q_matrix)
    targets = r_vec + gamma * nd_next
    targets_nd = non_dominated_2d_fast(targets)
    if targets_nd.shape[0] > max_size:
        return prune_by_hypervolume_fast(targets_nd, max_size, reference_point)
    return targets_nd


def build_target_q_set(
    reward_vec: np.ndarray,
    next_q_sets: List[List[np.ndarray]],
    gamma: float,
    max_size: int,
    reference_point: np.ndarray,
    done: bool = False,
) -> List[np.ndarray]:
    r = np.asarray(reward_vec, dtype=np.float64)
    if done or not next_q_sets:
        return [r]
    all_next = [q for qs in next_q_sets for q in qs if len(q) > 0]
    if not all_next:
        return [r]
    pts = np.asarray(all_next, dtype=np.float64)
    res = build_target_q_set_fast(r, pts, gamma, max_size, reference_point, done=done)
    return [res[i] for i in range(res.shape[0])]


class ParetoArchive:
    def __init__(self, max_size: int = 200):
        self.max_size = max_size
        self._entries: List[Dict[str, Any]] = []

    def __len__(self) -> int:
        return len(self._entries)

    def add(self, obj: np.ndarray, **metadata) -> bool:
        obj = np.asarray(obj, dtype=np.float64)
        for e in self._entries:
            if dominates(e["obj"], obj):
                return False
        self._entries = [e for e in self._entries if not dominates(obj, e["obj"])]
        self._entries.append({"obj": obj.copy(), **metadata})
        if len(self._entries) > self.max_size:
            self._prune_by_crowding()
        return True

    def _prune_by_crowding(self):
        if len(self._entries) <= 1:
            return
        objs = np.array([e["obj"] for e in self._entries])
        n, m = objs.shape
        crowd = np.zeros(n)
        for k in range(m):
            col = objs[:, k]
            order = np.argsort(col)
            range_k = col[order[-1]] - col[order[0]]
            if range_k < 1e-12:
                continue
            crowd[order[0]] = np.inf
            crowd[order[-1]] = np.inf
            for r in range(1, n - 1):
                crowd[order[r]] += (col[order[r + 1]] - col[order[r - 1]]) / range_k
        self._entries.pop(int(np.argmin(crowd)))

    def get_front(self) -> List[Dict[str, Any]]:
        return list(self._entries)

    def summary(self) -> str:
        if not self._entries:
            return "ParetoArchive(empty)"
        objs = np.array([e["obj"] for e in self._entries])
        return f"ParetoArchive(size={len(self._entries)}, obj0=[{objs[:,0].min():.3f},{objs[:,0].max():.3f}], obj1=[{objs[:,1].min():.3f},{objs[:,1].max():.3f}])"


class ParetoScalarizer:
    def __init__(self, cfg: Config, controller: Optional[Any] = None):
        from utils.preference_controller import AdaptivePreferenceController

        self.cfg = cfg
        self.controller = controller if controller is not None else AdaptivePreferenceController(
            cfg.pareto,
            seed=cfg.train.seed,
            validate_targets=False,
        )
        self.utopia_accept = 1.0
        self.utopia_cost = 1.0
        self.nadir_accept = -float(cfg.pareto.failure_penalty_cost)
        self.nadir_cost = -float(cfg.pareto.failure_penalty_success)
        self._rho = float(cfg.pareto.chebyshev_rho)
        self._eps = float(getattr(cfg.pareto, "chebyshev_eps", 1e-6))

    @property
    def w_accept(self) -> float:
        return self.controller.w_acc

    @w_accept.setter
    def w_accept(self, value: float):
        self.controller.set_weight(value)

    @property
    def w_cost(self) -> float:
        return self.controller.w_cost

    @w_cost.setter
    def w_cost(self, value: float):
        self.controller.set_weight(1.0 - float(value))

    def update_utopia(self, r_accept: float, r_cost: float):
        m = self.cfg.pareto.utopia_momentum
        self.utopia_accept = (
            max(self.utopia_accept, r_accept)
            if r_accept > self.utopia_accept
            else m * self.utopia_accept + (1.0 - m) * r_accept
        )
        self.utopia_cost = (
            max(self.utopia_cost, r_cost)
            if r_cost > self.utopia_cost
            else m * self.utopia_cost + (1.0 - m) * r_cost
        )
        self.nadir_accept = min(self.nadir_accept, r_accept)
        self.nadir_cost = min(self.nadir_cost, r_cost)

    def utopia_vector(self) -> np.ndarray:
        return np.array([self.utopia_accept, self.utopia_cost], dtype=np.float64)

    def nadir_vector(self) -> np.ndarray:
        return np.array([self.nadir_accept, self.nadir_cost], dtype=np.float64)

    def scalarize(self, r_accept: float, r_cost: float, w_accept: float, w_cost: float) -> float:
        q = np.array([[r_accept, r_cost]], dtype=np.float64)
        w = np.array([w_accept, w_cost], dtype=np.float64)
        return float(
            self.scalarize_q(
                q,
                w,
                utopia=self.utopia_vector(),
                nadir=self.nadir_vector(),
                rho=self._rho,
                eps=self._eps,
            )[0]
        )

    @staticmethod
    def scalarize_q(
        q_vecs: np.ndarray,
        pareto_w: np.ndarray,
        utopia: Optional[np.ndarray] = None,
        nadir: Optional[np.ndarray] = None,
        rho: float = 0.05,
        eps: float = 1e-6,
    ) -> np.ndarray:
        q = np.asarray(q_vecs, dtype=np.float64)
        if q.ndim == 1:
            q = q.reshape(1, -1)
        if q.shape[1] != 2:
            raise ValueError("Chebyshev scalarization requires 2D reward vectors.")
        w = np.asarray(pareto_w, dtype=np.float64).reshape(1, 2)
        z_star = np.array([1.0, 1.0], dtype=np.float64) if utopia is None else np.asarray(utopia, dtype=np.float64)
        z_nad = np.array([-1.0, -1.0], dtype=np.float64) if nadir is None else np.asarray(nadir, dtype=np.float64)
        z_star = np.maximum(z_star, np.max(q, axis=0))
        z_nad = np.minimum(z_nad, np.min(q, axis=0))
        denom = np.maximum(eps, z_star - z_nad)
        q_normalized = (q - z_nad) / denom
        utopia_normalized = (z_star - z_nad) / denom
        delta = w * (utopia_normalized - q_normalized)
        return -(np.max(delta, axis=1) + rho * np.sum(delta, axis=1))

    def chebyshev_scalarize_q(self, q_vecs: np.ndarray, pareto_w: np.ndarray) -> np.ndarray:
        return self.scalarize_q(
            q_vecs,
            pareto_w,
            utopia=self.utopia_vector(),
            nadir=self.nadir_vector(),
            rho=self._rho,
            eps=self._eps,
        )

    def adapt_weights(
        self,
        recent_accept_ratio: float,
        recent_cost_per_accepted: Optional[float] = None,
        accepted: int = 1,
        total_cost: float = 0.0,
    ) -> Tuple[float, float]:
        return self.controller.update(
            ar=recent_accept_ratio,
            accepted=accepted,
            total_cost=total_cost,
            cost_per_accepted=recent_cost_per_accepted,
        )

    def state_dict(self) -> Dict[str, Any]:
        return {
            "utopia_accept": float(self.utopia_accept),
            "utopia_cost": float(self.utopia_cost),
            "nadir_accept": float(self.nadir_accept),
            "nadir_cost": float(self.nadir_cost),
            "rho": float(self._rho),
            "eps": float(self._eps),
            "controller": self.controller.state_dict(),
        }

    def load_state_dict(self, state: Dict[str, Any], *, override_mode: Optional[str] = None,) -> None:
        self.utopia_accept = float(state.get("utopia_accept", self.utopia_accept))
        self.utopia_cost = float(state.get("utopia_cost", self.utopia_cost))
        self.nadir_accept = float(state.get("nadir_accept", self.nadir_accept))
        self.nadir_cost = float(state.get("nadir_cost", self.nadir_cost))
        self._rho = float(state.get("rho", self._rho))
        self._eps = float(state.get("eps", self._eps))
        if "controller" in state:
            self.controller.load_state_dict(
                state["controller"],
                override_mode=override_mode,
            )
        elif any(key in state for key in (
            "w_acc",
            "w_cost",
            "theta",
            "ar_history",
            "cost_history",
            "history",
        )):
            self.controller.load_state_dict(state, override_mode=override_mode)
        elif override_mode is not None:
            self.controller.mode = override_mode


def pareto_front(points: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    if not points:
        return []
    pts = np.asarray(points, dtype=np.float64)
    idx = non_dominated_indices(pts)
    return [tuple(pts[i]) for i in idx]


def normalize_objectives(
    points: np.ndarray,
    bounds_min: Optional[np.ndarray] = None,
    bounds_max: Optional[np.ndarray] = None,
) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    if pts.size == 0:
        return pts
    if pts.ndim == 1:
        pts = pts.reshape(1, -1)
    b_min = np.min(pts, axis=0) if bounds_min is None else np.asarray(bounds_min, dtype=np.float64)
    b_max = np.max(pts, axis=0) if bounds_max is None else np.asarray(bounds_max, dtype=np.float64)
    diff = b_max - b_min
    diff = np.where(diff < 1e-12, 1.0, diff)
    return (pts - b_min) / diff


def coverage_metric(
    set_a: Union[List[np.ndarray], np.ndarray],
    set_b: Union[List[np.ndarray], np.ndarray],
    maximize: bool = True,
) -> float:
    pts_a = np.unique(np.asarray(set_a, dtype=np.float64), axis=0) if len(set_a) > 0 else np.empty((0, 2))
    pts_b = np.unique(np.asarray(set_b, dtype=np.float64), axis=0) if len(set_b) > 0 else np.empty((0, 2))
    if pts_b.shape[0] == 0 or pts_a.shape[0] == 0:
        return 0.0
    if not maximize:
        pts_a = -pts_a
        pts_b = -pts_b
    dominated_count = sum(bool(np.any(np.all(pts_a >= b, axis=1))) for b in pts_b)
    return float(dominated_count / pts_b.shape[0])


def spacing_metric(points: Union[List[np.ndarray], np.ndarray], normalize: bool = True) -> float:
    pts = np.unique(np.asarray(points, dtype=np.float64), axis=0) if len(points) > 0 else np.empty((0, 2))
    n = pts.shape[0]
    if n <= 1:
        return 0.0
    if normalize:
        pts = normalize_objectives(pts)
    d = np.zeros(n)
    for i in range(n):
        diffs = np.sum(np.abs(pts - pts[i]), axis=1)
        diffs[i] = np.inf
        d[i] = np.min(diffs)
    d_mean = np.mean(d)
    return float(np.sqrt(np.sum((d - d_mean) ** 2) / (n - 1)))


def spread_metric(
    points: Union[List[np.ndarray], np.ndarray],
    extreme_points: Optional[np.ndarray] = None,
    normalize: bool = True,
) -> float:
    pts = np.unique(np.asarray(points, dtype=np.float64), axis=0) if len(points) > 0 else np.empty((0, 2))
    n = pts.shape[0]
    if n <= 1:
        return 0.0
    if normalize:
        b_min = np.min(pts, axis=0)
        b_max = np.max(pts, axis=0)
        if extreme_points is not None:
            b_min = np.minimum(b_min, np.min(extreme_points, axis=0))
            b_max = np.maximum(b_max, np.max(extreme_points, axis=0))
        pts_norm = normalize_objectives(pts, b_min, b_max)
        ext_norm = normalize_objectives(extreme_points, b_min, b_max) if extreme_points is not None else None
    else:
        pts_norm = pts
        ext_norm = np.asarray(extreme_points, dtype=np.float64) if extreme_points is not None else None
    n, m = pts_norm.shape
    d = np.zeros(n)
    for i in range(n):
        diffs = np.sqrt(np.sum((pts_norm - pts_norm[i]) ** 2, axis=1))
        diffs[i] = np.inf
        d[i] = np.min(diffs)
    d_bar = np.mean(d)
    d_e_sum = 0.0
    if ext_norm is not None and len(ext_norm) >= m:
        for ep in ext_norm:
            d_e_sum += np.min(np.sqrt(np.sum((pts_norm - ep) ** 2, axis=1)))
    numerator = d_e_sum + np.sum(np.abs(d - d_bar))
    denominator = d_e_sum + n * d_bar
    return float(numerator / denominator) if denominator >= 1e-12 else 0.0


def normalize_ar_cost(ar: float, cost: float, c_min: float, c_max: float) -> np.ndarray:
    ar_norm = ar / 100.0 if ar > 1.0 else ar
    f1 = float(np.clip(1.0 - ar_norm, 0.0, 1.0))
    denom = c_max - c_min
    f2 = float(np.clip((cost - c_min) / denom, 0.0, 1.0)) if denom > 1e-12 else 0.0
    return np.array([f1, f2], dtype=np.float64)


def filter_pareto_2d_min(points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    if pts.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(1, -1)
    pts = np.unique(pts, axis=0)
    n = pts.shape[0]
    if n <= 1:
        return pts
    order = np.lexsort((pts[:, 1], pts[:, 0]))
    sorted_pts = pts[order]
    keep = np.zeros(n, dtype=bool)
    min_y = np.inf
    for i in range(n):
        y = sorted_pts[i, 1]
        if y < min_y:
            keep[i] = True
            min_y = y
    return sorted_pts[keep]


def compute_hv_2d_min(points: np.ndarray, ref_point: np.ndarray = np.array([1.1, 1.1])) -> float:
    pts = filter_pareto_2d_min(points)
    if pts.size == 0:
        return 0.0
    valid = (pts[:, 0] < ref_point[0]) & (pts[:, 1] < ref_point[1])
    pts_valid = pts[valid]
    if pts_valid.shape[0] == 0:
        return 0.0
    u = ref_point - pts_valid
    return _hv_2d(u, np.array([0.0, 0.0], dtype=np.float64))


def compute_r2_indicator(points: np.ndarray, num_weights: int = 101, ideal_point: np.ndarray = np.array([0.0, 0.0])) -> float:
    pts = filter_pareto_2d_min(points)
    if pts.size == 0:
        return 1.0
    weights = np.array([[k / (num_weights - 1), 1.0 - k / (num_weights - 1)] for k in range(num_weights)], dtype=np.float64)
    diffs = np.abs(pts[:, None, :] - ideal_point[None, None, :])
    g_all = np.max(weights[None, :, :] * diffs, axis=2)
    return float(np.mean(np.min(g_all, axis=0)))


def compute_igd_plus(points: np.ndarray, reference_front: np.ndarray) -> float:
    pts = filter_pareto_2d_min(points)
    ref = filter_pareto_2d_min(reference_front)
    if ref.size == 0 or pts.size == 0:
        return 0.0 if ref.size == 0 else 1.0
    diff = np.maximum(pts[:, None, :] - ref[None, :, :], 0.0)
    d_plus = np.sqrt(np.sum(diff ** 2, axis=2))
    return float(np.mean(np.min(d_plus, axis=0)))
