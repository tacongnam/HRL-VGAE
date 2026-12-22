from collections import deque
from dataclasses import asdict, dataclass
import math
import random
from typing import Any, Deque, Dict, List, Optional, Tuple
import numpy as np

from config import ParetoConfig
from utils.deploy_cost import normalize_cost


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


@dataclass
class ControllerUpdateRecord:
    step: int
    ar: float
    accepted: int
    total_cost: float
    cost_per_accepted: Optional[float]
    e_ar: float
    e_c: float
    g: float
    direction: str
    prev_w_acc: float
    prev_w_cost: float
    new_w_acc: float
    new_w_cost: float
    mode: str
    status: str = "skipped"
    reason: str = ""
    ar_history_size: int = 0
    cost_history_size: int = 0
    required_history_size: int = 0
    prev_theta: float = 0.0
    new_theta: float = 0.0
    delta_w_acc: float = 0.0
    normalized_cost: Optional[float] = None
    cost_reference_min: Optional[float] = None
    cost_reference_max: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class AdaptivePreferenceController:
    """Continuous adaptive preference weight controller for (w_acc, w_cost).

    Maintains w_acc in [w_min, w_max] and w_cost = 1.0 - w_acc, always initialized
    at (0.5, 0.5). Supports:
      - 'adaptive': regret/EMA/sigmoid adaptive controller (no target_ar/cost_budget required).
      - 'operational_feedback': normalized AR & cost-budget feedback with deadband.
      - 'ar_only': legacy AR-only adaptation rule (for Adaptive-Old ablation).
      - 'fixed': keeps weight constant.
    """

    VALID_MODES = ("adaptive", "operational_feedback", "ar_only", "fixed")

    def __init__(
        self,
        pareto_cfg: Optional[ParetoConfig] = None,
        *,
        seed: int = 42,
        validate_targets: bool = True,
    ):
        self.cfg = pareto_cfg or ParetoConfig()
        if self.cfg.controller_mode == "target_feedback":
            self.cfg.controller_mode = "operational_feedback"
        if self.cfg.controller_mode not in self.VALID_MODES:
            raise ValueError(
                f"Invalid controller_mode={self.cfg.controller_mode!r}; "
                f"expected one of {self.VALID_MODES}"
            )
        self.w_min = float(self.cfg.w_min)
        self.w_max = float(self.cfg.w_max)
        if not (0.0 < self.w_min < self.w_max < 1.0):
            raise ValueError(f"Invalid weight bounds: w_min={self.w_min}, w_max={self.w_max}")

        self.mode = self.cfg.controller_mode
        self.target_ar = self.cfg.target_ar
        self.cost_budget = self.cfg.cost_budget
        self.alpha_w = float(self.cfg.alpha_w)
        self.lambda_cost = float(self.cfg.lambda_cost)
        self.deadband = float(self.cfg.deadband)
        self.s_ar = float(self.cfg.s_ar) if self.cfg.s_ar is not None else 0.1
        self.s_c = float(self.cfg.s_c) if self.cfg.s_c is not None else 100.0
        self._scales_calibrated = (self.cfg.s_ar is not None) and (self.cfg.s_c is not None)
        self.eps = 1e-8
        self.legacy_rate = float(self.cfg.weight_adapt_rate)

        if validate_targets and self.mode == "operational_feedback":
            self.validate_operational_targets()

        # Always initialize at w_0 = (0.5, 0.5)
        self.w_acc: float = 0.5
        self.w_cost: float = 0.5
        self.step_count: int = 0
        self._rng = random.Random(seed)
        self.history: List[ControllerUpdateRecord] = []
        self._calib_ars: List[float] = []
        self._calib_costs: List[float] = []

        # Adaptive regret / EMA / sigmoid state
        self.window_n = int(getattr(self.cfg, "adaptive_window_n", 5))
        self.warmup = int(getattr(self.cfg, "adaptive_warmup", 0))
        self.ema_alpha = float(getattr(self.cfg, "ema_alpha", 0.3))
        self.kappa = float(getattr(self.cfg, "kappa", 0.05))
        self.eta = float(getattr(self.cfg, "eta", 0.2))
        self.delta_a = float(getattr(self.cfg, "delta_a", 1e-3))
        self.delta_c = float(getattr(self.cfg, "delta_c", 1e-3))
        self.theta_limit = float(getattr(self.cfg, "theta_limit", 2.0))
        self.max_weight_step = float(getattr(self.cfg, "max_weight_step", 0.25))

        self.theta: float = 0.0
        self.ema_d_a: float = 0.0
        self.ema_d_c: float = 0.0
        self._ema_initialized: bool = False
        self.ar_history: Deque[float] = deque(maxlen=max(1, self.window_n))
        self.cost_history: Deque[float] = deque(maxlen=max(1, self.window_n))
        self.cost_reference_min: Optional[float] = None
        self.cost_reference_max: Optional[float] = None
        self.cost_normalization_version = 1

    def set_cost_reference_bounds(self, reference_min: float, reference_max: float) -> None:
        reference_min = float(reference_min)
        reference_max = float(reference_max)
        if not (math.isfinite(reference_min) and math.isfinite(reference_max)):
            raise ValueError("Cost reference bounds must be finite.")
        if reference_max < reference_min:
            raise ValueError("cost_reference_max must be >= cost_reference_min.")
        if self.cost_normalization_version == 0:
            self.cost_history = deque(
                (
                    normalize_cost(value, reference_min, reference_max)
                    for value in self.cost_history
                ),
                maxlen=max(1, self.window_n),
            )
        self.cost_reference_min = reference_min
        self.cost_reference_max = reference_max
        self.cost_normalization_version = 1

    def validate_operational_targets(self) -> None:
        missing = []
        if self.target_ar is None:
            missing.append("target_ar")
        if self.cost_budget is None:
            missing.append("cost_budget")
        if missing:
            raise ValueError(
                "Operational-feedback preference controller requires explicit "
                f"configuration parameters: {', '.join(missing)}. "
                "Supply --target-ar and --cost-budget (or set cfg.pareto.target_ar / "
                "cfg.pareto.cost_budget), or select an alternative controller_mode "
                "('adaptive', 'ar_only', 'fixed')."
            )
        if not (0.0 <= float(self.target_ar) <= 1.0):
            raise ValueError(f"target_ar must be in [0, 1], got {self.target_ar}")
        if float(self.cost_budget) < 0.0:
            raise ValueError(f"cost_budget must be >= 0, got {self.cost_budget}")

    @property
    def weights(self) -> Tuple[float, float]:
        return (self.w_acc, self.w_cost)

    def set_weight(self, w_acc: float) -> Tuple[float, float]:
        clipped = float(np.clip(float(w_acc), self.w_min, self.w_max))
        self.w_acc = clipped
        self.w_cost = 1.0 - clipped
        return self.weights

    def reset_to_initial(self) -> Tuple[float, float]:
        self.w_acc = 0.5
        self.w_cost = 0.5
        return self.weights

    def reset_state(self, trace_id: Optional[str] = None, *, reset_weight: bool = True) -> Tuple[float, float]:
        """Reset adaptive controller internal state for a new independent scenario/trace."""
        self.trace_id = trace_id
        self.theta = 0.0
        self.ema_d_a = 0.0
        self.ema_d_c = 0.0
        self._ema_initialized = False
        self.ar_history.clear()
        self.cost_history.clear()
        self.step_count = 0
        self.history.clear()
        if reset_weight:
            return self.reset_to_initial()
        return self.weights

    def calibrate_scales_from_training(self, ars: List[float], costs_per_accepted: List[float]) -> Tuple[float, float]:
        if ars:
            std_ar = float(np.std(ars))
            self.s_ar = max(0.05, std_ar)
        if costs_per_accepted:
            std_c = float(np.std(costs_per_accepted))
            mean_c = float(np.mean(costs_per_accepted))
            self.s_c = max(1.0, std_c if std_c > 1e-6 else 0.1 * max(1.0, mean_c))
        self._scales_calibrated = True
        return self.s_ar, self.s_c

    def observe_training_sample(self, ar: float, accepted: int, cost_per_accepted: Optional[float]) -> None:
        if self._scales_calibrated:
            return
        if math.isfinite(ar):
            self._calib_ars.append(float(ar))
        if accepted > 0 and cost_per_accepted is not None and math.isfinite(cost_per_accepted):
            self._calib_costs.append(float(cost_per_accepted))
        if len(self._calib_ars) >= 2:
            self.calibrate_scales_from_training(self._calib_ars, self._calib_costs)
            self._scales_calibrated = (self.cfg.s_ar is not None) and (self.cfg.s_c is not None)

    def update(
        self,
        *,
        ar: float,
        accepted: int,
        total_cost: float,
        cost_per_accepted: Optional[float] = None,
        cost_reference_bounds: Optional[Tuple[float, float]] = None,
    ) -> Tuple[float, float]:
        if cost_reference_bounds is not None:
            self.set_cost_reference_bounds(*cost_reference_bounds)
        prev_w_acc = self.w_acc
        prev_w_cost = self.w_cost
        prev_theta = self.theta
        self.step_count += 1

        ar = float(ar)
        if not math.isfinite(ar):
            ar = 0.0
        ar = float(np.clip(ar, 0.0, 1.0))
        accepted = max(0, int(accepted))
        total_cost = float(total_cost)
        if not math.isfinite(total_cost):
            total_cost = 0.0
        total_cost = max(0.0, total_cost)

        if cost_per_accepted is None:
            cost_per_accepted_val: Optional[float] = (total_cost / accepted) if accepted > 0 else None
        else:
            cost_per_accepted_val = float(cost_per_accepted) if accepted > 0 else None
        if cost_per_accepted_val is not None:
            if not math.isfinite(cost_per_accepted_val):
                cost_per_accepted_val = None
            else:
                cost_per_accepted_val = max(0.0, cost_per_accepted_val)
        normalized_cost_val = None
        if cost_per_accepted_val is not None:
            if self.cost_reference_min is None or self.cost_reference_max is None:
                if self.mode == "adaptive":
                    raise ValueError("Adaptive updates require fixed scenario cost reference bounds.")
            else:
                normalized_cost_val = normalize_cost(
                    cost_per_accepted_val,
                    self.cost_reference_min,
                    self.cost_reference_max,
                )

        e_ar = 0.0
        e_c = 0.0
        g = 0.0
        new_w_acc = prev_w_acc
        status = "skipped"
        reason = "no_effective_change"

        if self.mode == "fixed":
            direction = "fixed_hold"
            reason = "fixed_mode"
        elif self.mode == "ar_only":
            target_ar = 0.9 if self.target_ar is None else float(self.target_ar)
            e_ar = target_ar - float(ar)
            rate = self.legacy_rate * (1.0 + 5.0 * abs(e_ar))
            if float(ar) < target_ar:
                g = rate
                new_w_acc = min(self.w_max, prev_w_acc + rate)
                direction = "increase_acc"
            else:
                g = -rate
                new_w_acc = max(self.w_min, prev_w_acc - rate)
                direction = "increase_cost"
        elif self.mode == "operational_feedback":
            self.validate_operational_targets()
            assert self.target_ar is not None and self.cost_budget is not None
            e_ar = (float(self.target_ar) - float(ar)) / (self.s_ar + self.eps)
            if accepted > 0 and cost_per_accepted_val is not None:
                e_c = (cost_per_accepted_val - float(self.cost_budget)) / (self.s_c + self.eps)
            else:
                e_c = 0.0

            e_ar_eff = 0.0 if abs(e_ar) <= self.deadband else e_ar
            e_c_eff = 0.0 if abs(e_c) <= self.deadband else e_c
            g = e_ar_eff - self.lambda_cost * e_c_eff
            raw_new = prev_w_acc + self.alpha_w * g
            new_w_acc = float(np.clip(raw_new, self.w_min, self.w_max))
            if abs(g) <= 1e-12:
                direction = "deadband_hold"
            elif new_w_acc > prev_w_acc + 1e-12:
                direction = "increase_acc"
            elif new_w_acc < prev_w_acc - 1e-12:
                direction = "increase_cost"
            else:
                direction = "clamped"
        elif self.mode == "adaptive":
            if math.isfinite(ar):
                self.ar_history.append(float(ar))
            if accepted > 0 and normalized_cost_val is not None:
                self.cost_history.append(float(normalized_cost_val))

            if self.step_count <= self.warmup:
                direction = "adaptive_warmup"
                reason = "adaptive_warmup"
            elif len(self.ar_history) < self.window_n:
                direction = "adaptive_warmup"
                reason = "insufficient_ar_history"
            elif len(self.cost_history) < self.window_n:
                direction = "adaptive_warmup"
                reason = "insufficient_cost_history"
            else:
                ar_min, ar_max = min(self.ar_history), max(self.ar_history)

                if ar_max - ar_min > self.delta_a:
                    d_a = (ar_max - float(ar)) / max(ar_max - ar_min, self.delta_a)
                else:
                    d_a = 0.0

                if accepted > 0 and normalized_cost_val is not None:
                    d_c = normalized_cost_val
                else:
                    d_c = 0.0

                e_ar = float(np.clip(d_a, 0.0, 1.0))
                e_c = float(np.clip(d_c, 0.0, 1.0))

                if not self._ema_initialized:
                    self.ema_d_a, self.ema_d_c = e_ar, e_c
                    self._ema_initialized = True
                else:
                    self.ema_d_a = self.ema_alpha * e_ar + (1.0 - self.ema_alpha) * self.ema_d_a
                    self.ema_d_c = self.ema_alpha * e_c + (1.0 - self.ema_alpha) * self.ema_d_c

                g = self.ema_d_a - self.ema_d_c
                self.theta = (1.0 - self.kappa) * self.theta + self.eta * g
                self.theta = float(np.clip(self.theta, -self.theta_limit, self.theta_limit))
                raw_new = self.w_min + (self.w_max - self.w_min) * _sigmoid(self.theta)
                raw_new = float(np.clip(raw_new, self.w_min, self.w_max))
                step_limit = max(0.0, self.max_weight_step)
                new_w_acc = float(np.clip(
                    raw_new,
                    prev_w_acc - step_limit,
                    prev_w_acc + step_limit,
                ))
                new_w_acc = float(np.clip(new_w_acc, self.w_min, self.w_max))

                if new_w_acc > prev_w_acc + 1e-12:
                    direction = "increase_acc"
                elif new_w_acc < prev_w_acc - 1e-12:
                    direction = "increase_cost"
                else:
                    direction = "hold"
        else:
            raise ValueError(f"Unknown controller_mode: {self.mode}")

        self.w_acc = new_w_acc
        self.w_cost = 1.0 - new_w_acc
        if self.theta != prev_theta or self.w_acc != prev_w_acc or self.w_cost != prev_w_cost:
            status = "updated"
            if self.mode == "adaptive":
                reason = "regret_signal"
        elif self.mode == "adaptive" and reason == "no_effective_change":
            reason = "zero_regret_signal" if abs(g) <= 1e-12 else "no_effective_change"

        rec = ControllerUpdateRecord(
            step=self.step_count,
            ar=float(ar),
            accepted=int(accepted),
            total_cost=float(total_cost),
            cost_per_accepted=cost_per_accepted_val,
            e_ar=float(e_ar),
            e_c=float(e_c),
            g=float(g),
            direction=direction,
            prev_w_acc=float(prev_w_acc),
            prev_w_cost=float(prev_w_cost),
            new_w_acc=float(self.w_acc),
            new_w_cost=float(self.w_cost),
            mode=self.mode,
            status=status,
            reason=reason,
            ar_history_size=len(self.ar_history),
            cost_history_size=len(self.cost_history),
            required_history_size=self.window_n if self.mode == "adaptive" else 0,
            prev_theta=float(prev_theta),
            new_theta=float(self.theta),
            delta_w_acc=float(self.w_acc - prev_w_acc),
            normalized_cost=normalized_cost_val,
            cost_reference_min=self.cost_reference_min,
            cost_reference_max=self.cost_reference_max,
        )
        self.history.append(rec)
        return self.weights

    def state_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "w_acc": float(self.w_acc),
            "w_cost": float(self.w_cost),
            "w_min": float(self.w_min),
            "w_max": float(self.w_max),
            "target_ar": self.target_ar,
            "cost_budget": self.cost_budget,
            "alpha_w": float(self.alpha_w),
            "lambda_cost": float(self.lambda_cost),
            "deadband": float(self.deadband),
            "s_ar": float(self.s_ar),
            "s_c": float(self.s_c),
            "scales_calibrated": bool(self._scales_calibrated),
            "legacy_rate": float(self.legacy_rate),
            "step_count": int(self.step_count),
            "window_n": int(self.window_n),
            "warmup": int(self.warmup),
            "ema_alpha": float(self.ema_alpha),
            "kappa": float(self.kappa),
            "eta": float(self.eta),
            "delta_a": float(self.delta_a),
            "delta_c": float(self.delta_c),
            "theta_limit": float(self.theta_limit),
            "max_weight_step": float(self.max_weight_step),
            "theta": float(self.theta),
            "ema_d_a": float(self.ema_d_a),
            "ema_d_c": float(self.ema_d_c),
            "ema_initialized": bool(self._ema_initialized),
            "ar_history": list(self.ar_history),
            "cost_history": list(self.cost_history),
            "cost_reference_min": self.cost_reference_min,
            "cost_reference_max": self.cost_reference_max,
            "cost_normalization_version": int(self.cost_normalization_version),
            "rng_state": self._rng.getstate(),
            "history": [r.to_dict() for r in self.history],
        }

    def load_state_dict(
        self,
        state: Dict[str, Any],
        *,
        override_mode: Optional[str] = None,
    ) -> None:
        if override_mode == "target_feedback":
            override_mode = "operational_feedback"
        self.mode = override_mode if override_mode is not None else state.get("mode", self.mode)
        self.w_min = float(state.get("w_min", self.w_min))
        self.w_max = float(state.get("w_max", self.w_max))
        w_acc = float(state.get("w_acc", 0.5))
        self.set_weight(w_acc)
        self.target_ar = state.get("target_ar", self.target_ar)
        self.cost_budget = state.get("cost_budget", self.cost_budget)
        self.alpha_w = float(state.get("alpha_w", self.alpha_w))
        self.lambda_cost = float(state.get("lambda_cost", self.lambda_cost))
        self.deadband = float(state.get("deadband", self.deadband))
        self.s_ar = float(state.get("s_ar", self.s_ar))
        self.s_c = float(state.get("s_c", self.s_c))
        self._scales_calibrated = bool(state.get("scales_calibrated", self._scales_calibrated))
        self.legacy_rate = float(state.get("legacy_rate", self.legacy_rate))
        self.step_count = int(state.get("step_count", 0))
        self.window_n = int(state.get("window_n", self.window_n))
        self.warmup = int(state.get("warmup", self.warmup))
        self.ema_alpha = float(state.get("ema_alpha", self.ema_alpha))
        self.kappa = float(state.get("kappa", self.kappa))
        self.eta = float(state.get("eta", self.eta))
        self.delta_a = float(state.get("delta_a", self.delta_a))
        self.delta_c = float(state.get("delta_c", self.delta_c))
        self.theta_limit = float(state.get("theta_limit", self.theta_limit))
        self.max_weight_step = float(state.get("max_weight_step", self.max_weight_step))
        self.theta = float(state.get("theta", self.theta))
        self.ema_d_a = float(state.get("ema_d_a", self.ema_d_a))
        self.ema_d_c = float(state.get("ema_d_c", self.ema_d_c))
        self._ema_initialized = bool(state.get("ema_initialized", self._ema_initialized))
        self.ar_history = deque(state.get("ar_history", []), maxlen=max(1, self.window_n))
        self.cost_history = deque(state.get("cost_history", []), maxlen=max(1, self.window_n))
        self.cost_reference_min = state.get("cost_reference_min", self.cost_reference_min)
        self.cost_reference_max = state.get("cost_reference_max", self.cost_reference_max)
        self.cost_normalization_version = int(state.get("cost_normalization_version", 0))
        if state.get("rng_state") is not None:
            self._rng.setstate(state["rng_state"])
        if "history" in state:
            self.history = [ControllerUpdateRecord(**r) for r in state["history"]]
