from dataclasses import asdict, dataclass
import random
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from config import Config, ParetoConfig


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

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class AdaptivePreferenceController:
    """Continuous adaptive preference weight controller for (w_acc, w_cost).

    Maintains w_acc in [w_min, w_max] and w_cost = 1.0 - w_acc, always initialized
    at (0.5, 0.5). Supports:
      - 'operational_feedback': normalized AR & cost-budget feedback with deadband.
      - 'ar_only': legacy AR-only adaptation rule (for Adaptive-Old ablation).
      - 'fixed': keeps weight constant.
      - 'random_continuous': continuous random perturbation without feedback.
    """

    VALID_MODES = ("operational_feedback", "ar_only", "fixed", "random_continuous")

    def __init__(
        self,
        pareto_cfg: Optional[ParetoConfig] = None,
        *,
        seed: int = 42,
        validate_targets: bool = True,
    ):
        self.cfg = pareto_cfg or ParetoConfig()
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
                "('ar_only', 'fixed', 'random_continuous')."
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

    def calibrate_scales_from_training(self, ars: List[float], costs_per_accepted: List[float]) -> Tuple[float, float]:
        """Fix normalization scales s_AR and s_C from training data only."""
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
        """Collect training episode stats to calibrate fixed scales if not user-supplied."""
        if self._scales_calibrated:
            return
        self._calib_ars.append(float(ar))
        if accepted > 0 and cost_per_accepted is not None:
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
    ) -> Tuple[float, float]:
        """Compute feedback and update (w_acc, w_cost) continuously within [w_min, w_max]."""
        prev_w_acc = self.w_acc
        prev_w_cost = self.w_cost
        self.step_count += 1

        if cost_per_accepted is None:
            cost_per_accepted_val: Optional[float] = (total_cost / accepted) if accepted > 0 else None
        else:
            cost_per_accepted_val = float(cost_per_accepted) if accepted > 0 else None

        e_ar = 0.0
        e_c = 0.0
        g = 0.0
        new_w_acc = prev_w_acc

        if self.mode == "fixed":
            direction = "fixed_hold"
        elif self.mode == "random_continuous":
            delta = self._rng.uniform(-self.alpha_w, self.alpha_w)
            g = delta / max(self.eps, self.alpha_w)
            new_w_acc = float(np.clip(prev_w_acc + delta, self.w_min, self.w_max))
            direction = "random_up" if new_w_acc > prev_w_acc else ("random_down" if new_w_acc < prev_w_acc else "clamped")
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
                # Safe explicit handling when no requests were accepted: do not divide by zero
                # and do not let missing cost pull w_acc down.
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
        else:
            raise ValueError(f"Unknown controller_mode: {self.mode}")

        self.w_acc = new_w_acc
        self.w_cost = 1.0 - new_w_acc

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
            "rng_state": self._rng.getstate(),
            "history": [r.to_dict() for r in self.history],
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.mode = state.get("mode", self.mode)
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
        if state.get("rng_state") is not None:
            self._rng.setstate(state["rng_state"])
        if "history" in state:
            self.history = [ControllerUpdateRecord(**r) for r in state["history"]]
