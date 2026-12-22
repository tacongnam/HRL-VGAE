import json
import os
import time
from typing import Optional

import numpy as np

from utils.deploy_cost import normalize_cost
from utils.pareto import (
    compute_hv_2d_min,
    compute_hypervolume,
    compute_igd_plus,
    compute_r2_indicator,
    coverage_metric,
    filter_pareto_2d_min,
    pareto_front,
)
from utils.logger import ProgressMonitor, format_elapsed, log_event


def ensure_parent(path: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)


def _record_group(record: dict) -> tuple[str, str]:
    path = record.get("path")
    scenario = record.get("scenario_id", record.get("scenario"))
    if scenario is None:
        scenario = os.path.dirname(os.path.abspath(path)) if path else "default"
    episode = record.get("episode_id")
    if episode is None:
        episode = os.path.basename(path) if path else "default"
    return str(scenario), str(episode)


def _scenario_cost_bounds(records, c_min_override, c_max_override, fallback=None):
    bounds = {}
    for record in records:
        scenario, _ = _record_group(record)
        record_min = record.get("cost_reference_min")
        record_max = record.get("cost_reference_max")
        if (record_min is None) != (record_max is None):
            raise ValueError(f"Scenario {scenario} has incomplete cost reference bounds.")
        if record_min is not None:
            pair = (float(record_min), float(record_max))
        elif c_min_override is not None:
            pair = (float(c_min_override), float(c_max_override))
        elif fallback and scenario in fallback:
            pair = fallback[scenario]
        else:
            continue
        if not np.all(np.isfinite(pair)) or pair[1] < pair[0]:
            raise ValueError(f"Scenario {scenario} has invalid cost reference bounds.")
        if c_min_override is not None and (
            abs(pair[0] - float(c_min_override)) > 1e-12
            or abs(pair[1] - float(c_max_override)) > 1e-12
        ):
            raise ValueError(f"Explicit cost bounds do not match scenario {scenario}.")
        if scenario in bounds and bounds[scenario] != pair:
            raise ValueError(f"Scenario {scenario} contains inconsistent cost reference bounds.")
        bounds[scenario] = pair
    return bounds


def _normalized_record_cost(record, bounds):
    scenario, _ = _record_group(record)
    pair = bounds.get(scenario)
    if pair is None:
        raise ValueError(f"Scan lacks fixed cost reference bounds for scenario {scenario}.")
    value = record.get("normalized_cost")
    record_min = record.get("cost_reference_min")
    record_max = record.get("cost_reference_max")
    if value is not None and record_min is not None and record_max is not None:
        if abs(float(record_min) - pair[0]) <= 1e-12 and abs(float(record_max) - pair[1]) <= 1e-12:
            value = float(value)
            if not np.isfinite(value):
                raise ValueError("A scan point has a non-finite normalized_cost.")
            return float(np.clip(value, 0.0, 1.0))
    cpa = record.get("cost_per_accepted", record.get("avg_cost_per_accepted"))
    if cpa is not None:
        return normalize_cost(float(cpa), *pair)
    if int(record.get("accepted", record.get("accepted_requests", -1))) == 0:
        return 1.0
    raise ValueError("A scan point lacks cost_per_accepted and cannot be normalized.")


def _episode_metrics(records, bounds, reference, ref_front, hv_min_reference):
    points = []
    failed_records = 0
    empty_records = 0
    expected_counts = set()
    attempts = set()
    attempt_rows = 0
    for record_index, record in enumerate(records):
        status = str(record.get("scan_status", record.get("status", ""))).lower()
        if record.get("expected_scan_points") is not None:
            expected_counts.add(int(record["expected_scan_points"]))
        if record.get("w_accept") is not None:
            attempts.add(float(record["w_accept"]))
            attempt_rows += 1
        else:
            attempts.add(record_index)
            attempt_rows += 1
        if status in {"failed", "error", "partial"}:
            failed_records += 1
            continue
        if status == "empty":
            empty_records += 1
            continue
        if "acc_ratio" not in record:
            raise ValueError("A scan point lacks acc_ratio.")
        acceptance = float(record["acc_ratio"])
        if not np.isfinite(acceptance):
            raise ValueError("A scan point has a non-finite acc_ratio.")
        cost = _normalized_record_cost(record, bounds)
        points.append((1.0 - acceptance, cost))

    if len(expected_counts) > 1:
        raise ValueError("An episode has inconsistent expected_scan_points values.")
    expected_count = next(iter(expected_counts), None)
    if expected_count is not None and expected_count < 1:
        raise ValueError("expected_scan_points must be positive.")
    duplicate_attempts = attempt_rows - len(attempts)
    incomplete = expected_count is not None and (
        len(attempts) < expected_count or duplicate_attempts > 0
    )
    point_array = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    front_min = filter_pareto_2d_min(point_array)
    if (failed_records or incomplete) and (len(points) or empty_records):
        status = "partial"
    elif failed_records or incomplete:
        status = "failed"
    elif not len(front_min):
        status = "empty"
    else:
        status = "valid"
    completeness_verified = expected_count is not None
    completion_status = (
        {
            "valid": "complete",
            "empty": "valid_empty",
            "partial": "partial",
            "failed": "failed",
        }[status]
        if completeness_verified else "unverified"
    )
    aggregation_eligible = (
        status in {"valid", "empty"} and completeness_verified
    )
    hv_min = compute_hv_2d_min(front_min, hv_min_reference)
    front_max = np.column_stack((1.0 - front_min[:, 0], -front_min[:, 1])) if len(front_min) else np.empty((0, 2))
    hv = compute_hypervolume(front_max, reference) if len(front_max) else 0.0
    r2 = compute_r2_indicator(front_min, num_weights=101, ideal_point=np.array([0.0, 0.0])) if len(front_min) else None
    igd_plus = compute_igd_plus(front_min, ref_front) if len(front_min) and ref_front is not None else None
    return {
        "status": status,
        "completion_status": completion_status,
        "completeness_verified": completeness_verified,
        "expected_scan_points": expected_count,
        "observed_scan_points": len(attempts),
        "duplicate_scan_points": duplicate_attempts,
        "point_count": len(points),
        "valid_point_count": len(points),
        "pareto_front_size": len(front_min),
        "failed_record_count": failed_records,
        "empty_record_count": empty_records,
        "hypervolume": float(hv) if aggregation_eligible else None,
        "hv_min": float(hv_min) if aggregation_eligible else None,
        "r2": r2 if aggregation_eligible else None,
        "igd_plus": igd_plus if aggregation_eligible else None,
        "pareto_front_min": front_min.tolist(),
        "pareto_front": [
            {"acc_ratio": float(point[0]), "normalized_cost": float(point[1])}
            for point in front_max
        ],
    }


def _is_aggregation_eligible(episode):
    return (
        episode["status"] in {"valid", "empty"}
        and episode["completeness_verified"]
    )


def compute_hv(scan_json: str, out: str, eps: float = 1e-2,
               baseline_json: str = "", ref_point: Optional[np.ndarray] = None,
               ref_front_json: str = "", c_min_override: Optional[float] = None,
               c_max_override: Optional[float] = None) -> dict:
    operation_started = time.perf_counter()
    log_event("PARETO", f"START | Extracting fronts and computing metrics from {scan_json}")
    if not os.path.isfile(scan_json):
        raise FileNotFoundError(f"Scan JSON not found: {scan_json}")
    with ProgressMonitor("PARETO", f"Loading scan results: {scan_json}"):
        with open(scan_json, "r", encoding="utf-8") as f:
            data = json.load(f)

    if (c_min_override is None) != (c_max_override is None):
        raise ValueError("Both --c-min and --c-max must be supplied together.")
    if not np.isfinite(eps) or eps < 0.0:
        raise ValueError("Hypervolume epsilon must be finite and non-negative.")
    bounds = _scenario_cost_bounds(data, c_min_override, c_max_override)
    groups = {}
    for record in data:
        groups.setdefault(_record_group(record), []).append(record)

    ref_front = None
    if ref_front_json and os.path.exists(ref_front_json):
        with open(ref_front_json, "r", encoding="utf-8") as rf:
            rf_data = json.load(rf)
        rf_pts = rf_data if isinstance(rf_data, list) else rf_data.get("pareto_front_min", [])
        if rf_pts:
            ref_front = np.array([[float(p[0]), float(p[1])] for p in rf_pts], dtype=np.float64)

    hv_min_reference = np.array([1.0 + eps, 1.0 + eps])
    reference = (
        np.asarray(ref_point, dtype=np.float64)
        if ref_point is not None
        else np.array([-eps, -1.0 - eps])
    )
    if reference.shape != (2,) or not np.all(np.isfinite(reference)):
        raise ValueError("The hypervolume reference point must contain two finite values.")
    per_episode = []
    ordered_groups = sorted(groups.items())
    with ProgressMonitor(
        "PARETO",
        f"Extracting Pareto fronts and metrics for {len(ordered_groups)} scenario/episode groups",
    ) as monitor:
        for index, ((scenario, episode), records) in enumerate(ordered_groups, start=1):
            episode_result = _episode_metrics(
                records, bounds, reference, ref_front, hv_min_reference
            )
            episode_result.update({"scenario_id": scenario, "episode_id": episode})
            per_episode.append(episode_result)
            monitor.report(
                f"Scenario: {scenario} | Episode: {episode}",
                current=index,
                total=len(ordered_groups),
                unit="groups",
            )

    def aggregate(episodes, field, empty_value=0.0):
        eligible = [
            episode[field]
            for episode in episodes
            if _is_aggregation_eligible(episode) and episode[field] is not None
        ]
        return float(np.mean(eligible)) if eligible else empty_value

    scenario_summaries = []
    scenario_ids = sorted({episode["scenario_id"] for episode in per_episode})
    log_event(
        "AGGREGATION",
        f"START | Aggregating {len(per_episode)} episodes across {len(scenario_ids)} scenarios",
    )
    with ProgressMonitor(
        "AGGREGATION",
        f"Aggregating per-scenario results ({len(scenario_ids)} scenarios)",
    ) as monitor:
        for index, scenario in enumerate(scenario_ids, start=1):
            episodes = [episode for episode in per_episode if episode["scenario_id"] == scenario]
            included_count = sum(_is_aggregation_eligible(episode) for episode in episodes)
            scenario_summaries.append({
                "scenario_id": scenario,
                "episode_count": len(episodes),
                "valid_episode_count": sum(episode["status"] == "valid" for episode in episodes),
                "empty_episode_count": sum(episode["status"] == "empty" for episode in episodes),
                "failed_episode_count": sum(episode["status"] == "failed" for episode in episodes),
                "partial_episode_count": sum(episode["status"] == "partial" for episode in episodes),
                "included_episode_count": included_count,
                "excluded_episode_count": len(episodes) - included_count,
                "unverified_legacy_episode_count": sum(
                    not episode["completeness_verified"] for episode in episodes
                ),
                "aggregation_coverage": (
                    included_count / len(episodes) if episodes else 0.0
                ),
                "hypervolume_macro_average": aggregate(episodes, "hypervolume"),
                "hv_min_macro_average": aggregate(episodes, "hv_min"),
            })
            monitor.report(
                f"Scenario: {scenario}",
                current=index,
                total=len(scenario_ids),
                unit="scenarios",
            )

    union_front = []
    with ProgressMonitor(
        "PARETO",
        f"Combining eligible episode fronts ({len(per_episode)} episodes)",
    ) as monitor:
        for index, episode in enumerate(per_episode, start=1):
            if _is_aggregation_eligible(episode):
                union_front.extend(
                    (point["acc_ratio"], -point["normalized_cost"])
                    for point in episode["pareto_front"]
                )
            monitor.report(
                f"Episode: {episode['episode_id']}",
                current=index,
                total=len(per_episode),
                unit="episodes",
            )
    if union_front:
        with ProgressMonitor("PARETO", f"Extracting union front from {len(union_front)} points"):
            union_front = pareto_front(union_front)
    reference_pairs = set(bounds.values())
    all_scenarios = {episode["scenario_id"] for episode in per_episode}
    has_shared_bounds = len(reference_pairs) == 1 and set(bounds) == all_scenarios
    c_min = next(iter(reference_pairs))[0] if has_shared_bounds else None
    c_max = next(iter(reference_pairs))[1] if has_shared_bounds else None
    metrics = {
        "hypervolume": aggregate(per_episode, "hypervolume"),
        "hv_min": aggregate(per_episode, "hv_min"),
        "r2": aggregate(per_episode, "r2", empty_value=None),
        "igd_plus": aggregate(per_episode, "igd_plus", empty_value=None) if ref_front is not None else None,
        "ref_front_used": ref_front is not None,
        "empty_front": not any(
            _is_aggregation_eligible(episode) and episode["pareto_front_size"]
            for episode in per_episode
        ),
        "aggregation": "macro_average_by_episode",
        "episode_count": len(per_episode),
        "valid_episode_count": sum(episode["status"] == "valid" for episode in per_episode),
        "empty_episode_count": sum(episode["status"] == "empty" for episode in per_episode),
        "failed_episode_count": sum(episode["status"] == "failed" for episode in per_episode),
        "partial_episode_count": sum(episode["status"] == "partial" for episode in per_episode),
        "included_episode_count": sum(
            _is_aggregation_eligible(episode) for episode in per_episode
        ),
        "excluded_episode_count": sum(
            not _is_aggregation_eligible(episode) for episode in per_episode
        ),
        "unverified_legacy_episode_count": sum(
            not episode["completeness_verified"] for episode in per_episode
        ),
        "aggregation_coverage": (
            sum(_is_aggregation_eligible(episode) for episode in per_episode)
            / len(per_episode) if per_episode else 0.0
        ),
        "c_min": c_min,
        "c_max": c_max,
        "cost_reference_min": c_min,
        "cost_reference_max": c_max,
        "hypervolume_reference_min": (
            hv_min_reference.tolist() if ref_point is None else None
        ),
        "cost_references": [
            {"scenario_id": scenario, "cost_reference_min": pair[0], "cost_reference_max": pair[1]}
            for scenario, pair in sorted(bounds.items())
        ],
        "ref_point_min": hv_min_reference.tolist(),
        "reference_point": {"acc_ratio": float(reference[0]), "neg_normalized_cost": float(reference[1])},
        "pareto_front": [
            {"acc_ratio": float(point[0]), "normalized_cost": float(-point[1])}
            for point in union_front
        ],
        "pareto_front_scope": "verified_complete_union_for_visualization_only",
        "pareto_front_min": [[1.0 - point[0], -point[1]] for point in union_front],
        "per_episode": per_episode,
        "scenario_summaries": scenario_summaries,
        "all_points": data,
    }

    if baseline_json and os.path.exists(baseline_json):
        with open(baseline_json, "r", encoding="utf-8") as f:
            base_data = json.load(f)
        base_bounds = _scenario_cost_bounds(base_data, c_min_override, c_max_override, fallback=bounds)
        for scenario, pair in base_bounds.items():
            if scenario in bounds and pair != bounds[scenario]:
                raise ValueError(f"Baseline and scan normalization differ for scenario {scenario}.")
        base_groups = {}
        for record in base_data:
            base_groups.setdefault(_record_group(record), []).append(record)
        base_episode_metrics = {}
        with ProgressMonitor(
            "AGGREGATION",
            f"Computing baseline metrics for {len(base_groups)} episode groups",
        ) as monitor:
            for index, (key, records) in enumerate(base_groups.items(), start=1):
                base_episode_metrics[key] = _episode_metrics(
                    records, base_bounds, reference, None, hv_min_reference
                )
                monitor.report(
                    f"Scenario: {key[0]} | Episode: {key[1]}",
                    current=index,
                    total=len(base_groups),
                    unit="groups",
                )
        coverage_ab = []
        coverage_ba = []
        paired_current_hv = []
        paired_baseline_hv = []
        for episode in per_episode:
            key = (episode["scenario_id"], episode["episode_id"])
            base_episode = base_episode_metrics.get(key)
            if (
                base_episode is None
                or episode["status"] not in {"valid", "empty"}
                or base_episode["status"] not in {"valid", "empty"}
                or not episode["completeness_verified"]
                or not base_episode["completeness_verified"]
            ):
                continue
            paired_current_hv.append(episode["hypervolume"])
            paired_baseline_hv.append(base_episode["hypervolume"])
            front_arr = np.asarray(
                [(point["acc_ratio"], -point["normalized_cost"]) for point in episode["pareto_front"]],
                dtype=np.float64,
            ).reshape(-1, 2)
            base_front_arr = np.asarray(
                [
                    (point["acc_ratio"], -point["normalized_cost"])
                    for point in base_episode["pareto_front"]
                ],
                dtype=np.float64,
            ).reshape(-1, 2)
            coverage_ab.append(coverage_metric(front_arr, base_front_arr, maximize=True))
            coverage_ba.append(coverage_metric(base_front_arr, front_arr, maximize=True))
        metrics["coverage_ab"] = float(np.mean(coverage_ab)) if coverage_ab else 0.0
        metrics["coverage_ba"] = float(np.mean(coverage_ba)) if coverage_ba else 0.0
        metrics["coverage"] = metrics["coverage_ab"]
        metrics["coverage_episode_count"] = len(coverage_ab)
        metrics["paired_episode_count"] = len(paired_current_hv)
        metrics["paired_hypervolume_macro_average"] = (
            float(np.mean(paired_current_hv)) if paired_current_hv else None
        )
        metrics["paired_baseline_hypervolume_macro_average"] = (
            float(np.mean(paired_baseline_hv)) if paired_baseline_hv else None
        )
        metrics["paired_coverage_fraction"] = (
            len(paired_current_hv) / max(1, metrics["included_episode_count"])
        )
        base_included_count = sum(
            result["status"] in {"valid", "empty"}
            and result["completeness_verified"]
            for result in base_episode_metrics.values()
        )
        metrics["paired_baseline_coverage_fraction"] = (
            len(paired_current_hv) / max(1, base_included_count)
        )
        metrics["paired_completeness_verified"] = bool(paired_current_hv)

    ensure_parent(out)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    log_event(
        "PARETO",
        f"COMPLETE | Hypervolume={metrics['hypervolume']:.6f} | "
        f"R2={metrics['r2']} | IGD+={metrics['igd_plus']} | "
        f"Episodes={len(per_episode)} | Pareto points={len(union_front)} | "
        f"Reference={reference.tolist()} | Duration: "
        f"{format_elapsed(time.perf_counter() - operation_started)} | Results: {out}",
    )
    return metrics
