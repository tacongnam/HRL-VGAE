import argparse
import copy
import csv
import glob
import json
import os
import random
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np
import torch

from agents import HLAgent, LLAgent
from config import Config
from data import parse_episode
from env import NFVEnvironment
from models import MNVGAE
from experiment_config import load_experiment_config, resolve_checkpoint, resolve_scenario
from scripts.evaluate import _freeze_module, _load_checkpoint, _resolve_device
from scripts.train import _scenario_label, run_episode, set_seeds
from utils import (
    AdaptivePreferenceController,
    ParetoScalarizer,
    cost_reference_bounds_for_paths,
)
from utils.logger import (
    ProgressMonitor,
    log_event,
    format_elapsed,
    log_evaluation_file,
)

TOPOLOGIES = ("NSF", "CONUS", "COGENT")
DISTRIBUTIONS = ("Uniform", "Rural", "Urban", "Centers")
WORKLOADS = ("Easy", "Normal", "Hard")
DEFAULT_SEED = 42


def get_git_commit() -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except Exception:
        return None


def enumerate_36_scenarios() -> List[Tuple[str, str, str, str]]:
    return [
        (topo, dist, wl, f"{topo.lower()}_{dist.lower()}_{wl.lower()}")
        for topo in TOPOLOGIES
        for dist in DISTRIBUTIONS
        for wl in WORKLOADS
    ]


def resolve_scenario_path(
    topology: str,
    distribution: str,
    workload: str,
    testcase_dir: str = "data/test",
    scenario_file: str = "",
) -> str:
    if scenario_file:
        return scenario_file
    scenario_dir = os.path.join(
        _ROOT,
        testcase_dir,
        topology.lower(),
        distribution.lower(),
        workload.lower(),
    )
    matches = sorted(glob.glob(os.path.join(scenario_dir, "episode_*.json")))
    if not matches:
        raise FileNotFoundError(f"No evaluation episode files found in {scenario_dir}")
    return matches[0]


def _compute_adaptation_metrics(
    window_logs: List[Dict[str, Any]],
    final_w_acc: float,
    final_w_cost: float,
    ar: float,
    cost_per_accepted: Optional[float],
    target_ar: Optional[float],
    cost_budget: Optional[float],
) -> Dict[str, Any]:
    weights = [float(w["new_w_acc"]) for w in window_logs] if window_logs else [final_w_acc]
    osc = float(np.mean(np.abs(np.diff(weights)))) if len(weights) >= 2 else 0.0
    ar_viol = max(0.0, float(target_ar) - float(ar)) if target_ar is not None else None
    cost_viol = (
        max(0.0, float(cost_per_accepted) - float(cost_budget))
        if (cost_budget is not None and cost_per_accepted is not None)
        else None
    )
    return {
        "final_w_acc": float(final_w_acc),
        "final_w_cost": float(final_w_cost),
        "num_weight_updates": len(window_logs),
        "weight_oscillation": osc,
        "ar_target_violation": ar_viol,
        "cost_budget_violation": cost_viol,
    }


def _select_validation_weight(
    val_episode_path: str,
    checkpoint: str,
    cfg: Config,
    device: torch.device,
    allow_legacy_metadata: bool = False,
    candidates: Tuple[float, ...] = (0.1, 0.3, 0.5, 0.7, 0.9),
) -> float:
    if not val_episode_path or not os.path.isfile(val_episode_path):
        raise FileNotFoundError("Fixed-Validation requires a valid --val-file.")
    vgae, hl_agent, ll_agent, scalarizer = _load_checkpoint(
        checkpoint,
        cfg,
        device,
        reset_weight=False,
        evaluation_paths=[val_episode_path],
        evaluation_role="validation",
        allow_legacy_metadata=allow_legacy_metadata,
    )
    with ProgressMonitor("SCENARIO_LOADING", f"Loading validation scenario: {val_episode_path}"):
        G, reqs, _, topo_id = parse_episode(val_episode_path)
    cost_bounds = cost_reference_bounds_for_paths([val_episode_path], cfg)[
        str(Path(val_episode_path).resolve())
    ]
    best_w, best_score = 0.5, -1e18
    with torch.no_grad():
        for candidate_index, w in enumerate(candidates, start=1):
            set_seeds(DEFAULT_SEED)
            hl_agent._tie_rng = random.Random(DEFAULT_SEED)
            ll_agent._tie_rng = random.Random(DEFAULT_SEED + 1)
            env = NFVEnvironment(cfg)
            env.reset(G, reqs, topology_id=topo_id)
            evaluation_started = time.perf_counter()
            try:
                st = run_episode(
                    env, vgae, hl_agent, ll_agent, None, scalarizer, cfg, device,
                    train=False, fixed_weight=(w, 1.0 - w),
                    cost_reference_bounds=cost_bounds,
                )
            except Exception as exc:
                log_event(
                    "EVAL",
                    f"File {candidate_index}/{len(candidates)} | "
                    f"{Path(val_episode_path).name} | {_scenario_label(val_episode_path)} | "
                    f"FAILED: {type(exc).__name__}: {exc}",
                )
                raise
            ar = float(st["acceptance_ratio"])
            cpa = float(st["avg_cost_per_accepted"])
            accepted = int(st.get("accepted", 0))
            rejected = int(st.get("rejected", 0))
            log_evaluation_file(
                candidate_index,
                len(candidates),
                Path(val_episode_path).name,
                f"{_scenario_label(val_episode_path)} | Weight: ({w:.2f}, {1.0 - w:.2f})",
                int(st.get("generated_requests", accepted + rejected)),
                accepted,
                rejected,
                ar,
                float(st["total_deploy_cost"]),
                time.perf_counter() - evaluation_started,
            )
            target_ar = cfg.pareto.target_ar if cfg.pareto.target_ar is not None else 0.8
            budget = cfg.pareto.cost_budget if cfg.pareto.cost_budget is not None else max(1.0, cpa)
            score = ar - max(0.0, target_ar - ar) - 0.1 * max(0.0, (cpa - budget) / max(1.0, budget))
            if score > best_score:
                best_score, best_w = score, w
    return float(best_w)


def _run_single_method_eval(
    *,
    method_name: str,
    ablation_mode: str,
    scenario_path: str,
    checkpoint: str,
    cfg: Config,
    device: torch.device,
    fixed_weight: Optional[Tuple[float, float]] = None,
    online_adaptation: bool = False,
    window_size: int = 50,
    reset_weight: bool = False,
    ablated_component: str = "",
    checkpoint_ablation: Optional[str] = None,
    allow_legacy_metadata: bool = False,
    file_index: int = 1,
    total_files: int = 1,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    cfg_run = Config()
    cfg_run.network = cfg.network
    cfg_run.sfc = cfg.sfc
    cfg_run.vgae = copy.deepcopy(cfg.vgae)
    cfg_run.qnet = cfg.qnet
    cfg_run.reward = cfg.reward
    cfg_run.deploy_cost = cfg.deploy_cost
    cfg_run.pareto = cfg.pareto
    cfg_run.train.seed = DEFAULT_SEED
    cfg_run.train.ablation_mode = ablation_mode
    cfg_run.train.use_preference_in_state = (ablation_mode != "HRL-noPref")
    cfg_run.vgae.encoder_type = "mlp" if ablation_mode == "HRL-MLP" else cfg.vgae.encoder_type
    if ablation_mode == "HRL-noGRU":
        cfg_run.vgae.temporal = False

    set_seeds(DEFAULT_SEED)

    if ablation_mode not in ("DefaultBaseline", "Greedy"):
        if not checkpoint:
            raise FileNotFoundError("A checkpoint is required for non-heuristic experiment modes.")
        if not os.path.isfile(checkpoint):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
        vgae, hl_agent, ll_agent, scalarizer = _load_checkpoint(
            checkpoint,
            cfg_run,
            device,
            reset_weight=reset_weight,
            override_mode=cfg_run.pareto.controller_mode,
            expected_ablation=checkpoint_ablation,
            evaluation_paths=[scenario_path],
            allow_legacy_metadata=allow_legacy_metadata,
        )
        ckpt_used = checkpoint
    else:
        controller = AdaptivePreferenceController(cfg_run.pareto, seed=DEFAULT_SEED, validate_targets=False)
        scalarizer = ParetoScalarizer(cfg_run, controller=controller)
        vgae = MNVGAE(cfg_run).to(device)
        hl_agent = HLAgent(cfg_run, device, scalarizer=scalarizer)
        ll_agent = LLAgent(cfg_run, device, scalarizer=scalarizer)
        _freeze_module(vgae)
        _freeze_module(hl_agent.q_net)
        _freeze_module(ll_agent.q_net)
        hl_agent.epsilon = 0.0
        ll_agent.epsilon = 0.0
        ckpt_used = checkpoint if checkpoint else "heuristic_baseline"

    with ProgressMonitor("SCENARIO_LOADING", f"Loading evaluation scenario: {scenario_path}"):
        G, reqs, _, topo_id = parse_episode(scenario_path)
    cost_bounds = cost_reference_bounds_for_paths([scenario_path], cfg_run)[
        str(Path(scenario_path).resolve())
    ]
    env = NFVEnvironment(cfg_run)
    env.reset(G, reqs, topology_id=topo_id)
    if hasattr(scalarizer.controller, "reset_state"):
        scalarizer.controller.reset_state(trace_id=os.path.basename(scenario_path))
    else:
        scalarizer.controller.reset_to_initial()
    if fixed_weight is not None:
        scalarizer.controller.set_weight(float(fixed_weight[0]))

    t0 = time.perf_counter()
    try:
        with torch.no_grad():
            stats = run_episode(
                env, vgae, hl_agent, ll_agent, None, scalarizer, cfg_run, device,
                train=False,
                fixed_weight=fixed_weight,
                online_adaptation=online_adaptation,
                adaptation_window_size=window_size,
                cost_reference_bounds=cost_bounds,
            )
    except Exception as exc:
        log_event(
            "EVAL",
            f"File {file_index}/{total_files} | {Path(scenario_path).name} | "
            f"{_scenario_label(scenario_path)} | "
            f"FAILED: {type(exc).__name__}: {exc}",
        )
        raise
    exec_time = time.perf_counter() - t0

    accepted = int(stats["accepted"])
    rejected = int(stats["rejected"])
    generated = int(stats.get("generated_requests", accepted + rejected))
    total_cost = float(stats["total_deploy_cost"])
    cpa = (total_cost / accepted) if accepted > 0 else None
    win_logs = stats.get("window_logs", [])
    adapt_metrics = _compute_adaptation_metrics(
        win_logs,
        float(stats["post_w_accept"]),
        float(stats["post_w_cost"]),
        float(stats["acceptance_ratio"]),
        cpa,
        cfg_run.pareto.target_ar,
        cfg_run.pareto.cost_budget,
    )

    row = {
        "method": method_name,
        "ablation_mode": ablation_mode,
        "ablated_component": ablated_component,
        "scenario_path": scenario_path,
        "checkpoint": ckpt_used,
        "controller_mode": cfg_run.pareto.controller_mode,
        "git_commit": get_git_commit() or "",
        "acceptance_ratio": float(stats["acceptance_ratio"]),
        "total_deploy_cost": total_cost,
        "cost_per_accepted": float(cpa) if cpa is not None else 0.0,
        "normalized_cost": stats["normalized_cost"],
        "cost_reference_min": stats["cost_reference_min"],
        "cost_reference_max": stats["cost_reference_max"],
        "generated_requests": generated,
        "accepted_requests": accepted,
        "rejected_requests": rejected,
        "expired_requests": int(stats.get("expired", 0)),
        "inference_time_per_req_ms": (exec_time * 1000.0 / max(1, generated)),
        "exec_time_s": exec_time,
        "online_adaptation": bool(online_adaptation),
        "window_size": int(window_size),
        "init_w_acc": float(stats["w_accept"]),
        "init_w_cost": float(stats["w_cost"]),
        **adapt_metrics,
        "status": "ok",
    }
    log_evaluation_file(
        file_index,
        total_files,
        Path(scenario_path).name,
        f"{_scenario_label(scenario_path)} | Method: {method_name}",
        generated,
        accepted,
        rejected,
        row["acceptance_ratio"],
        total_cost,
        exec_time,
    )
    return row, win_logs


def _write_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if not rows:
        return
    fieldnames: List[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, restval="")
        w.writeheader()
        w.writerows(rows)


def _write_json(path: str, payload: Any) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2, default=str)


def run_single_scenario_study(args, cfg: Config, device: torch.device) -> str:
    experiment_started = time.perf_counter()
    log_event(
        "EXPERIMENT",
        f"START | Single-scenario study: {args.study} | "
        f"Scenario: {args.topology}-{args.distribution}-{args.workload}",
    )
    scen_path = resolve_scenario_path(args.topology, args.distribution, args.workload, scenario_file=args.scenario_file)
    if not os.path.isfile(scen_path):
        raise FileNotFoundError(f"Selected scenario file not found: {scen_path}")
    scen_id = f"{args.topology.lower()}_{args.distribution.lower()}_{args.workload.lower()}"
    out_dir = os.path.join(args.results_dir, "single_scenario", args.study, scen_id)
    os.makedirs(out_dir, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    all_window_logs: List[Dict[str, Any]] = []

    if args.study == "preference_ablation":
        is_target_mode = cfg.pareto.controller_mode in ("target_feedback", "operational_feedback")
        if is_target_mode and (cfg.pareto.target_ar is None or cfg.pareto.cost_budget is None):
            raise ValueError("target_feedback mode requires --target-ar and --cost-budget.")
        val_w = (
            _select_validation_weight(
                args.val_file,
                args.checkpoint,
                cfg,
                device,
                allow_legacy_metadata=getattr(args, "allow_legacy_checkpoint", False),
            )
            if args.val_file else 0.5
        )
        variants = [
            ("Fixed-0.5", "fixed", (0.5, 0.5), False, args.window_size),
            ("Fixed-Validation", "fixed", (val_w, 1.0 - val_w), False, args.window_size),
            ("Adaptive-Heuristic", "adaptive", None, True, args.window_size),
            ("Adaptive-Old", "ar_only", None, True, args.window_size),
        ]
        if is_target_mode:
            variants.append(("Target-Feedback", "target_feedback", None, True, args.window_size))
        for name, ctrl_mode, fixed_w, online_adapt, win_sz in variants:
            cfg.pareto.controller_mode = ctrl_mode
            row, wlogs = _run_single_method_eval(
                method_name=name,
                ablation_mode="HRL-VGAE",
                scenario_path=scen_path,
                checkpoint=args.checkpoint,
                cfg=cfg,
                device=device,
                fixed_weight=fixed_w,
                online_adaptation=online_adapt,
                window_size=win_sz,
                reset_weight=(name in ("Fixed-0.5", "Adaptive-Heuristic")),
                checkpoint_ablation="HRL-VGAE",
                allow_legacy_metadata=getattr(args, "allow_legacy_checkpoint", False),
            )
            rows.append(row)
            for wl_rec in wlogs:
                all_window_logs.append({"method": name, **wl_rec})

    elif args.study == "architecture_ablation":
        arch_variants = [
            ("Full-HRL-VGAE", "HRL-VGAE", "none"),
            ("VGAE-to-MLP", "HRL-MLP", "VGAE replaced with MLP encoder"),
            ("No-GRU", "HRL-noGRU", "GRU temporal cell removed"),
            ("FIFO-HL", "FIFO-HL", "HL replaced with FIFO request selection"),
            ("Random-HL", "Random-HL", "HL replaced with random request selection"),
            ("Greedy-LL", "Greedy-LL", "LL replaced with least-loaded server placement"),
            ("No-Preference-State", "HRL-noPref", "Preference vector removed from policy state"),
        ]
        for name, abl_mode, comp in arch_variants:
            variant_checkpoint = args.checkpoint
            checkpoint_ablation = "HRL-VGAE"
            if abl_mode == "HRL-MLP":
                checkpoint_ablation = "HRL-MLP"
                if getattr(args, "checkpoint_template", ""):
                    variant_checkpoint = args.checkpoint_template.format(
                        topology=args.topology.lower(),
                        distribution=args.distribution.lower(),
                        workload=args.workload.lower(),
                        scenario=scen_id,
                        ablation=abl_mode,
                    )
                elif not getattr(
                    args,
                    "checkpoint_explicit",
                    args.checkpoint is not None,
                ):
                    variant_checkpoint = resolve_checkpoint(
                        load_experiment_config(),
                        args.topology,
                        args.distribution,
                        args.workload,
                        abl_mode,
                    )
            row, wlogs = _run_single_method_eval(
                method_name=name,
                ablation_mode=abl_mode,
                scenario_path=scen_path,
                checkpoint=variant_checkpoint,
                cfg=cfg,
                device=device,
                online_adaptation=args.online_adaptation,
                window_size=args.window_size,
                ablated_component=comp,
                checkpoint_ablation=checkpoint_ablation,
                allow_legacy_metadata=getattr(args, "allow_legacy_checkpoint", False),
            )
            rows.append(row)
            for wl_rec in wlogs:
                all_window_logs.append({"method": name, **wl_rec})

    elif args.study == "baseline_comparison":
        baselines = [
            ("Greedy", "DefaultBaseline", (0.5, 0.5), False),
            ("Random-HL", "Random-Fit", (0.5, 0.5), False),
            ("FIFO-HL", "GreedyFIFO", (0.5, 0.5), False),
            ("Greedy-LL", "GreedyLowLevel", (0.5, 0.5), False),
            ("Fixed-HRL-VGAE", "HRL-VGAE", (0.5, 0.5), False),
            ("Adaptive-HRL-VGAE", "HRL-VGAE", None, args.online_adaptation),
        ]
        for name, abl_mode, fixed_w, online_adapt in baselines:
            row, wlogs = _run_single_method_eval(
                method_name=name,
                ablation_mode=abl_mode,
                scenario_path=scen_path,
                checkpoint=args.checkpoint,
                cfg=cfg,
                device=device,
                fixed_weight=fixed_w,
                online_adaptation=online_adapt,
                window_size=args.window_size,
                checkpoint_ablation="HRL-VGAE",
                allow_legacy_metadata=getattr(args, "allow_legacy_checkpoint", False),
            )
            rows.append(row)
            for wl_rec in wlogs:
                all_window_logs.append({"method": name, **wl_rec})
    else:
        raise ValueError(f"Unknown single-scenario study: {args.study}")

    _write_csv(os.path.join(out_dir, "metrics.csv"), rows)
    if all_window_logs:
        _write_csv(os.path.join(out_dir, "weight_history.csv"), all_window_logs)
    _write_json(
        os.path.join(out_dir, "run_config.json"),
        {
            "mode": "single_scenario",
            "study": args.study,
            
            "scenario_path": scen_path,
            "checkpoint": args.checkpoint,
            "git_commit": get_git_commit(),
            "config": asdict(cfg),
        },
    )
    log_event(
        "EXPERIMENT",
        f"COMPLETE | Study: {args.study} | Scenario: {scen_id} | "
        f"Runs: {len(rows)} | Duration: {format_elapsed(time.perf_counter() - experiment_started)} | "
        f"Results: {out_dir}",
    )
    return out_dir


def run_full_36_evaluation(args, cfg: Config, device: torch.device) -> str:
    experiment_started = time.perf_counter()
    scenarios = enumerate_36_scenarios()
    base_dir = os.path.join(args.results_dir, "full_evaluation", "36_scenarios")
    os.makedirs(base_dir, exist_ok=True)
    summary_rows: List[Dict[str, Any]] = []

    log_event("EVAL", f"START | Full evaluation | Scenarios: {len(scenarios)} | Seed: {DEFAULT_SEED}")
    for scenario_index, (topo, dist, wl, key) in enumerate(scenarios, start=1):
        scen_path = resolve_scenario_path(topo, dist, wl)
        ckpt_path = (
            args.checkpoint_template.format(
                topology=topo.lower(),
                distribution=dist.lower(),
                workload=wl.lower(),
                scenario=key,
            )
            if args.checkpoint_template
            else args.checkpoint
        )
        scen_out = os.path.join(base_dir, topo.lower(), dist.lower(), wl.lower())
        os.makedirs(scen_out, exist_ok=True)

        if not os.path.isfile(scen_path) or not os.path.isfile(ckpt_path):
            err = f"Missing scenario ({os.path.isfile(scen_path)}) or checkpoint ({os.path.isfile(ckpt_path)})"
            summary_rows.append({
                "method": args.ablation,
                "topology": topo,
                "distribution": dist,
                "workload": wl,
                "status": f"failed: {err}",
            })
            log_event(
                "EVAL",
                f"File {scenario_index}/{len(scenarios)} | {Path(scen_path).name} | "
                f"{_scenario_label(scen_path)} | FAILED: {err}",
            )
            continue

        row, wlogs = _run_single_method_eval(
            method_name=args.ablation,
            ablation_mode=args.ablation,
            scenario_path=scen_path,
            
            checkpoint=ckpt_path,
            cfg=cfg,
            device=device,
            online_adaptation=args.online_adaptation,
            window_size=args.window_size,
            reset_weight=(cfg.pareto.controller_mode == "adaptive" and args.online_adaptation),
            allow_legacy_metadata=getattr(args, "allow_legacy_checkpoint", False),
            file_index=scenario_index,
            total_files=len(scenarios),
        )
        row["topology"] = topo
        row["distribution"] = dist
        row["workload"] = wl
        summary_rows.append(row)
        _write_csv(os.path.join(scen_out, "metrics.csv"), [row])
        if wlogs:
            _write_csv(os.path.join(scen_out, "weight_history.csv"), wlogs)
        _write_json(
            os.path.join(scen_out, "run_config.json"),
            {
                "mode": "full_36_scenarios",
                "topology": topo,
                "distribution": dist,
                "workload": wl,
                "checkpoint": ckpt_path,
                "online_adaptation": args.online_adaptation,
                "git_commit": get_git_commit(),
                "config": asdict(cfg),
            },
        )

    _write_csv(os.path.join(base_dir, "summary_36_scenarios.csv"), summary_rows)
    log_event(
        "EVAL",
        f"Aggregation COMPLETE | Scenarios: {len(scenarios)} | Runs: {len(summary_rows)} | "
        f"Duration: {format_elapsed(time.perf_counter() - experiment_started)} | Results: {base_dir}",
    )
    return base_dir


def main():
    parser = argparse.ArgumentParser(description="HRL-VGAE Experiment Runner")
    parser.add_argument("--mode", type=str, required=True, choices=["single_scenario", "full_36_scenarios"])
    parser.add_argument(
        "--study",
        type=str,
        default="preference_ablation",
        choices=["preference_ablation", "architecture_ablation", "baseline_comparison"],
    )
    parser.add_argument("--topology", type=str, default="COGENT", choices=["NSF", "CONUS", "COGENT", "nsf", "conus", "cogent"])
    parser.add_argument("--distribution", type=str, default="Uniform", choices=["Uniform", "Rural", "Urban", "Centers", "uniform", "rural", "urban", "centers"])
    parser.add_argument("--workload", type=str, default="Normal", choices=["Easy", "Normal", "Hard", "easy", "normal", "hard"])
    parser.add_argument("--scenario-id", type=str, default="0")
    parser.add_argument("--scenario-file", type=str, default="")
    parser.add_argument("--val-file", type=str, default="")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--allow-legacy-checkpoint", action="store_true")
    parser.add_argument("--checkpoint-template", type=str, default="")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--ablation", type=str, default="HRL-VGAE")
    parser.add_argument(
        "--controller-mode",
        type=str,
        default="adaptive",
        choices=["adaptive", "target_feedback", "operational_feedback", "ar_only", "fixed"],
    )
    parser.add_argument("--online-adaptation", action="store_true")
    parser.add_argument("--window-size", type=int, default=50)
    parser.add_argument("--target-ar", type=float, default=None)
    parser.add_argument("--cost-budget", type=float, default=None)
    parser.add_argument("--alpha-w", type=float, default=0.05)
    parser.add_argument("--lambda-cost", type=float, default=1.0)
    parser.add_argument("--deadband", type=float, default=0.05)
    parser.add_argument("--chebyshev-rho", type=float, default=0.05)
    args = parser.parse_args()

    log_event("EXPERIMENT", f"START | Mode: {args.mode} | Study: {args.study}")
    experiment_config = load_experiment_config()
    topology, distribution, workload = resolve_scenario(
        experiment_config,
        args.topology,
        args.distribution,
        args.workload,
    )
    args.topology = topology
    args.distribution = distribution
    args.workload = workload
    args.checkpoint_explicit = args.checkpoint is not None
    if args.checkpoint is None:
        checkpoint_ablation = (
            "HRL-VGAE"
            if args.mode == "single_scenario"
            else args.ablation
        )
        args.checkpoint = resolve_checkpoint(
            experiment_config,
            topology,
            distribution,
            workload,
            checkpoint_ablation,
        )

    cfg = Config()
    cfg.pareto.controller_mode = args.controller_mode
    cfg.pareto.target_ar = args.target_ar
    cfg.pareto.cost_budget = args.cost_budget
    cfg.pareto.alpha_w = float(args.alpha_w)
    cfg.pareto.lambda_cost = float(args.lambda_cost)
    cfg.pareto.deadband = float(args.deadband)
    cfg.pareto.chebyshev_rho = float(args.chebyshev_rho)
    cfg.experiment_scenario.topology = args.topology.upper()
    cfg.experiment_scenario.server_distribution = args.distribution.capitalize()
    cfg.experiment_scenario.workload = args.workload.capitalize()
    

    device = _resolve_device()
    if args.mode == "single_scenario":
        run_single_scenario_study(args, cfg, device)
    else:
        run_full_36_evaluation(args, cfg, device)


if __name__ == "__main__":
    main()