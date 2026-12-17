import argparse
import csv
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
from scripts.evaluate import _freeze_module, _load_checkpoint, _resolve_device
from scripts.train import run_episode, set_seeds
from utils import AdaptivePreferenceController, ParetoScalarizer

TOPOLOGIES = ("NSF", "CONUS", "COGENT")
DISTRIBUTIONS = ("Uniform", "Rural", "Urban", "Centers")
WORKLOADS = ("Easy", "Normal", "Hard")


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
    """Return the exact 36 (topology, distribution, workload, scenario_key) combinations."""
    scenarios = []
    for topo in TOPOLOGIES:
        for dist in DISTRIBUTIONS:
            for wl in WORKLOADS:
                key = f"{topo.lower()}_{dist.lower()}_{wl.lower()}"
                scenarios.append((topo, dist, wl, key))
    return scenarios


def resolve_scenario_path(
    topology: str,
    distribution: str,
    workload: str,
    testcase_dir: str = "data/testcase",
    scenario_file: str = "",
) -> str:
    if scenario_file:
        return scenario_file
    key = f"{topology.lower()}_{distribution.lower()}_{workload.lower()}"
    return os.path.join(_ROOT, testcase_dir, f"{key}.json")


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
    if len(weights) >= 2:
        osc = float(np.mean(np.abs(np.diff(weights))))
    else:
        osc = 0.0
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
    candidates: Tuple[float, ...] = (0.1, 0.3, 0.5, 0.7, 0.9),
) -> float:
    """Select Fixed-Validation weight using validation data ONLY (never test data)."""
    if not val_episode_path or not os.path.isfile(val_episode_path):
        raise FileNotFoundError(
            "Fixed-Validation requires a valid --val-file so the fixed weight is never selected from test data."
        )
    vgae, hl_agent, ll_agent, scalarizer = _load_checkpoint(checkpoint, cfg, device, reset_weight=False)
    G, reqs, _, topo_id = parse_episode(val_episode_path)
    best_w = 0.5
    best_score = -1e18
    with torch.no_grad():
        for w in candidates:
            set_seeds(cfg.train.seed)
            hl_agent._tie_rng = random.Random(cfg.train.seed)
            ll_agent._tie_rng = random.Random(cfg.train.seed + 1)
            env = NFVEnvironment(cfg)
            env.reset(G, reqs, topology_id=topo_id)
            st = run_episode(
                env, vgae, hl_agent, ll_agent, None, scalarizer, cfg, device,
                train=False, fixed_weight=(w, 1.0 - w),
            )
            ar = float(st["acceptance_ratio"])
            cpa = float(st["avg_cost_per_accepted"])
            target_ar = cfg.pareto.target_ar if cfg.pareto.target_ar is not None else 0.8
            budget = cfg.pareto.cost_budget if cfg.pareto.cost_budget is not None else max(1.0, cpa)
            score = ar - max(0.0, target_ar - ar) - 0.1 * max(0.0, (cpa - budget) / max(1.0, budget))
            if score > best_score:
                best_score = score
                best_w = w
    return float(best_w)


def _run_single_method_eval(
    *,
    method_name: str,
    ablation_mode: str,
    scenario_path: str,
    scenario_id: str,
    checkpoint: str,
    cfg: Config,
    device: torch.device,
    seed: int,
    fixed_weight: Optional[Tuple[float, float]] = None,
    online_adaptation: bool = False,
    window_size: int = 50,
    reset_weight: bool = False,
    ablated_component: str = "",
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    cfg_run = Config()
    cfg_run.network = cfg.network
    cfg_run.sfc = cfg.sfc
    cfg_run.vgae = cfg.vgae
    cfg_run.qnet = cfg.qnet
    cfg_run.reward = cfg.reward
    cfg_run.deploy_cost = cfg.deploy_cost
    cfg_run.pareto = cfg.pareto
    cfg_run.train.seed = int(seed)
    cfg_run.train.ablation_mode = ablation_mode
    cfg_run.train.use_preference_in_state = (ablation_mode != "HRL-noPref")

    if ablation_mode == "HRL-MLP":
        cfg_run.vgae.encoder_type = "mlp"
    else:
        cfg_run.vgae.encoder_type = cfg.vgae.encoder_type
    if ablation_mode == "HRL-noGRU":
        cfg_run.vgae.temporal = False

    set_seeds(seed)

    if checkpoint and os.path.isfile(checkpoint) and ablation_mode not in ("DefaultBaseline", "Greedy", "Random-Fit", "Random-HL", "GreedyFIFO", "FIFO-HL"):
        try:
            vgae, hl_agent, ll_agent, scalarizer = _load_checkpoint(
                checkpoint, cfg_run, device, reset_weight=reset_weight
            )
            ckpt_used = checkpoint
        except ValueError:
            # Architecture-ablated models (e.g., HRL-MLP, HRL-noVGAE) may not match default checkpoint dimensions
            # if a matching checkpoint is not provided; instantiate fresh frozen model in that case.
            controller = AdaptivePreferenceController(cfg_run.pareto, seed=seed, validate_targets=False)
            scalarizer = ParetoScalarizer(cfg_run, controller=controller)
            vgae = MNVGAE(cfg_run).to(device)
            hl_agent = HLAgent(cfg_run, device, scalarizer=scalarizer)
            ll_agent = LLAgent(cfg_run, device, scalarizer=scalarizer)
            _freeze_module(vgae)
            _freeze_module(hl_agent.q_net)
            _freeze_module(ll_agent.q_net)
            hl_agent.epsilon = 0.0
            ll_agent.epsilon = 0.0
            ckpt_used = "untrained_arch_ablation"
    else:
        controller = AdaptivePreferenceController(cfg_run.pareto, seed=seed, validate_targets=False)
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

    G, reqs, _, topo_id = parse_episode(scenario_path)
    env = NFVEnvironment(cfg_run)
    env.reset(G, reqs, topology_id=topo_id)

    t0 = time.perf_counter()
    with torch.no_grad():
        stats = run_episode(
            env,
            vgae,
            hl_agent,
            ll_agent,
            None,
            scalarizer,
            cfg_run,
            device,
            train=False,
            fixed_weight=fixed_weight,
            online_adaptation=online_adaptation,
            adaptation_window_size=window_size,
        )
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
        "scenario_id": scenario_id,
        "scenario_path": scenario_path,
        "checkpoint": ckpt_used,
        "seed": int(seed),
        "git_commit": get_git_commit() or "",
        "acceptance_ratio": float(stats["acceptance_ratio"]),
        "total_deploy_cost": total_cost,
        "cost_per_accepted": float(cpa) if cpa is not None else 0.0,
        "generated_requests": generated,
        "accepted_requests": accepted,
        "rejected_requests": rejected,
        "inference_time_per_req_ms": (exec_time * 1000.0 / max(1, generated)),
        "exec_time_s": exec_time,
        "online_adaptation": bool(online_adaptation),
        "window_size": int(window_size),
        "init_w_acc": float(stats["w_accept"]),
        "init_w_cost": float(stats["w_cost"]),
        **adapt_metrics,
        "status": "ok",
    }
    return row, win_logs


def _write_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _write_json(path: str, payload: Any) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2, default=str)


def run_single_scenario_study(args, cfg: Config, device: torch.device) -> str:
    topo = args.topology
    dist = args.distribution
    wl = args.workload
    scen_path = resolve_scenario_path(topo, dist, wl, scenario_file=args.scenario_file)
    if not os.path.isfile(scen_path):
        raise FileNotFoundError(f"Selected scenario file not found: {scen_path}")
    scen_id = f"{topo.lower()}_{dist.lower()}_{wl.lower()}_s{args.scenario_id}"

    out_dir = os.path.join(args.results_dir, "single_scenario", args.study, scen_id)
    os.makedirs(out_dir, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    all_window_logs: List[Dict[str, Any]] = []

    if args.study == "preference_ablation":
        # Validate operational targets for Adaptive-New
        if cfg.pareto.target_ar is None or cfg.pareto.cost_budget is None:
            raise ValueError(
                "preference_ablation requires --target-ar and --cost-budget for Adaptive-New."
            )
        val_w = _select_validation_weight(args.val_file, args.checkpoint, cfg, device) if args.val_file else 0.5
        variants = [
            ("Fixed-0.5", "fixed", (0.5, 0.5), False, args.window_size),
            ("Fixed-Validation", "fixed", (val_w, 1.0 - val_w), False, args.window_size),
            ("Adaptive-Old", "ar_only", None, True, args.window_size),
            ("Adaptive-New", "operational_feedback", None, True, args.window_size),
            ("Random-Continuous", "random_continuous", None, True, args.window_size),
            ("Adaptive-PerRequest", "operational_feedback", None, True, 1),
            ("Adaptive-Window", "operational_feedback", None, True, args.window_size),
        ]
        for seed in args.seeds:
            for name, ctrl_mode, fixed_w, online_adapt, win_sz in variants:
                cfg.pareto.controller_mode = ctrl_mode
                row, wlogs = _run_single_method_eval(
                    method_name=name,
                    ablation_mode="HRL-VGAE",
                    scenario_path=scen_path,
                    scenario_id=scen_id,
                    checkpoint=args.checkpoint,
                    cfg=cfg,
                    device=device,
                    seed=seed,
                    fixed_weight=fixed_w,
                    online_adaptation=online_adapt,
                    window_size=win_sz,
                    reset_weight=(name == "Fixed-0.5"),
                )
                rows.append(row)
                for wl_rec in wlogs:
                    all_window_logs.append({"method": name, "seed": seed, **wl_rec})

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
        for seed in args.seeds:
            for name, abl_mode, comp in arch_variants:
                row, wlogs = _run_single_method_eval(
                    method_name=name,
                    ablation_mode=abl_mode,
                    scenario_path=scen_path,
                    scenario_id=scen_id,
                    checkpoint=args.checkpoint,
                    cfg=cfg,
                    device=device,
                    seed=seed,
                    online_adaptation=args.online_adaptation,
                    window_size=args.window_size,
                    ablated_component=comp,
                )
                rows.append(row)
                for wl_rec in wlogs:
                    all_window_logs.append({"method": name, "seed": seed, **wl_rec})

    elif args.study == "baseline_comparison":
        baselines = [
            ("Greedy", "DefaultBaseline", (0.5, 0.5), False),
            ("Random-HL", "Random-Fit", (0.5, 0.5), False),
            ("FIFO-HL", "GreedyFIFO", (0.5, 0.5), False),
            ("Greedy-LL", "GreedyLowLevel", (0.5, 0.5), False),
            ("Fixed-HRL-VGAE", "HRL-VGAE", (0.5, 0.5), False),
            ("Adaptive-HRL-VGAE", "HRL-VGAE", None, args.online_adaptation),
        ]
        for seed in args.seeds:
            for name, abl_mode, fixed_w, online_adapt in baselines:
                row, wlogs = _run_single_method_eval(
                    method_name=name,
                    ablation_mode=abl_mode,
                    scenario_path=scen_path,
                    scenario_id=scen_id,
                    checkpoint=args.checkpoint,
                    cfg=cfg,
                    device=device,
                    seed=seed,
                    fixed_weight=fixed_w,
                    online_adaptation=online_adapt,
                    window_size=args.window_size,
                )
                rows.append(row)
                for wl_rec in wlogs:
                    all_window_logs.append({"method": name, "seed": seed, **wl_rec})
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
            "scenario_id": scen_id,
            "scenario_path": scen_path,
            "seeds": args.seeds,
            "checkpoint": args.checkpoint,
            "git_commit": get_git_commit(),
            "config": asdict(cfg),
        },
    )
    print(f"[single_scenario:{args.study}] scenario={scen_id} | rows={len(rows)} -> {out_dir}")
    return out_dir


def run_full_36_evaluation(args, cfg: Config, device: torch.device) -> str:
    scenarios = enumerate_36_scenarios()
    assert len(scenarios) == 36
    base_dir = os.path.join(args.results_dir, "full_evaluation", "36_scenarios")
    os.makedirs(base_dir, exist_ok=True)
    summary_rows: List[Dict[str, Any]] = []

    for topo, dist, wl, key in scenarios:
        scen_path = resolve_scenario_path(topo, dist, wl)
        ckpt_path = args.checkpoint_template.format(
            topology=topo.lower(),
            distribution=dist.lower(),
            workload=wl.lower(),
            scenario=key,
        ) if args.checkpoint_template else args.checkpoint

        scen_out = os.path.join(base_dir, topo.lower(), dist.lower(), wl.lower())
        os.makedirs(scen_out, exist_ok=True)

        if not os.path.isfile(scen_path) or not os.path.isfile(ckpt_path):
            err = f"Missing scenario ({os.path.isfile(scen_path)}) or checkpoint ({os.path.isfile(ckpt_path)}): {scen_path}, {ckpt_path}"
            if args.strict:
                raise FileNotFoundError(err)
            summary_rows.append({
                "method": args.ablation,
                "scenario_id": key,
                "topology": topo,
                "distribution": dist,
                "workload": wl,
                "status": f"failed: {err}",
            })
            continue

        scen_rows = []
        scen_wh = []
        for seed in args.seeds:
            row, wlogs = _run_single_method_eval(
                method_name=args.ablation,
                ablation_mode=args.ablation,
                scenario_path=scen_path,
                scenario_id=key,
                checkpoint=ckpt_path,
                cfg=cfg,
                device=device,
                seed=seed,
                online_adaptation=args.online_adaptation,
                window_size=args.window_size,
                reset_weight=False,
            )
            row["topology"] = topo
            row["distribution"] = dist
            row["workload"] = wl
            scen_rows.append(row)
            summary_rows.append(row)
            for wl_rec in wlogs:
                scen_wh.append({"seed": seed, **wl_rec})

        _write_csv(os.path.join(scen_out, "metrics.csv"), scen_rows)
        if scen_wh:
            _write_csv(os.path.join(scen_out, "weight_history.csv"), scen_wh)
        _write_json(
            os.path.join(scen_out, "run_config.json"),
            {
                "mode": "full_36_scenarios",
                "topology": topo,
                "distribution": dist,
                "workload": wl,
                "scenario_id": key,
                "checkpoint": ckpt_path,
                "seeds": args.seeds,
                "online_adaptation": args.online_adaptation,
                "git_commit": get_git_commit(),
                "config": asdict(cfg),
            },
        )

    _write_csv(os.path.join(base_dir, "summary_36_scenarios.csv"), summary_rows)
    print(f"[full_36_scenarios] scenarios={len(scenarios)} | rows={len(summary_rows)} -> {base_dir}")
    return base_dir


def main():
    parser = argparse.ArgumentParser(description="HRL-VGAE Experiment Runner (Single-Scenario & Full 36-Scenario)")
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
    parser.add_argument("--scenario-id", type=int, default=0)
    parser.add_argument("--scenario-file", type=str, default="")
    parser.add_argument("--val-file", type=str, default="")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/cogent_uniform_normal.pt")
    parser.add_argument("--checkpoint-template", type=str, default="")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--ablation", type=str, default="HRL-VGAE")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--online-adaptation", action="store_true")
    parser.add_argument("--window-size", type=int, default=50)
    parser.add_argument("--target-ar", type=float, default=None)
    parser.add_argument("--cost-budget", type=float, default=None)
    parser.add_argument("--alpha-w", type=float, default=0.05)
    parser.add_argument("--lambda-cost", type=float, default=1.0)
    parser.add_argument("--deadband", type=float, default=0.05)
    parser.add_argument("--s-ar", type=float, default=None)
    parser.add_argument("--s-c", type=float, default=None)
    parser.add_argument("--chebyshev-rho", type=float, default=0.05)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    cfg = Config()
    cfg.pareto.target_ar = args.target_ar
    cfg.pareto.cost_budget = args.cost_budget
    cfg.pareto.alpha_w = float(args.alpha_w)
    cfg.pareto.lambda_cost = float(args.lambda_cost)
    cfg.pareto.deadband = float(args.deadband)
    cfg.pareto.s_ar = args.s_ar
    cfg.pareto.s_c = args.s_c
    cfg.pareto.chebyshev_rho = float(args.chebyshev_rho)
    cfg.experiment_scenario.topology = args.topology.upper()
    cfg.experiment_scenario.server_distribution = args.distribution.capitalize()
    cfg.experiment_scenario.workload = args.workload.capitalize()
    cfg.experiment_scenario.scenario_id = int(args.scenario_id)

    device = _resolve_device(args.device)
    if args.mode == "single_scenario":
        run_single_scenario_study(args, cfg, device)
    else:
        run_full_36_evaluation(args, cfg, device)


if __name__ == "__main__":
    main()
