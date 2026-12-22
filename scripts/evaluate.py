import argparse
import glob
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Optional

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np
import torch

from agents import HLAgent, LLAgent
from config import Config
from data import discover_episodes, parse_episode
from env import NFVEnvironment
from models import MNVGAE
from experiment_config import (
    load_experiment_config,
    resolve_checkpoint,
    resolve_episode_paths as resolve_config_episode_paths,
    resolve_output_path,
    resolve_scenario,
)
from utils import (
    ParetoScalarizer,
    cost_reference_bounds_for_paths,
)
from utils.experiment_metadata import (
    validate_checkpoint_compatibility,
    validate_evaluation_split,
)
from utils.pareto_metrics import compute_hv
from utils.logger import ProgressMonitor, format_elapsed, log_event

DEFAULT_SEED = 42
DEFAULT_HV_EPS = 1e-2


def _ensure_parent(path: str):
    d = os.path.dirname(os.path.abspath(path))
    if d:
        os.makedirs(d, exist_ok=True)


def _resolve_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _restore_preference_for_test_run(
    scalarizer: ParetoScalarizer,
    checkpoint_state: dict,
    trace_id: str,
    reset_weight: bool = False,
) -> tuple[float, float]:
    scalarizer.load_state_dict(checkpoint_state)
    controller = scalarizer.controller
    if reset_weight:
        controller.reset_state(trace_id=trace_id)
    else:
        controller.trace_id = trace_id
    return scalarizer.w_accept, scalarizer.w_cost


def _resolve_episode_paths(args) -> list:
    if args.single_episode:
        return [args.single_episode]
    if getattr(args, "episodes", None):
        return list(args.episodes)
    if args.recursive:
        paths = sorted(glob.glob(os.path.join(args.data_dir, "*", "*", "*", "episode_*.json")))
    else:
        paths = discover_episodes(args.data_dir)
    if getattr(args, "max_episodes", None) and args.max_episodes > 0:
        paths = paths[: args.max_episodes]
    return paths

def _freeze_module(mod: torch.nn.Module):
    mod.eval()
    for p in mod.parameters():
        p.requires_grad_(False)


def _load_checkpoint(
    checkpoint: str,
    cfg: Config,
    device: torch.device,
    *,
    reset_weight: bool = False,
    override_mode: Optional[str] = None,
    expected_ablation: Optional[str] = None,
    evaluation_paths: Optional[list[str]] = None,
    evaluation_role: str = "test",
    allow_legacy_metadata: bool = False,
):
    with ProgressMonitor("CHECKPOINT", f"Loading evaluation checkpoint: {checkpoint}"):
        ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    ckpt_ablation = ckpt.get("ablation_mode")
    expected_ablation = (
        cfg.train.ablation_mode if expected_ablation is None else expected_ablation
    )
    if ckpt_ablation and ckpt_ablation != expected_ablation:
        raise ValueError(
            f"Incompatible checkpoint {checkpoint}: "
            f"ablation_mode={ckpt_ablation} != expected={expected_ablation}"
        )
    arch = ckpt.get("arch_cfg")
    if arch:
        mismatches = [
            f"{k}: ckpt={arch[k]} != cfg={v}"
            for k, v in [
                ("d_in", cfg.vgae.d_in),
                ("d_latent", cfg.vgae.d_latent),
                ("temporal", cfg.vgae.temporal),
                ("d_sfc", cfg.qnet.d_sfc),
                ("d_vnf", cfg.qnet.d_vnf),
                ("d_hl_input", cfg.d_hl_input),
                ("d_ll_input", cfg.d_ll_input),
                ("encoder_type", cfg.vgae.encoder_type),
            ]
            if k in arch and arch[k] != v
        ]
        if mismatches:
            raise ValueError(f"Incompatible checkpoint {checkpoint}: {', '.join(mismatches)}")
    experiment_metadata = ckpt.get("experiment_metadata")
    metadata_verified = validate_checkpoint_compatibility(
        experiment_metadata, cfg, allow_legacy=allow_legacy_metadata
    )
    if evaluation_paths is not None:
        if metadata_verified:
            validate_evaluation_split(
                evaluation_paths, experiment_metadata, role=evaluation_role
            )
        elif allow_legacy_metadata:
            log_event(
                "WARNING",
                f"Legacy checkpoint {checkpoint}: evaluation split is unverified.",
            )

    vgae = MNVGAE(cfg).to(device)
    vgae_state = ckpt["vgae"]
    if not cfg.vgae.temporal:
        vgae_state = {k: v for k, v in vgae_state.items() if not k.startswith("temporal_cell.")}
    vgae.load_state_dict(vgae_state)
    if getattr(vgae, "temporal_enabled", False) and "vgae_graph_states" in ckpt:
        vgae._graph_states = {k: v.to(device) for k, v in ckpt["vgae_graph_states"].items()}
    _freeze_module(vgae)

    scalarizer = ParetoScalarizer(cfg)
    if "scalarizer_state" in ckpt:
        scalarizer.load_state_dict(ckpt["scalarizer_state"], override_mode=override_mode)
    else:
        scalarizer.w_accept = float(ckpt.get("w_accept", 0.5))
        scalarizer.w_cost = float(ckpt.get("w_cost", 0.5))
        if override_mode is not None:
            scalarizer.controller.mode = override_mode

    if reset_weight:
        if hasattr(scalarizer.controller, "reset_state"):
            scalarizer.controller.reset_state()
        else:
            scalarizer.controller.reset_to_initial()

    hl_agent = HLAgent(cfg, device, scalarizer=scalarizer)
    hl_agent.q_net.load_state_dict(ckpt["hl_q"])
    hl_agent.target_net.load_state_dict(ckpt["hl_q"])
    hl_agent.epsilon = 0.0
    _freeze_module(hl_agent.q_net)
    _freeze_module(hl_agent.target_net)

    ll_agent = LLAgent(cfg, device, scalarizer=scalarizer)
    ll_agent.q_net.load_state_dict(ckpt["ll_q"])
    ll_agent.target_net.load_state_dict(ckpt["ll_q"])
    ll_agent.epsilon = 0.0
    _freeze_module(ll_agent.q_net)
    _freeze_module(ll_agent.target_net)

    return vgae, hl_agent, ll_agent, scalarizer


def _apply_eval_cfg(args, cfg: Config):
    cfg.train.ablation_mode = args.ablation
    cfg.train.seed = DEFAULT_SEED
    if args.ablation == "HRL-MLP":
        cfg.vgae.encoder_type = "mlp"
    elif getattr(args, "encoder_type", ""):
        cfg.vgae.encoder_type = args.encoder_type
    if args.ablation == "HRL-noGRU" or getattr(args, "no_gru", False):
        cfg.vgae.temporal = False
    elif getattr(args, "temporal", False):
        cfg.vgae.temporal = True
    if args.ablation == "HRL-noPref" or getattr(args, "no_pref_state", False):
        cfg.train.use_preference_in_state = False
    if getattr(args, "chebyshev_rho", None) is not None:
        cfg.pareto.chebyshev_rho = float(args.chebyshev_rho)
    if getattr(args, "controller_mode", None) is not None:
        cfg.pareto.controller_mode = args.controller_mode
    if getattr(args, "target_ar", None) is not None:
        cfg.pareto.target_ar = float(args.target_ar)
    if getattr(args, "cost_budget", None) is not None:
        cfg.pareto.cost_budget = float(args.cost_budget)
    cfg.inference.online_adaptation = bool(getattr(args, "online_adaptation", False))
    cfg.inference.window_size = int(getattr(args, "window_size", 50))
    cfg.inference.reset_weight = bool(getattr(args, "reset_weight", False))


def _eval_ar_cost(args):
    from scripts.train import run_episode

    cfg = Config()
    _apply_eval_cfg(args, cfg)
    device = _resolve_device()
    override_mode = getattr(args, "controller_mode", None)
    with ProgressMonitor("SCENARIO_LOADING", "Resolving evaluation episode paths"):
        paths = _resolve_episode_paths(args)
    vgae, hl_agent, ll_agent, scalarizer = _load_checkpoint(
        args.checkpoint,
        cfg,
        device,
        reset_weight=cfg.inference.reset_weight,
        override_mode=override_mode,
        evaluation_paths=paths,
        allow_legacy_metadata=getattr(args, "allow_legacy_checkpoint", False),
    )

    checkpoint_w_acc = float(scalarizer.w_accept)
    checkpoint_w_cost = float(scalarizer.w_cost)
    checkpoint_preference_state = scalarizer.state_dict()
    log_event(
        "EVAL",
        f"START | Checkpoint: {args.checkpoint} | Mode: {scalarizer.controller.mode} | "
        f"checkpoint_weight=({checkpoint_w_acc:.4f}, {checkpoint_w_cost:.4f}) | "
        "episode_start=checkpoint_preference_state | "
        f"reset_weight={cfg.inference.reset_weight} | "
        f"online_adaptation={cfg.inference.online_adaptation} (window={cfg.inference.window_size})",
    )

    cost_bounds = cost_reference_bounds_for_paths(paths, cfg)
    if not paths:
        log_event("WARNING", f"No episodes found under data-dir={args.data_dir}")

    results = []
    with torch.no_grad():
        eval_started = time.perf_counter()
        for scenario_index, path in enumerate(paths, start=1):
            run_initial_w_acc, run_initial_w_cost = _restore_preference_for_test_run(
                scalarizer,
                checkpoint_preference_state,
                trace_id=os.path.basename(path),
                reset_weight=cfg.inference.reset_weight,
            )

            random.seed(DEFAULT_SEED)
            hl_agent._tie_rng = random.Random(DEFAULT_SEED)
            ll_agent._tie_rng = random.Random(DEFAULT_SEED + 1)
            scenario = Path(path).parent.name
            log_event(
                "EVAL",
                f"Scenario {scenario_index}/{len(paths)} | {scenario} | "
                f"Seed: {DEFAULT_SEED} | START",
            )
            t0 = time.perf_counter()
            with ProgressMonitor(
                "EVAL",
                f"Scenario {scenario_index}/{len(paths)} | {scenario} | Seed: {DEFAULT_SEED}",
                log_interval_steps=getattr(args, "log_interval_steps", 25),
                log_interval_seconds=getattr(args, "log_interval_seconds", 30.0),
            ) as eval_monitor:
                G, reqs, _, topo_id = parse_episode(path)
                env = NFVEnvironment(cfg)
                env.reset(G, reqs, topology_id=topo_id)

                def report_progress(progress):
                    eval_monitor.report(
                        f"Scenario: {scenario} | Seed: {DEFAULT_SEED} | "
                        f"Accepted: {progress['accepted']} | Rejected: {progress['rejected']} | "
                        f"AR: {progress['acceptance_ratio']:.3f} | "
                        f"Cost: {progress['total_deploy_cost']:.2f}",
                        current=progress["requests_processed"],
                        total=progress["total_requests"],
                        unit="requests",
                    )

                stats = run_episode(
                    env, vgae, hl_agent, ll_agent, None, scalarizer, cfg, device,
                    train=False,
                    fixed_weight=None,
                    online_adaptation=cfg.inference.online_adaptation,
                    adaptation_window_size=cfg.inference.window_size,
                    cost_reference_bounds=cost_bounds[str(Path(path).resolve())],
                    progress_callback=report_progress,
                )
            exec_time = time.perf_counter() - t0
            accepted = int(stats.get("accepted", 0))
            rejected = int(stats.get("rejected", 0))
            generated = int(stats.get("generated_requests", accepted + rejected))
            deploy_cost = float(stats["total_deploy_cost"])
            avg_cost_per_accepted = deploy_cost / accepted if accepted > 0 else 0.0
            entry = {
                "checkpoint": args.checkpoint,
                "controller_mode": scalarizer.controller.mode,
                "initial_w_accept": run_initial_w_acc,
                "initial_w_cost": run_initial_w_cost,
                "final_w_accept": float(stats.get("post_w_accept", run_initial_w_acc)),
                "final_w_cost": float(stats.get("post_w_cost", run_initial_w_cost)),
                "online_adaptation": cfg.inference.online_adaptation,
                "window_size": cfg.inference.window_size,
                "window_logs": stats.get("window_logs", []),
                "acc_ratio": float(stats["acceptance_ratio"]),
                "deploy_cost": deploy_cost,
                "avg_cost_per_accepted": avg_cost_per_accepted,
                "cost_per_accepted": (
                    avg_cost_per_accepted if accepted > 0 else None
                ),
                "normalized_cost": stats["normalized_cost"],
                "cost_reference_min": stats["cost_reference_min"],
                "cost_reference_max": stats["cost_reference_max"],
                "generated_requests": generated,
                "accepted": accepted,
                "rejected": rejected,
                "exec_time_s": exec_time,
                "inference_time_per_req_ms": (exec_time * 1000.0 / max(1, generated)),
                "path": path,
                "ablation": cfg.train.ablation_mode,
            }
            results.append(entry)
            log_event(
                "EVAL",
                f"Scenario {scenario_index}/{len(paths)} COMPLETE | {os.path.basename(path)} | "
                f"Accepted: {accepted} | Rejected: {rejected} | AR={entry['acc_ratio']:.4f} | "
                f"cost_total={entry['deploy_cost']:.2f}  "
                f"cost_per_accepted={entry['avg_cost_per_accepted']:.2f}  "
                f"normalized_cost={entry['normalized_cost']}  "
                f"w=({run_initial_w_acc:.3f}->{entry['final_w_accept']:.3f})  "
                f"Elapsed: {format_elapsed(exec_time)}",
            )

    _ensure_parent(args.pareto_out)
    with open(args.pareto_out, "w") as f:
        json.dump(results, f, indent=2)

    if results:
        log_event(
            "EVAL",
            f"Aggregation COMPLETE | Scenarios: {len(results)} | "
            f"mean_AR={np.mean([e['acc_ratio'] for e in results]):.4f} | "
            f"mean_cost={np.mean([e['deploy_cost'] for e in results]):.2f} | "
            f"Duration: {format_elapsed(time.perf_counter() - eval_started)} | "
            f"Results: {args.pareto_out}",
        )


def _scan_pareto(args):
    from scripts.train import run_episode

    cfg = Config()
    _apply_eval_cfg(args, cfg)
    device = _resolve_device()
    with ProgressMonitor("SCENARIO_LOADING", "Resolving Pareto-scan episode paths"):
        paths = _resolve_episode_paths(args)
    if not paths:
        raise FileNotFoundError("No evaluation episodes were resolved for the Pareto scan.")
    vgae, hl_agent, ll_agent, scalarizer = _load_checkpoint(
        args.checkpoint,
        cfg,
        device,
        reset_weight=cfg.inference.reset_weight,
        override_mode=getattr(args, "controller_mode", None),
        evaluation_paths=paths,
        allow_legacy_metadata=getattr(args, "allow_legacy_checkpoint", False),
    )

    if args.pareto_points < 1:
        raise ValueError("--pareto-points must be at least one.")
    weights = [k / max(1, args.pareto_points - 1) for k in range(args.pareto_points)]
    results = []
    parsed_cache = {}
    path_errors = {}
    with ProgressMonitor(
        "SCENARIO_LOADING",
        f"Parsing {len(paths)} scenarios for a {len(weights)}-weight Pareto scan",
    ) as parse_monitor:
        for index, path in enumerate(paths, start=1):
            try:
                parsed_cache[path] = parse_episode(path)
            except Exception as exc:
                path_errors[path] = f"{type(exc).__name__}: {exc}"
            parse_monitor.report(
                f"Scenario: {Path(path).parent.name}",
                current=index,
                total=len(paths),
                unit="scenarios",
            )
    valid_paths = [path for path in paths if path in parsed_cache]
    cost_bounds = {}
    bounds_error = None
    if valid_paths:
        try:
            cost_bounds = cost_reference_bounds_for_paths(valid_paths, cfg)
        except Exception as exc:
            bounds_error = f"{type(exc).__name__}: {exc}"

    total_evaluations = len(paths) * len(weights)
    completed_evaluations = 0
    eval_started = time.perf_counter()
    log_event(
        "EVAL",
        f"START | Pareto scan | Scenarios: {len(paths)} | Weights: {len(weights)} | "
        f"Seeds: {DEFAULT_SEED}",
    )
    with torch.no_grad():
        for w_acc in weights:
            w_cost = 1.0 - w_acc
            for scenario_index, path in enumerate(paths, start=1):
                entry = {
                    "w_accept": w_acc,
                    "w_cost": w_cost,
                    "path": path,
                    "scenario_id": os.path.abspath(os.path.dirname(path)),
                    "episode_id": os.path.basename(path),
                    "ablation": cfg.train.ablation_mode,
                    "checkpoint": args.checkpoint,
                    "expected_scan_points": len(weights),
                }
                error = path_errors.get(path) or bounds_error
                if error is not None:
                    entry.update({"scan_status": "failed", "error": error})
                    results.append(entry)
                    completed_evaluations += 1
                    log_event(
                        "EVAL",
                        f"Scenario {scenario_index}/{len(paths)} | {Path(path).parent.name} | "
                        f"w_accept={w_acc:.2f} | FAILED: {error}",
                    )
                    continue
                try:
                    random.seed(DEFAULT_SEED)
                    hl_agent._tie_rng = random.Random(DEFAULT_SEED)
                    ll_agent._tie_rng = random.Random(DEFAULT_SEED + 1)
                    G, reqs, _, topo_id = parsed_cache[path]
                    env = NFVEnvironment(cfg)
                    env.reset(G, reqs, topology_id=topo_id)
                    with ProgressMonitor(
                        "EVAL",
                        f"Scenario {scenario_index}/{len(paths)} | {Path(path).parent.name} | "
                        f"Seed: {DEFAULT_SEED} | Weight: ({w_acc:.2f}, {w_cost:.2f})",
                        log_interval_steps=getattr(args, "log_interval_steps", 25),
                        log_interval_seconds=getattr(args, "log_interval_seconds", 30.0),
                    ) as eval_monitor:
                        def report_progress(progress):
                            eval_monitor.report(
                                f"Accepted: {progress['accepted']} | Rejected: {progress['rejected']} | "
                                f"AR: {progress['acceptance_ratio']:.3f} | "
                                f"Cost: {progress['total_deploy_cost']:.2f}",
                                current=progress["requests_processed"],
                                total=progress["total_requests"],
                                unit="requests",
                            )

                        stats = run_episode(
                            env, vgae, hl_agent, ll_agent, None, scalarizer, cfg, device,
                            train=False, fixed_weight=(w_acc, w_cost),
                            cost_reference_bounds=cost_bounds[str(Path(path).resolve())],
                            progress_callback=report_progress,
                        )
                    accepted = int(stats.get("accepted", 0))
                    deploy_cost = float(stats["total_deploy_cost"])
                    entry.update({
                        "acc_ratio": float(stats["acceptance_ratio"]),
                        "deploy_cost": deploy_cost,
                        "avg_cost_per_accepted": (deploy_cost / accepted) if accepted > 0 else 0.0,
                        "cost_per_accepted": (deploy_cost / accepted) if accepted > 0 else None,
                        "normalized_cost": stats["normalized_cost"],
                        "cost_reference_min": stats["cost_reference_min"],
                        "cost_reference_max": stats["cost_reference_max"],
                        "accepted": accepted,
                        "rejected": int(stats.get("rejected", 0)),
                        "scan_status": "completed",
                    })
                except Exception as exc:
                    entry.update(
                        {"scan_status": "failed", "error": f"{type(exc).__name__}: {exc}"}
                    )
                results.append(entry)
                completed_evaluations += 1
                log_event(
                    "EVAL",
                    f"Scenario {scenario_index}/{len(paths)} | {Path(path).parent.name} | "
                    f"Weight: ({w_acc:.2f}, {w_cost:.2f}) | "
                    f"Requests: {entry.get('accepted', 0) + entry.get('rejected', 0)} | "
                    f"AR: {entry.get('acc_ratio', 'N/A')} | "
                    f"Cost: {entry.get('deploy_cost', 'N/A')} | "
                    f"Scan: {completed_evaluations}/{total_evaluations}",
                )
            w_entries = [e for e in results if abs(e["w_accept"] - w_acc) < 1e-9]
            completed = [e for e in w_entries if e["scan_status"] == "completed"]
            norm_costs = [e["normalized_cost"] for e in completed if e["normalized_cost"] is not None]
            norm_cost_text = f"{np.mean(norm_costs):.4f}" if norm_costs else "N/A"
            if completed:
                log_event(
                    "EVAL",
                    f"Weight aggregation COMPLETE | w_accept={w_acc:.2f} | "
                    f"acc={np.mean([e['acc_ratio'] for e in completed]):.4f}  "
                    f"cost_total={np.mean([e['deploy_cost'] for e in completed]):.2f}  "
                    f"normalized_cost={norm_cost_text}",
                )
            else:
                log_event("EVAL", f"Weight aggregation COMPLETE | w_accept={w_acc:.2f} | no completed points")

    _ensure_parent(args.pareto_out)
    with open(args.pareto_out, "w") as f:
        json.dump(results, f, indent=2)
    log_event(
        "EVAL",
        f"Pareto scan COMPLETE | {len(results)} entries | "
        f"Duration: {format_elapsed(time.perf_counter() - eval_started)} | Results: {args.pareto_out}",
    )
    if args.compute_hv:
        ref_pt = np.array([args.ref_acc, -args.ref_cost], dtype=np.float64) if (args.ref_acc is not None and args.ref_cost is not None) else None
        compute_hv(
            args.pareto_out,
            args.hv_out,
            DEFAULT_HV_EPS,
            ref_point=ref_pt,
            ref_front_json=args.ref_front_json,
            c_min_override=args.c_min,
            c_max_override=args.c_max,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scan-json", type=str, default="pareto_front.json")
    parser.add_argument("--out", type=str, default="hv_result.json")
    parser.add_argument(
        "--eps",
        type=float,
        default=DEFAULT_HV_EPS,
        help="Fixed margin beyond normalized objective bounds for the shared HV reference.",
    )
    parser.add_argument("--pareto-scan", action="store_true")
    parser.add_argument("--ar-cost-only", action="store_true")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument(
        "--allow-legacy-checkpoint",
        action="store_true",
        help="Permit checkpoint evaluation without verifiable configuration and split metadata.",
    )
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--single-episode", type=str, default="")
    parser.add_argument("--episodes", type=str, nargs="+", default=None)
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--pareto-points", type=int, default=11)
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--pareto-out", type=str, default=None)
    parser.add_argument("--compute-hv", action="store_true")
    parser.add_argument("--hv-out", type=str, default="hv_result.json")
    parser.add_argument("--ref-acc", type=float, default=None)
    parser.add_argument("--ref-cost", type=float, default=None, help="Reference normalized cost (0-1).")
    parser.add_argument("--c-min", type=float, default=None, help="Scenario reference minimum for cost per accepted SFC.")
    parser.add_argument("--c-max", type=float, default=None, help="Scenario reference maximum for cost per accepted SFC.")
    parser.add_argument("--ref-front-json", type=str, default="")
    parser.add_argument(
        "--ablation",
        type=str,
        default=None,
        choices=[
            "DefaultBaseline", "Greedy",
            "Random-Fit", "Random-HL",
            "GreedyFIFO", "FIFO-HL",
            "GreedyLowLevel", "Greedy-LL",
            "HRL-VGAE", "HRL-noVGAE", "HRL-MLP", "HRL-noGRU", "HRL-noPref",
        ],
    )
    parser.add_argument(
        "--controller-mode",
        type=str,
        default=None,
        choices=["adaptive", "target_feedback", "operational_feedback", "ar_only", "fixed"],
    )
    parser.add_argument("--target-ar", type=float, default=None)
    parser.add_argument("--cost-budget", type=float, default=None)
    parser.add_argument("--online-adaptation", action="store_true")
    parser.add_argument("--window-size", type=int, default=50)
    parser.add_argument("--log-interval-steps", type=int, default=25)
    parser.add_argument("--log-interval-seconds", type=float, default=30.0)
    parser.add_argument("--reset-weight", action="store_true")
    parser.add_argument("--temporal", action="store_true")
    parser.add_argument("--no-gru", action="store_true")
    parser.add_argument("--encoder-type", type=str, default="")
    parser.add_argument("--no-pref-state", action="store_true")
    parser.add_argument("--chebyshev-rho", type=float, default=None)
    parser.add_argument("--topology", type=str, default=None)
    parser.add_argument("--distribution", type=str, default=None)
    parser.add_argument("--difficulty", "--workload", dest="difficulty", type=str, default=None)
    args = parser.parse_args()

    log_event("EVAL", "START | Initializing evaluation")
    experiment_config = load_experiment_config()
    topology, distribution, difficulty = resolve_scenario(
        experiment_config,
        args.topology,
        args.distribution,
        args.difficulty,
    )
    args.ablation = args.ablation or experiment_config["experiment"]["ablation"]
    if args.max_episodes is None:
        args.max_episodes = int(experiment_config["evaluation"]["max_episodes"])
    if args.pareto_points is None:
        args.pareto_points = int(experiment_config["evaluation"]["pareto_points"])
    if args.checkpoint is None:
        args.checkpoint = resolve_checkpoint(
            experiment_config, topology, distribution, difficulty, args.ablation
        )
    if args.episodes is None and not args.single_episode:
        with ProgressMonitor(
            "SCENARIO_LOADING",
            f"Resolving test episodes for {topology}-{distribution}-{difficulty}",
        ):
            args.episodes = resolve_config_episode_paths(
                experiment_config,
                topology,
                distribution,
                difficulty,
                args.max_episodes,
            )
    if args.pareto_out is None:
        args.pareto_out = resolve_output_path(
            experiment_config, topology, distribution, difficulty, args.ablation
        )

    ref_pt = np.array([args.ref_acc, -args.ref_cost], dtype=np.float64) if (args.ref_acc is not None and args.ref_cost is not None) else None
    if args.ar_cost_only:
        _eval_ar_cost(args)
    elif args.pareto_scan:
        _scan_pareto(args)
    else:
        compute_hv(
            args.scan_json,
            args.out,
            args.eps,
            ref_point=ref_pt,
            ref_front_json=args.ref_front_json,
            c_min_override=args.c_min,
            c_max_override=args.c_max,
        )


if __name__ == "__main__":
    main()