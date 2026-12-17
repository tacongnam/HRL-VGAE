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
from utils import (
    ParetoScalarizer,
    compute_hypervolume,
    coverage_metric,
    pareto_front,
)
from utils.pareto import (
    compute_hv_2d_min,
    compute_igd_plus,
    compute_r2_indicator,
    filter_pareto_2d_min,
    normalize_ar_cost,
)

DEFAULT_SEED = 42
DEFAULT_HV_EPS = 1e-2


def _ensure_parent(path: str):
    d = os.path.dirname(os.path.abspath(path))
    if d:
        os.makedirs(d, exist_ok=True)


def _resolve_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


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


def _compute_hv(
    scan_json: str,
    out: str,
    eps: float = DEFAULT_HV_EPS,
    baseline_json: str = "",
    ref_point: Optional[np.ndarray] = None,
    ref_front_json: str = "",
    c_min_override: Optional[float] = None,
    c_max_override: Optional[float] = None,
):
    if not os.path.isfile(scan_json):
        raise FileNotFoundError(f"Scan JSON not found: {scan_json}")
    with open(scan_json) as f:
        data = json.load(f)

    raw = np.array([[r["acc_ratio"], -r["deploy_cost"]] for r in data], dtype=np.float64)
    if raw.size == 0:
        pts = np.empty((0, 2), dtype=np.float64)
    else:
        if raw.ndim == 1:
            raw = raw.reshape(1, -1)
        pts = np.unique(raw, axis=0)

    front_pts = pareto_front([tuple(p) for p in pts]) if len(pts) else []
    costs = [float(r["deploy_cost"]) for r in data] if data else [0.0]
    c_min = float(min(costs)) if c_min_override is None else float(c_min_override)
    c_max = float(max(costs)) if c_max_override is None else float(c_max_override)
    if abs(c_max - c_min) < 1e-12:
        c_max = c_min + 1.0

    min_pts = (
        np.array(
            [normalize_ar_cost(float(r["acc_ratio"]), float(r["deploy_cost"]), c_min, c_max) for r in data],
            dtype=np.float64,
        )
        if data
        else np.empty((0, 2))
    )
    front_min = filter_pareto_2d_min(min_pts)
    hv_min = compute_hv_2d_min(front_min, np.array([1.1, 1.1]))
    r2_val = compute_r2_indicator(front_min, num_weights=101, ideal_point=np.array([0.0, 0.0]))

    igd_plus_val: Optional[float] = None
    if ref_front_json and os.path.exists(ref_front_json):
        with open(ref_front_json) as rf_f:
            rf_data = json.load(rf_f)
        rf_pts = rf_data if isinstance(rf_data, list) else rf_data.get("pareto_front_min", [])
        if rf_pts:
            rf_arr = np.array([[float(p[0]), float(p[1])] for p in rf_pts], dtype=np.float64)
            igd_plus_val = compute_igd_plus(front_min, rf_arr)

    if len(pts) == 0:
        ref = np.array([-eps, -eps], dtype=np.float64) if ref_point is None else np.asarray(ref_point, dtype=np.float64)
        hv = 0.0
    else:
        ref = np.asarray(ref_point, dtype=np.float64) if ref_point is not None else np.array([pts[:, 0].min() - eps, pts[:, 1].min() - eps])
        hv = compute_hypervolume(np.array(front_pts, dtype=np.float64), ref) if front_pts else 0.0

    front_arr = np.array(front_pts, dtype=np.float64) if front_pts else np.empty((0, 2))
    metrics_dict = {
        "hypervolume": float(hv),
        "hv_min": float(hv_min),
        "r2": float(r2_val),
        "igd_plus": float(igd_plus_val) if igd_plus_val is not None else None,
        "ref_front_used": bool(igd_plus_val is not None),
        "empty_front": len(front_pts) == 0,
        "c_min": float(c_min),
        "c_max": float(c_max),
        "ref_point_min": [1.1, 1.1],
        "reference_point": {"acc_ratio": float(ref[0]), "neg_deploy_cost": float(ref[1])},
        "pareto_front": [{"acc_ratio": float(p[0]), "deploy_cost": float(-p[1])} for p in front_pts],
        "pareto_front_min": front_min.tolist(),
        "all_points": data,
    }

    if baseline_json and os.path.exists(baseline_json):
        with open(baseline_json) as f:
            base_data = json.load(f)
        base_raw = np.array([[r["acc_ratio"], -r["deploy_cost"]] for r in base_data], dtype=np.float64)
        base_pts = np.unique(base_raw.reshape(-1, 2), axis=0) if base_raw.size else np.empty((0, 2), dtype=np.float64)
        base_front_list = pareto_front([tuple(p) for p in base_pts]) if len(base_pts) else []
        base_front = np.array(base_front_list, dtype=np.float64) if base_front_list else np.empty((0, 2), dtype=np.float64)
        c_ab = coverage_metric(front_arr, base_front, maximize=True)
        c_ba = coverage_metric(base_front, front_arr, maximize=True)
        metrics_dict["coverage_ab"] = float(c_ab)
        metrics_dict["coverage_ba"] = float(c_ba)
        metrics_dict["coverage"] = float(c_ab)

    _ensure_parent(out)
    with open(out, "w") as f:
        json.dump(metrics_dict, f, indent=2)
    print(f"HV={hv:.6f} ref={ref.tolist()}  front_size={len(front_pts)}  saved→{out}")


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
):
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    arch = ckpt.get("arch_cfg")
    if arch:
        mismatches = [
            f"{k}: ckpt={arch[k]} != cfg={v}"
            for k, v in [
                ("d_in", cfg.vgae.d_in),
                ("d_latent", cfg.vgae.d_latent),
                ("d_sfc", cfg.qnet.d_sfc),
                ("d_vnf", cfg.qnet.d_vnf),
                ("d_hl_input", cfg.d_hl_input),
                ("d_ll_input", cfg.d_ll_input),
            ]
            if k in arch and arch[k] != v
        ]
        if mismatches:
            raise ValueError(f"Incompatible checkpoint {checkpoint}: {', '.join(mismatches)}")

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
        try:
            scalarizer.controller.load_state_dict(ckpt["scalarizer_state"], override_mode=override_mode)
        except TypeError:
            scalarizer.load_state_dict(ckpt["scalarizer_state"])
            if override_mode is not None:
                scalarizer.controller.mode = override_mode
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
    cfg.inference.online_adaptation = bool(getattr(args, "online_adaptation", False))
    cfg.inference.window_size = int(getattr(args, "window_size", 50))
    cfg.inference.reset_weight = bool(getattr(args, "reset_weight", False))


def _eval_ar_cost(args):
    from scripts.train import run_episode

    cfg = Config()
    _apply_eval_cfg(args, cfg)
    device = _resolve_device()
    override_mode = getattr(args, "controller_mode", None)
    vgae, hl_agent, ll_agent, scalarizer = _load_checkpoint(
        args.checkpoint,
        cfg,
        device,
        reset_weight=cfg.inference.reset_weight,
        override_mode=override_mode,
    )

    loaded_w_acc = float(scalarizer.w_accept)
    loaded_w_cost = float(scalarizer.w_cost)
    print(
        f"[run] checkpoint={args.checkpoint} | mode={scalarizer.controller.mode} | "
        f"initial_weight=({loaded_w_acc:.4f}, {loaded_w_cost:.4f}) | "
        f"reset_weight={cfg.inference.reset_weight} | "
        f"online_adaptation={cfg.inference.online_adaptation} (window={cfg.inference.window_size})",
        flush=True,
    )

    paths = _resolve_episode_paths(args)
    if not paths:
        print(f"[run] WARNING: no episodes found under data-dir={args.data_dir}")

    results = []
    with torch.no_grad():
        for path in paths:
            if cfg.inference.online_adaptation and scalarizer.controller.mode == "adaptive":
                if hasattr(scalarizer.controller, "reset_state"):
                    scalarizer.controller.reset_state(scenario_id=os.path.basename(path), trace_id=str(DEFAULT_SEED))
                else:
                    scalarizer.controller.reset_to_initial()
            else:
                scalarizer.controller.set_weight(loaded_w_acc)

            random.seed(DEFAULT_SEED)
            hl_agent._tie_rng = random.Random(DEFAULT_SEED)
            ll_agent._tie_rng = random.Random(DEFAULT_SEED + 1)
            G, reqs, _, topo_id = parse_episode(path)
            env = NFVEnvironment(cfg)
            env.reset(G, reqs, topology_id=topo_id)
            t0 = time.perf_counter()
            stats = run_episode(
                env, vgae, hl_agent, ll_agent, None, scalarizer, cfg, device,
                train=False,
                fixed_weight=None,
                online_adaptation=cfg.inference.online_adaptation,
                adaptation_window_size=cfg.inference.window_size,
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
                "initial_w_accept": loaded_w_acc,
                "initial_w_cost": loaded_w_cost,
                "final_w_accept": float(stats.get("post_w_accept", loaded_w_acc)),
                "final_w_cost": float(stats.get("post_w_cost", loaded_w_cost)),
                "online_adaptation": cfg.inference.online_adaptation,
                "window_size": cfg.inference.window_size,
                "window_logs": stats.get("window_logs", []),
                "acc_ratio": float(stats["acceptance_ratio"]),
                "deploy_cost": deploy_cost,
                "avg_cost_per_accepted": avg_cost_per_accepted,
                "generated_requests": generated,
                "accepted": accepted,
                "rejected": rejected,
                "exec_time_s": exec_time,
                "inference_time_per_req_ms": (exec_time * 1000.0 / max(1, generated)),
                "path": path,
                "ablation": cfg.train.ablation_mode,
            }
            results.append(entry)
            print(
                f"  {os.path.basename(path)}  AR={entry['acc_ratio']:.4f}  "
                f"cost={entry['deploy_cost']:.2f}  cpa={entry['avg_cost_per_accepted']:.2f}  "
                f"w=({loaded_w_acc:.3f}->{entry['final_w_accept']:.3f})  time={exec_time:.2f}s",
                flush=True,
            )

    _ensure_parent(args.pareto_out)
    with open(args.pareto_out, "w") as f:
        json.dump(results, f, indent=2)

    if results:
        print(
            f"[ar-cost] n={len(results)}  mean_AR={np.mean([e['acc_ratio'] for e in results]):.4f}  "
            f"mean_cost={np.mean([e['deploy_cost'] for e in results]):.2f}  saved→{args.pareto_out}",
            flush=True,
        )


def _scan_pareto(args):
    from scripts.train import run_episode

    cfg = Config()
    _apply_eval_cfg(args, cfg)
    device = _resolve_device()
    vgae, hl_agent, ll_agent, scalarizer = _load_checkpoint(
        args.checkpoint,
        cfg,
        device,
        reset_weight=cfg.inference.reset_weight,
        override_mode=getattr(args, "controller_mode", None),
    )

    paths = _resolve_episode_paths(args)
    weights = [k / max(1, args.pareto_points - 1) for k in range(args.pareto_points)]
    results = []
    parsed_cache = {p: parse_episode(p) for p in paths} if len(paths) <= 50 else {}

    with torch.no_grad():
        for w_acc in weights:
            w_cost = 1.0 - w_acc
            for path in paths:
                random.seed(DEFAULT_SEED)
                hl_agent._tie_rng = random.Random(DEFAULT_SEED)
                ll_agent._tie_rng = random.Random(DEFAULT_SEED + 1)
                G, reqs, _, topo_id = parsed_cache[path] if path in parsed_cache else parse_episode(path)
                env = NFVEnvironment(cfg)
                env.reset(G, reqs, topology_id=topo_id)
                stats = run_episode(
                    env, vgae, hl_agent, ll_agent, None, scalarizer, cfg, device,
                    train=False, fixed_weight=(w_acc, w_cost),
                )
                accepted = int(stats.get("accepted", 0))
                deploy_cost = float(stats["total_deploy_cost"])
                results.append({
                    "w_accept": w_acc,
                    "w_cost": w_cost,
                    "acc_ratio": float(stats["acceptance_ratio"]),
                    "deploy_cost": deploy_cost,
                    "avg_cost_per_accepted": (deploy_cost / accepted) if accepted > 0 else 0.0,
                    "accepted": accepted,
                    "rejected": int(stats.get("rejected", 0)),
                    "path": path,
                    "ablation": cfg.train.ablation_mode,
                    "checkpoint": args.checkpoint,
                })
            w_entries = [e for e in results if abs(e["w_accept"] - w_acc) < 1e-9]
            print(
                f"  w_accept={w_acc:.2f}  acc={np.mean([e['acc_ratio'] for e in w_entries]):.4f}  "
                f"cost={np.mean([e['deploy_cost'] for e in w_entries]):.2f}"
            )

    _ensure_parent(args.pareto_out)
    with open(args.pareto_out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Pareto scan saved → {args.pareto_out}  ({len(results)} entries)")
    if args.compute_hv:
        ref_pt = np.array([args.ref_acc, -args.ref_cost], dtype=np.float64) if (args.ref_acc is not None and args.ref_cost is not None) else None
        _compute_hv(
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
    parser.add_argument("--eps", type=float, default=DEFAULT_HV_EPS)
    parser.add_argument("--pareto-scan", action="store_true")
    parser.add_argument("--ar-cost-only", action="store_true")
    parser.add_argument("--checkpoint", type=str, default="vgae_hrl_ql_checkpoint.pt")
    parser.add_argument("--data-dir", type=str, default="data/dataset_01/test")
    parser.add_argument("--single-episode", type=str, default="")
    parser.add_argument("--episodes", type=str, nargs="+", default=None)
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--pareto-points", type=int, default=11)
    parser.add_argument("--max-episodes", type=int, default=10)
    parser.add_argument("--pareto-out", type=str, default="pareto_front.json")
    parser.add_argument("--compute-hv", action="store_true")
    parser.add_argument("--hv-out", type=str, default="hv_result.json")
    parser.add_argument("--ref-acc", type=float, default=None)
    parser.add_argument("--ref-cost", type=float, default=None)
    parser.add_argument("--c-min", type=float, default=None)
    parser.add_argument("--c-max", type=float, default=None)
    parser.add_argument("--ref-front-json", type=str, default="")
    parser.add_argument(
        "--ablation",
        type=str,
        default="HRL-VGAE",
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
        choices=["adaptive", "target_feedback", "operational_feedback", "ar_only", "fixed", "random_continuous"],
    )
    parser.add_argument("--online-adaptation", action="store_true")
    parser.add_argument("--window-size", type=int, default=50)
    parser.add_argument("--reset-weight", action="store_true")
    parser.add_argument("--temporal", action="store_true")
    parser.add_argument("--no-gru", action="store_true")
    parser.add_argument("--encoder-type", type=str, default="")
    parser.add_argument("--no-pref-state", action="store_true")
    parser.add_argument("--chebyshev-rho", type=float, default=None)
    args = parser.parse_args()

    ref_pt = np.array([args.ref_acc, -args.ref_cost], dtype=np.float64) if (args.ref_acc is not None and args.ref_cost is not None) else None
    if args.ar_cost_only:
        _eval_ar_cost(args)
    elif args.pareto_scan:
        _scan_pareto(args)
    else:
        _compute_hv(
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