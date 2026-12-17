import argparse
import json
import os
import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
import glob
import math
import random
import numpy as np
import torch

from typing import Optional
from config import Config
from env import NFVEnvironment
from models import MNVGAE
from agents import HLAgent, LLAgent
from utils import (
    ParetoScalarizer,
    pareto_front,
    compute_hypervolume,
    coverage_metric,
)
from utils.pareto import (
    normalize_ar_cost,
    filter_pareto_2d_min,
    compute_hv_2d_min,
    compute_r2_indicator,
    compute_igd_plus,
)
from data import parse_episode, discover_episodes


def _ensure_parent(path: str):
    d = os.path.dirname(os.path.abspath(path))
    if d:
        os.makedirs(d, exist_ok=True)


def _resolve_episode_paths(args) -> list:
    if args.single_episode:
        return [args.single_episode]
    if getattr(args, "episodes", None):
        return list(args.episodes)
    if args.recursive:
        paths = sorted(
            glob.glob(os.path.join(args.data_dir, "*", "*", "*", "episode_*.json"))
        )
    else:
        paths = discover_episodes(args.data_dir)
    if getattr(args, "max_episodes", None) and args.max_episodes > 0:
        paths = paths[:args.max_episodes]
    return paths


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_arg.startswith("cuda") and not torch.cuda.is_available():
        print(f"[WARN] --device={device_arg} requested but CUDA unavailable; falling back to cpu", flush=True)
        return torch.device("cpu")
    return torch.device(device_arg)


def _compute_hv(
    scan_json: str,
    out: str,
    eps: float,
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

    raw = np.array(
        [[r["acc_ratio"], -r["deploy_cost"]] for r in data],
        dtype=np.float64,
    )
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

    min_pts = np.array([normalize_ar_cost(float(r["acc_ratio"]), float(r["deploy_cost"]), c_min, c_max) for r in data], dtype=np.float64) if data else np.empty((0, 2))
    front_min = filter_pareto_2d_min(min_pts)
    hv_min = compute_hv_2d_min(front_min, np.array([1.1, 1.1]))
    r2_val = compute_r2_indicator(front_min, num_weights=101, ideal_point=np.array([0.0, 0.0]))

    igd_plus_val: Optional[float] = None
    if ref_front_json:
        if os.path.exists(ref_front_json):
            with open(ref_front_json) as rf_f:
                rf_data = json.load(rf_f)
            rf_pts = rf_data if isinstance(rf_data, list) else rf_data.get("pareto_front_min", [])
            if rf_pts:
                rf_arr = np.array([[float(p[0]), float(p[1])] for p in rf_pts], dtype=np.float64)
                igd_plus_val = compute_igd_plus(front_min, rf_arr)
        else:
            print(f"[WARN] --ref-front-json not found: {ref_front_json}; IGD+ left as None", flush=True)

    if len(pts) == 0:
        ref = (
            np.array([-eps, -eps], dtype=np.float64)
            if ref_point is None
            else np.asarray(ref_point, dtype=np.float64)
        )
        hv = 0.0
    else:
        if ref_point is not None:
            ref = np.asarray(ref_point, dtype=np.float64)
        else:
            ref = np.array([pts[:, 0].min() - eps, pts[:, 1].min() - eps])
        hv = (
            compute_hypervolume(np.array(front_pts, dtype=np.float64), ref)
            if front_pts
            else 0.0
        )

    front_arr = np.array(front_pts, dtype=np.float64) if front_pts else np.empty((0, 2))

    metrics_dict = {
        "hypervolume": float(hv),
        "hv_min": float(hv_min),
        "r2": float(r2_val),
        "igd_plus": float(igd_plus_val) if igd_plus_val is not None else None,
        "ref_front_used": bool(igd_plus_val is not None),
        "empty_front": len(front_pts) == 0,
        "objective_definition": {
            "acc_ratio": "maximize",
            "deploy_cost": "minimize",
            "normalized_space": ["1 - acc_ratio (minimize)", "(deploy_cost - c_min)/(c_max - c_min) (minimize)"],
        },
        "c_min": float(c_min),
        "c_max": float(c_max),
        "ref_point_min": [1.1, 1.1],
        "out_of_bounds_points_count": int(np.sum((min_pts[:, 0] >= 1.1) | (min_pts[:, 1] >= 1.1))) if len(min_pts) else 0,
        "reference_point": {
            "acc_ratio": float(ref[0]),
            "neg_deploy_cost": float(ref[1]),
        },
        "pareto_front": [
            {"acc_ratio": float(p[0]), "deploy_cost": float(-p[1])} for p in front_pts
        ],
        "pareto_front_min": front_min.tolist(),
        "all_points": data,
    }

    if baseline_json and os.path.exists(baseline_json):
        with open(baseline_json) as f:
            base_data = json.load(f)
        base_raw = np.array(
            [[r["acc_ratio"], -r["deploy_cost"]] for r in base_data],
            dtype=np.float64,
        )
        if base_raw.size == 0:
            base_pts = np.empty((0, 2), dtype=np.float64)
        else:
            if base_raw.ndim == 1:
                base_raw = base_raw.reshape(1, -1)
            base_pts = np.unique(base_raw, axis=0)
        base_front_list = (
            pareto_front([tuple(p) for p in base_pts]) if len(base_pts) else []
        )
        base_front = (
            np.array(base_front_list, dtype=np.float64)
            if base_front_list
            else np.empty((0, 2), dtype=np.float64)
        )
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
):
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    arch = ckpt.get("arch_cfg")
    if arch:
        mismatches = [
            f"{k}: ckpt={arch[k]} != cfg={v}"
            for k, v in [("d_in", cfg.vgae.d_in), ("d_latent", cfg.vgae.d_latent),
                         ("d_sfc", cfg.qnet.d_sfc), ("d_vnf", cfg.qnet.d_vnf),
                         ("d_hl_input", cfg.d_hl_input), ("d_ll_input", cfg.d_ll_input)]
            if k in arch and arch[k] != v
        ]
        if mismatches:
            raise ValueError(f"Incompatible checkpoint {checkpoint}: {', '.join(mismatches)}")
    vgae = MNVGAE(cfg).to(device)
    vgae_state = ckpt["vgae"]
    if not cfg.vgae.temporal:
        vgae_state = {k: v for k, v in vgae_state.items() if not k.startswith("temporal_cell.")}
    try:
        vgae.load_state_dict(vgae_state)
        hl_q_state, ll_q_state = ckpt["hl_q"], ckpt["ll_q"]
    except RuntimeError as e:
        raise ValueError(f"Incompatible legacy checkpoint {checkpoint} for current model architecture: {e}") from e
    if getattr(vgae, "temporal_enabled", False) and "vgae_graph_states" in ckpt:
        vgae._graph_states = {k: v.to(device) for k, v in ckpt["vgae_graph_states"].items()}
    _freeze_module(vgae)

    scalarizer = ParetoScalarizer(cfg)
    if "scalarizer_state" in ckpt:
        scalarizer.load_state_dict(ckpt["scalarizer_state"])
    else:
        scalarizer.w_accept = float(ckpt.get("w_accept", 0.5))
        scalarizer.w_cost = float(ckpt.get("w_cost", 0.5))

    if reset_weight:
        scalarizer.controller.reset_to_initial()

    hl_agent = HLAgent(cfg, device, scalarizer=scalarizer)
    try:
        hl_agent.q_net.load_state_dict(hl_q_state)
        hl_agent.target_net.load_state_dict(hl_q_state)
    except RuntimeError as e:
        raise ValueError(f"Incompatible HL checkpoint {checkpoint}: {e}") from e
    hl_agent.epsilon = 0.0
    _freeze_module(hl_agent.q_net)
    _freeze_module(hl_agent.target_net)

    ll_agent = LLAgent(cfg, device, scalarizer=scalarizer)
    try:
        ll_agent.q_net.load_state_dict(ll_q_state)
        ll_agent.target_net.load_state_dict(ll_q_state)
    except RuntimeError as e:
        raise ValueError(f"Incompatible LL checkpoint {checkpoint}: {e}") from e
    ll_agent.epsilon = 0.0
    _freeze_module(ll_agent.q_net)
    _freeze_module(ll_agent.target_net)

    return vgae, hl_agent, ll_agent, scalarizer


def _apply_eval_cfg(args, cfg: Config):
    cfg.train.ablation_mode = args.ablation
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
    if args.seed is not None:
        cfg.train.seed = int(args.seed)
    cfg.inference.online_adaptation = bool(getattr(args, "online_adaptation", False))
    cfg.inference.window_size = int(getattr(args, "window_size", 50))
    cfg.inference.reset_weight = bool(getattr(args, "reset_weight", False))


def _eval_ar_cost(args):
    import time
    from scripts.train import run_episode

    cfg = Config()
    _apply_eval_cfg(args, cfg)
    device = _resolve_device(args.device)
    vgae, hl_agent, ll_agent, scalarizer = _load_checkpoint(
        args.checkpoint, cfg, device, reset_weight=cfg.inference.reset_weight
    )

    loaded_w_acc = float(scalarizer.w_accept)
    loaded_w_cost = float(scalarizer.w_cost)
    print(
        f"[run] checkpoint={args.checkpoint} | "
        f"initial_weight=({loaded_w_acc:.4f}, {loaded_w_cost:.4f}) | "
        f"reset_weight={cfg.inference.reset_weight} | "
        f"online_adaptation={cfg.inference.online_adaptation} "
        f"(window={cfg.inference.window_size})",
        flush=True,
    )

    paths = _resolve_episode_paths(args)
    if not paths:
        print(f"[run] WARNING: no episodes found under data-dir={args.data_dir}")

    results = []
    with torch.no_grad():
        for path in paths:
            # Reset controller back to the loaded checkpoint weight per independent episode
            scalarizer.controller.set_weight(loaded_w_acc)
            random.seed(cfg.train.seed)
            hl_agent._tie_rng = random.Random(cfg.train.seed)
            ll_agent._tie_rng = random.Random(cfg.train.seed + 1)
            G, reqs, _, topo_id = parse_episode(path)
            env = NFVEnvironment(cfg)
            env.reset(G, reqs, topology_id=topo_id)
            t0 = time.perf_counter()
            stats = run_episode(
                env,
                vgae,
                hl_agent,
                ll_agent,
                None,
                scalarizer,
                cfg,
                device,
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
                "initial_w_accept": loaded_w_acc,
                "initial_w_cost": loaded_w_cost,
                "final_w_accept": float(stats.get("post_w_accept", loaded_w_acc)),
                "final_w_cost": float(stats.get("post_w_cost", loaded_w_cost)),
                "w_accept": float(stats.get("post_w_accept", loaded_w_acc)),
                "w_cost": float(stats.get("post_w_cost", loaded_w_cost)),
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
                "seed": int(cfg.train.seed),
            }
            results.append(entry)
            print(
                f"  {os.path.basename(path)}  AR={entry['acc_ratio']:.4f}  "
                f"cost={entry['deploy_cost']:.2f}  "
                f"cpa={entry['avg_cost_per_accepted']:.2f}  "
                f"acc={entry['accepted']} rej={entry['rejected']}  "
                f"w=({loaded_w_acc:.3f}->{entry['final_w_accept']:.3f})  "
                f"time={exec_time:.2f}s",
                flush=True,
            )

    out_path = args.ar_cost_out or args.pareto_out
    _ensure_parent(out_path)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    if results:
        mean_ar = float(np.mean([e["acc_ratio"] for e in results]))
        mean_cost = float(np.mean([e["deploy_cost"] for e in results]))
        print(
            f"[ar-cost] n={len(results)}  mean_AR={mean_ar:.4f}  "
            f"mean_cost={mean_cost:.2f}  saved→{out_path}",
            flush=True,
        )
    else:
        print(f"[ar-cost] n=0  saved→{out_path}", flush=True)


def _scan_pareto(args):
    from scripts.train import run_episode

    cfg = Config()
    _apply_eval_cfg(args, cfg)
    device = _resolve_device(args.device)
    vgae, hl_agent, ll_agent, scalarizer = _load_checkpoint(
        args.checkpoint, cfg, device, reset_weight=cfg.inference.reset_weight
    )

    paths = _resolve_episode_paths(args)
    if not paths:
        print(f"[pareto] WARNING: no episodes found under data-dir={args.data_dir}")

    weights = [k / max(1, args.pareto_points - 1) for k in range(args.pareto_points)]
    results = []
    parsed_cache = {p: parse_episode(p) for p in paths} if len(paths) <= 50 else {}

    with torch.no_grad():
        for w_acc in weights:
            w_cost = 1.0 - w_acc
            for path in paths:
                random.seed(cfg.train.seed)
                hl_agent._tie_rng = random.Random(cfg.train.seed)
                ll_agent._tie_rng = random.Random(cfg.train.seed + 1)
                G, reqs, _, topo_id = parsed_cache[path] if path in parsed_cache else parse_episode(path)
                env = NFVEnvironment(cfg)
                env.reset(G, reqs, topology_id=topo_id)
                stats = run_episode(
                    env,
                    vgae,
                    hl_agent,
                    ll_agent,
                    None,
                    scalarizer,
                    cfg,
                    device,
                    train=False,
                    fixed_weight=(w_acc, w_cost),
                )
                accepted = int(stats.get("accepted", 0))
                rejected = int(stats.get("rejected", 0))
                deploy_cost = float(stats["total_deploy_cost"])
                avg_cost_per_accepted = deploy_cost / accepted if accepted > 0 else 0.0
                results.append(
                    {
                        "w_accept": w_acc,
                        "w_cost": w_cost,
                        "acc_ratio": float(stats["acceptance_ratio"]),
                        "deploy_cost": deploy_cost,
                        "avg_cost_per_accepted": avg_cost_per_accepted,
                        "accepted": accepted,
                        "rejected": rejected,
                        "path": path,
                        "ablation": cfg.train.ablation_mode,
                        "seed": int(cfg.train.seed),
                        "checkpoint": args.checkpoint,
                    }
                )

            w_entries = [e for e in results if abs(e["w_accept"] - w_acc) < 1e-9]
            mean_acc = np.mean([e['acc_ratio'] for e in w_entries])
            mean_cost = np.mean([e['deploy_cost'] for e in w_entries])
            mean_avg_cost = np.mean([e['avg_cost_per_accepted'] for e in w_entries])
            print(
                f"  w_accept={w_acc:.2f}  "
                f"acc={mean_acc:.4f}  "
                f"cost={mean_cost:.2f}  "
                f"avg_cost_per_accepted={mean_avg_cost:.2f}"
            )

    _ensure_parent(args.pareto_out)
    with open(args.pareto_out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Pareto scan saved → {args.pareto_out}  ({len(results)} entries)")
    if args.compute_hv:
        ref_pt = None
        if args.ref_acc is not None and args.ref_cost is not None:
            ref_pt = np.array([args.ref_acc, -args.ref_cost], dtype=np.float64)
        _compute_hv(
            args.pareto_out,
            args.hv_out,
            args.hv_eps,
            ref_point=ref_pt,
            ref_front_json=args.ref_front_json,
            c_min_override=args.c_min,
            c_max_override=args.c_max,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scan-json", type=str, default="pareto_front.json")
    parser.add_argument("--out", type=str, default="hv_result.json")
    parser.add_argument("--eps", type=float, default=1e-2)
    parser.add_argument(
        "--pareto-scan",
        action="store_true",
        help="Full Pareto weight-grid scan",
    )
    parser.add_argument(
        "--ar-cost-only",
        action="store_true",
        help="Evaluate AR + deploy_cost only, using weights from checkpoint (no Pareto grid)",
    )
    parser.add_argument("--checkpoint", type=str, default="vgae_hrl_ql_checkpoint.pt")
    parser.add_argument("--data-dir", type=str, default="data/dataset_01/test")
    parser.add_argument("--single-episode", type=str, default="")
    parser.add_argument("--episodes", type=str, nargs="+", default=None)
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--pareto-points", type=int, default=11)
    parser.add_argument("--max-episodes", type=int, default=10)
    parser.add_argument("--pareto-out", type=str, default="pareto_front.json")
    parser.add_argument(
        "--ar-cost-out",
        type=str,
        default="",
        help="Output path for --ar-cost-only (default: same as --pareto-out)",
    )
    parser.add_argument("--compute-hv", action="store_true")
    parser.add_argument("--hv-out", type=str, default="hv_result.json")
    parser.add_argument("--hv-eps", type=float, default=1e-2)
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
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--online-adaptation", action="store_true")
    parser.add_argument("--window-size", type=int, default=50)
    parser.add_argument("--reset-weight", action="store_true")
    parser.add_argument("--temporal", action="store_true")
    parser.add_argument("--no-gru", action="store_true")
    parser.add_argument("--encoder-type", type=str, default="")
    parser.add_argument("--no-pref-state", action="store_true")
    parser.add_argument("--chebyshev-rho", type=float, default=None)
    args = parser.parse_args()

    ref_pt = None
    if args.ref_acc is not None and args.ref_cost is not None:
        ref_pt = np.array([args.ref_acc, -args.ref_cost], dtype=np.float64)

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