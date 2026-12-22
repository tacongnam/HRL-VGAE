import argparse
import copy
import csv
import json
import os
import sys
import time
import tracemalloc
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.optim as optim

from agents.hl_agent import HLAgent
from agents.ll_agent import LLAgent
from config import Config
from env.nfv_env import NFVEnvironment
from models import MNVGAE
from scripts.train import run_episode, set_seeds
from utils.pareto import ParetoScalarizer
from utils.stats_agg import bootstrap_ci, descriptive_stats
from utils.logger import format_elapsed, log_event

_PROGRESS_STARTED_AT = time.perf_counter()


def _run_episode_with_progress_log(
    env,
    vgae,
    hl,
    ll,
    vgae_opt,
    scalarizer,
    cfg,
    device,
    *,
    stage: str,
    detail: str,
    **kwargs,
):
    started_at = time.perf_counter()
    try:
        stats = run_episode(env, vgae, hl, ll, vgae_opt, scalarizer, cfg, device, **kwargs)
    except Exception as exc:
        log_event(stage, f"{detail} | FAILED: {type(exc).__name__}: {exc}")
        raise
    duration = time.perf_counter() - started_at
    accepted = int(stats.get("accepted", 0))
    rejected = int(stats.get("rejected", 0))
    requests = int(stats.get("generated_requests", accepted + rejected))
    if stage == "TRAIN":
        log_event(
            "TRAIN",
            f"{detail} | Accepted: {accepted} | Rejected: {rejected} | "
            f"AR: {stats['acceptance_ratio']:.3f} | Cost: {stats['total_deploy_cost']:.2f} | "
            f"Duration: {format_elapsed(duration)} | "
            f"Elapsed: {format_elapsed(time.perf_counter() - _PROGRESS_STARTED_AT)}",
        )
    else:
        log_event(
            "EVAL",
            f"Scenario COMPLETE | {detail} | Requests: {requests} | "
            f"Accepted: {accepted} | Rejected: {rejected} | "
            f"AR: {stats['acceptance_ratio']:.3f} | Cost: {stats['total_deploy_cost']:.2f} | "
            f"Duration: {format_elapsed(duration)}",
        )
    return stats


def _make_models(cfg: Config, device: torch.device, freeze_vgae: bool = False, freeze_rl: bool = False):
    vgae = MNVGAE(cfg).to(device)
    hl = HLAgent(cfg, device)
    ll = LLAgent(cfg, device)
    vgae_opt = None if freeze_vgae else optim.Adam(vgae.parameters(), lr=cfg.vgae.lr)
    if freeze_vgae:
        for p in vgae.parameters():
            p.requires_grad_(False)
    if freeze_rl:
        for p in hl.q_net.parameters():
            p.requires_grad_(False)
        for p in ll.q_net.parameters():
            p.requires_grad_(False)
    return vgae, hl, ll, vgae_opt


def _eval_once(cfg: Config, vgae, hl, ll, device: torch.device, eval_seed: int = 999) -> Dict[str, float]:
    set_seeds(eval_seed)
    env = NFVEnvironment(cfg, seed=eval_seed)
    env.reset()
    sc = ParetoScalarizer(cfg)
    hl_eps, ll_eps = hl.epsilon, ll.epsilon
    hl.epsilon = 0.0
    ll.epsilon = 0.0
    t0 = time.perf_counter()
    res = _run_episode_with_progress_log(
        env, vgae, hl, ll, None, sc, cfg, device,
        stage="EVAL",
        detail=f"Evaluation scenario | Seed: {eval_seed}",
        train=False,
    )
    dt = time.perf_counter() - t0
    hl.epsilon, ll.epsilon = hl_eps, ll_eps
    return {
        "acc_ratio": float(res["acceptance_ratio"]),
        "deploy_cost": float(res["total_deploy_cost"]),
        "eval_time_s": dt,
    }


def run_exp1_trained_vs_untrained(cfg: Config, device: torch.device, out_dir: Path, epochs: int = 10):
    variants = [
        ("untrained", 0, False, False),
        ("partial", max(1, epochs // 2), False, False),
        ("trained_full", epochs, False, False),
        ("frozen_vgae", epochs, True, False),
        ("frozen_rl", epochs, False, True),
    ]
    rows = []
    for variant_index, (name, ep, f_vgae, f_rl) in enumerate(variants, start=1):
        log_event("EXPERIMENT", f"Variant {variant_index}/{len(variants)} START | {name}")
        set_seeds(cfg.train.seed)
        vgae, hl, ll, vgae_opt = _make_models(cfg, device, freeze_vgae=f_vgae, freeze_rl=f_rl)
        sc = ParetoScalarizer(cfg)
        env = NFVEnvironment(cfg)
        t0 = time.perf_counter()
        for e in range(ep):
            env.reset()
            _run_episode_with_progress_log(
                env, vgae, hl, ll, vgae_opt, sc, cfg, device,
                stage="TRAIN" if not f_rl else "EVAL",
                detail=f"Variant: {name} | Episode: {e + 1}/{ep}",
                train=not f_rl,
            )
        train_time = time.perf_counter() - t0
        ev = _eval_once(cfg, vgae, hl, ll, device)
        rows.append({"variant": name, "epochs": ep, "train_time_s": train_time, **ev})
        log_event("EXPERIMENT", f"Variant {variant_index}/{len(variants)} COMPLETE | {name}")
    _write_csv(out_dir / "exp1_trained_vs_untrained.csv", rows)
    return rows


def run_exp2_convergence(cfg: Config, device: torch.device, out_dir: Path, epochs: int = 10):
    set_seeds(cfg.train.seed)
    vgae, hl, ll, vgae_opt = _make_models(cfg, device)
    sc = ParetoScalarizer(cfg)
    env = NFVEnvironment(cfg)
    rows = []
    cum_time = 0.0
    for e in range(1, epochs + 1):
        t0 = time.perf_counter()
        env.reset()
        tr = _run_episode_with_progress_log(
            env, vgae, hl, ll, vgae_opt, sc, cfg, device,
            stage="TRAIN",
            detail=f"Convergence episode {e}/{epochs}",
            train=True,
        )
        ep_time = time.perf_counter() - t0
        cum_time += ep_time
        ev = _eval_once(cfg, vgae, hl, ll, device)
        rows.append({
            "epoch": e,
            "vgae_loss": float(tr.get("vgae_loss", 0.0)),
            "hl_loss": float(tr.get("hl_loss", 0.0)),
            "ll_loss": float(tr.get("ll_loss", 0.0)),
            "epoch_time_s": ep_time,
            "cum_time_s": cum_time,
            **ev,
        })
    _write_csv(out_dir / "exp2_convergence.csv", rows)
    return rows


def run_exp3_budget(cfg: Config, device: torch.device, out_dir: Path, budgets: List[int]):
    rows = []
    for b in budgets:
        log_event("EXPERIMENT", f"Budget {b} START | Episodes: {b}")
        set_seeds(cfg.train.seed)
        vgae, hl, ll, vgae_opt = _make_models(cfg, device)
        sc = ParetoScalarizer(cfg)
        env = NFVEnvironment(cfg)
        t0 = time.perf_counter()
        for e in range(b):
            env.reset()
            _run_episode_with_progress_log(
                env, vgae, hl, ll, vgae_opt, sc, cfg, device,
                stage="TRAIN",
                detail=f"Budget: {b} | Episode: {e + 1}/{b}",
                train=True,
            )
        train_time = time.perf_counter() - t0
        ev = _eval_once(cfg, vgae, hl, ll, device)
        rows.append({"budget_epochs": b, "train_time_s": train_time, **ev})
        log_event("EXPERIMENT", f"Budget {b} COMPLETE")
    _write_csv(out_dir / "exp3_budget_sensitivity.csv", rows)
    return rows


def run_exp5_multiseed(cfg: Config, device: torch.device, out_dir: Path, seeds: List[int], epochs: int = 10):
    per_run = []
    for s in seeds:
        log_event("EXPERIMENT", f"Seed {s} START | Episodes: {epochs}")
        cfg_run = copy.deepcopy(cfg)
        cfg_run.train.seed = int(s)
        set_seeds(s)
        vgae, hl, ll, vgae_opt = _make_models(cfg_run, device)
        sc = ParetoScalarizer(cfg_run)
        env = NFVEnvironment(cfg_run, seed=s)
        t0 = time.perf_counter()
        for e in range(epochs):
            env.reset()
            _run_episode_with_progress_log(
                env, vgae, hl, ll, vgae_opt, sc, cfg_run, device,
                stage="TRAIN",
                detail=f"Seed: {s} | Episode: {e + 1}/{epochs}",
                train=True,
            )
        train_time = time.perf_counter() - t0
        ev = _eval_once(cfg_run, vgae, hl, ll, device, eval_seed=9000 + s)
        per_run.append({"seed": s, "train_time_s": train_time, **ev})
        log_event("EXPERIMENT", f"Seed {s} COMPLETE")
    _write_csv(out_dir / "exp5_multiseed_runs.csv", per_run)

    summary = {}
    for key in ("acc_ratio", "deploy_cost", "train_time_s"):
        vals = [r[key] for r in per_run]
        ds = descriptive_stats(vals)
        m, lo, hi = bootstrap_ci(vals)
        summary[key] = {**ds, "ci95_lo": lo, "ci95_hi": hi}
    (out_dir / "exp5_multiseed_summary.json").write_text(json.dumps(summary, indent=2))
    return per_run, summary


def run_exp6_cost_vs_perf(cfg: Config, device: torch.device, out_dir: Path, epochs: int = 10):
    tracemalloc.start()
    set_seeds(cfg.train.seed)
    vgae, hl, ll, vgae_opt = _make_models(cfg, device)
    untrained_ev = _eval_once(cfg, vgae, hl, ll, device)
    sc = ParetoScalarizer(cfg)
    env = NFVEnvironment(cfg)
    t0 = time.perf_counter()
    for e in range(epochs):
        env.reset()
        _run_episode_with_progress_log(
            env, vgae, hl, ll, vgae_opt, sc, cfg, device,
            stage="TRAIN",
            detail=f"Cost-performance episode {e + 1}/{epochs}",
            train=True,
        )
    train_time = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    trained_ev = _eval_once(cfg, vgae, hl, ll, device)
    row = {
        "epochs": epochs,
        "train_time_s": train_time,
        "avg_epoch_time_s": train_time / max(1, epochs),
        "peak_memory_mb": peak_bytes / (1024.0 * 1024.0),
        "untrained_ar": untrained_ev["acc_ratio"],
        "trained_ar": trained_ev["acc_ratio"],
        "ar_gain": trained_ev["acc_ratio"] - untrained_ev["acc_ratio"],
        "untrained_cost": untrained_ev["deploy_cost"],
        "trained_cost": trained_ev["deploy_cost"],
        "eval_latency_s": trained_ev["eval_time_s"],
    }
    _write_csv(out_dir / "exp6_cost_vs_performance.csv", [row])
    return row


def _write_csv(path: Path, rows: List[Dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    global _PROGRESS_STARTED_AT
    _PROGRESS_STARTED_AT = time.perf_counter()
    experiment_started = time.perf_counter()
    p = argparse.ArgumentParser(description="HRL-VGAE Training Effectiveness Experiments")
    p.add_argument("--exp", choices=["exp1", "exp2", "exp3", "exp5", "exp6", "all"], default="all")
    p.add_argument("--nodes", type=int, default=20)
    p.add_argument("--horizon", type=int, default=40)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--out-dir", type=str, default="results/training_effectiveness")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    p.add_argument("--budgets", type=int, nargs="+", default=[0, 5, 10, 20])
    args = p.parse_args()

    log_event(
        "EXPERIMENT",
        f"START | Training-effectiveness study: {args.exp} | Epochs: {args.epochs}",
    )
    cfg = Config()
    cfg.network.num_nodes = args.nodes
    cfg.train.episode_horizon = args.horizon
    device = torch.device("cpu")
    out_dir = Path(args.out_dir)

    if args.exp in ("exp1", "all"):
        run_exp1_trained_vs_untrained(cfg, device, out_dir, epochs=args.epochs)
    if args.exp in ("exp2", "all"):
        run_exp2_convergence(cfg, device, out_dir, epochs=args.epochs)
    if args.exp in ("exp3", "all"):
        run_exp3_budget(cfg, device, out_dir, budgets=args.budgets)
    if args.exp in ("exp5", "all"):
        run_exp5_multiseed(cfg, device, out_dir, seeds=args.seeds, epochs=args.epochs)
    if args.exp in ("exp6", "all"):
        run_exp6_cost_vs_perf(cfg, device, out_dir, epochs=args.epochs)
    log_event(
        "EXPERIMENT",
        f"COMPLETE | Study: {args.exp} | Duration: "
        f"{format_elapsed(time.perf_counter() - experiment_started)} | Results: {out_dir}",
    )


if __name__ == "__main__":
    main()
