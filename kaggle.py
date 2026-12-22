"""
Kaggle experiment runner for HRL-VGAE.

Topology : nsf, cogent, conus
Allocation: centers, uniform, rural, urban
Difficulty: easy, normal, hard
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
from utils.logger import ProgressMonitor, format_elapsed, log_event

PROJECT_ROOT = Path(__file__).resolve().parent

TOPOLOGIES = ("nsf", "cogent", "conus")
ALLOCATIONS = ("centers", "uniform", "rural", "urban")
DIFFICULTIES = ("easy", "normal", "hard")

ABLATIONS = ("DefaultBaseline", "Random-Fit", "GreedyFIFO", "GreedyLowLevel", "HRL-VGAE", "HRL-noVGAE")
DEFAULT_ABLATION = "HRL-VGAE"

NUM_TEST_EPISODES = 10
PARETO_POINTS = 11
PASSES_PER_FILE = 1
WARMUP_EPOCHS = 4
DEFAULT_SEED = 42


def ablation_suffix(ablation: str) -> str:
    return "" if ablation == DEFAULT_ABLATION else f"_{ablation}"


def experiment_id_for(topology: str, allocation: str, difficulty: str, ablation: str) -> str:
    return f"{topology}_{allocation}_{difficulty}{ablation_suffix(ablation)}"


def ensure_dir(path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _atomic_write_json(path: Path, data: Any):
    ensure_dir(path.parent)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2, allow_nan=False)
    os.replace(tmp, path)


def _remove_files(*paths: Path):
    for p in paths:
        try:
            if p and p.is_file():
                p.unlink()
        except OSError:
            pass


def _safe_float(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _fmt(val: Optional[float], digits: int = 4) -> str:
    return f"{val:.{digits}f}" if val is not None else "N/A"


def testcase_path(testcase_dir: Path, topology: str, allocation: str, difficulty: str) -> Path:
    return testcase_dir / f"{topology}_{allocation}_{difficulty}.json"


def resolve_testcase_dir(path: Path) -> Path:
    if path.is_dir():
        return path
    rel_candidate = PROJECT_ROOT / path
    if rel_candidate.is_dir():
        return rel_candidate
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.is_dir():
        for candidate in kaggle_input.glob("**/testcase"):
            if candidate.is_dir():
                return candidate
    return path


def shared_test_dir(test_root: Path, topology: str, allocation: str, difficulty: str) -> Path:
    return test_root / topology / allocation / difficulty


def _list_episode_files(d: Path) -> List[Path]:
    return sorted(d.glob("episode_*.json")) if d.is_dir() else []


def run_cmd(cmd: Sequence[str]) -> int:
    command = " ".join(str(part) for part in cmd)
    with ProgressMonitor("SUBPROCESS", f"Running command: {command}") as monitor:
        proc = subprocess.Popen(
            list(cmd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        if proc.stdout is None:
            raise RuntimeError(f"Failed to capture subprocess output: {command}")
        for line in proc.stdout:
            print(line, end="", flush=True)
            monitor_detail = line.strip()
            if monitor_detail:
                # Child output is live progress, but its counters remain owned by the child.
                monitor.set_stage("SUBPROCESS", f"Command: {cmd[0]} | {monitor_detail[:240]}")
        return_code = proc.wait()
        if return_code != 0:
            monitor.finish(RuntimeError(f"Subprocess exited with code {return_code}"))
    if return_code != 0:
        log_event("ERROR", f"Subprocess exit={return_code}: {command}")
    return return_code


def ensure_shared_test_episodes(
    topology: str,
    allocation: str,
    difficulty: str,
    testcase_dir: Path,
    test_root: Path,
) -> List[Path]:
    out_dir = shared_test_dir(test_root, topology, allocation, difficulty)
    existing = _list_episode_files(out_dir)
    if len(existing) >= NUM_TEST_EPISODES:
        return existing[:NUM_TEST_EPISODES]

    tc = testcase_path(testcase_dir, topology, allocation, difficulty)
    if not tc.is_file():
        log_event("ERROR", f"Testcase missing: {tc}")
        return existing

    log_event(
        "SCENARIO_LOADING",
        f"Generating test episodes for {topology}_{allocation}_{difficulty}",
    )
    if len(existing) == 0:
        ensure_dir(out_dir)
        cmd = [
            sys.executable, str(PROJECT_ROOT / "data" / "generate_episodes.py"),
            "--topology", str(tc),
            "--num-episodes", str(NUM_TEST_EPISODES),
            "--infer-cfg",
            "--scheme", difficulty.lower(),
            "--seed", str(DEFAULT_SEED),
            "--out-dir", str(out_dir),
        ]
        run_cmd(cmd)
        return _list_episode_files(out_dir)[:NUM_TEST_EPISODES]

    present_ids = set()
    for p in existing:
        try:
            present_ids.add(int(p.stem.split("_", 1)[1]))
        except (IndexError, ValueError):
            present_ids.add(-1)
    missing_ids = [i for i in range(NUM_TEST_EPISODES) if i not in present_ids][: NUM_TEST_EPISODES - len(existing)]
    for ep_id in missing_ids:
        tmp_dir = out_dir / f"_tmp_ep{ep_id}"
        ensure_dir(tmp_dir)
        cmd = [
            sys.executable, str(PROJECT_ROOT / "data" / "generate_episodes.py"),
            "--topology", str(tc),
            "--num-episodes", "1",
            "--infer-cfg",
            "--scheme", difficulty.lower(),
            "--seed", str(DEFAULT_SEED + ep_id),
            "--out-dir", str(tmp_dir),
        ]
        if run_cmd(cmd) == 0:
            tmp_files = sorted(tmp_dir.glob("episode_*.json"))
            if tmp_files:
                tmp_files[0].rename(out_dir / f"episode_{ep_id:04d}.json")
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return _list_episode_files(out_dir)[:NUM_TEST_EPISODES]


def _load_pareto_indicators():
    root_str = str(PROJECT_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    from utils.pareto_indicator import (
        build_pareto_set_from_scan,
        normalize_pareto_objectives,
        compute_hv_normalized,
        compute_r2,
        compute_igd_plus,
        build_empirical_reference_front,
    )
    from utils.pareto import compute_hypervolume, non_dominated_2d_fast
    return (
        build_pareto_set_from_scan,
        normalize_pareto_objectives,
        compute_hv_normalized,
        compute_r2,
        compute_igd_plus,
        build_empirical_reference_front,
        compute_hypervolume,
        non_dominated_2d_fast,
    )


def _print_experiment_summary(name: str, metrics: Dict[str, Any], elapsed: Optional[float] = None):
    dur_str = f" | Duration: {format_elapsed(elapsed)}" if elapsed is not None else ""
    orig_ref = metrics.get("orig_reference_point") or {}
    test_ref = metrics.get("reference_point") or {}
    log_event("SUMMARY", f"{name}{dur_str}")
    log_event(
        "SUMMARY",
        f"Original | AR={_fmt(metrics.get('orig_ar'))} | "
        f"Cost={_fmt(metrics.get('orig_deploy_cost'), 2)} | "
        f"HV={_fmt(metrics.get('orig_hypervolume'))} | "
        f"HV_norm={_fmt(metrics.get('orig_hv_normalized'))} | "
        f"R2={_fmt(metrics.get('orig_r2'))} | "
        f"IGD+={_fmt(metrics.get('orig_igd_plus'))} | "
        f"ref={orig_ref.get('raw')}",
    )
    log_event(
        "SUMMARY",
        f"Test | AR={_fmt(metrics.get('mean_ar'))} | "
        f"Cost={_fmt(metrics.get('mean_deploy_cost'), 2)} | "
        f"HV={_fmt(metrics.get('hypervolume'))} | "
        f"HV_norm={_fmt(metrics.get('hv_normalized'))} | "
        f"R2={_fmt(metrics.get('r2'))} | "
        f"IGD+={_fmt(metrics.get('igd_plus'))} | "
        f"ref={test_ref.get('raw')}",
    )


def _compute_cross_mo_for_scans(
    scans: Dict[str, List[Dict[str, Any]]],
    n_weights: int = 101,
) -> Tuple[Dict[str, Dict[str, Any]], Optional[Dict[str, Any]]]:
    if not scans:
        return {}, None

    (
        build_pareto_set_from_scan,
        normalize_pareto_objectives,
        compute_hv_normalized,
        compute_r2,
        compute_igd_plus,
        build_empirical_reference_front,
        compute_hypervolume,
        non_dominated_2d_fast,
    ) = _load_pareto_indicators()

    all_rows = [r for rows in scans.values() for r in rows]
    if not all_rows:
        return {}, None
    reference_pairs = {
        (
            float(r["cost_reference_min"]),
            float(r["cost_reference_max"]),
        )
        for r in all_rows
        if r.get("cost_reference_min") is not None
        and r.get("cost_reference_max") is not None
    }
    if len(reference_pairs) != 1:
        raise ValueError(
            "Cross-method Pareto comparison requires one shared scenario cost reference."
        )
    shared_reference = next(iter(reference_pairs))
    if any(
        r.get("normalized_cost") is None
        or r.get("cost_reference_min") is None
        or r.get("cost_reference_max") is None
        or (
            abs(float(r["cost_reference_min"]) - shared_reference[0]) > 1e-12
            or abs(float(r["cost_reference_max"]) - shared_reference[1]) > 1e-12
        )
        for r in all_rows
    ):
        raise ValueError(
            "Cross-method Pareto comparison requires normalized_cost and the same "
            "scenario reference bounds for every point."
        )
    cost_min, cost_max = 0.0, 1.0

    hv_ref = np.array([1.1, 1.1])
    ideal = np.array([0.0, 0.0])

    all_sets: Dict[str, np.ndarray] = {}
    with ProgressMonitor(
        "PARETO",
        f"Extracting fronts for {len(scans)} experiment scans",
    ) as monitor:
        for index, (exp_id, scan) in enumerate(scans.items(), start=1):
            ps = build_pareto_set_from_scan(scan)
            if ps.shape[0] > 0:
                all_sets[exp_id] = ps
            monitor.report(
                f"Experiment: {exp_id}",
                current=index,
                total=len(scans),
                unit="scans",
            )
    if not all_sets:
        return {}, None

    all_ars = [float(r["acc_ratio"]) for rows in scans.values() for r in rows if "acc_ratio" in r]
    min_ar = min(all_ars) if all_ars else 0.0
    raw_ref = np.array([min_ar - 1e-2, -1.01], dtype=np.float64)

    ref_front_raw = build_empirical_reference_front(list(all_sets.values()))
    ref_front_norm = (
        normalize_pareto_objectives(ref_front_raw, cost_min, cost_max)
        if ref_front_raw.shape[0] > 0
        else np.empty((0, 2))
    )

    ref_point_info = {
        "raw": [round(float(raw_ref[0]), 6), round(float(-raw_ref[1]), 4)],
        "normalized": hv_ref.tolist(),
    }

    per_exp: Dict[str, Dict[str, Any]] = {}
    with ProgressMonitor(
        "PARETO",
        f"Computing cross-method metrics for {len(all_sets)} fronts",
    ) as monitor:
        for index, (exp_name, ps) in enumerate(all_sets.items(), start=1):
            pts_max = np.column_stack([ps[:, 0], -ps[:, 1]])
            hv_raw = float(compute_hypervolume(non_dominated_2d_fast(pts_max), raw_ref))
            ps_norm = normalize_pareto_objectives(ps, cost_min, cost_max)
            hv_norm = compute_hv_normalized(ps_norm, hv_ref)
            r2 = compute_r2(ps_norm, ideal, n_weights)
            igd = compute_igd_plus(ps_norm, ref_front_norm) if ref_front_norm.shape[0] > 0 else None

            per_exp[exp_name] = {
                "hypervolume": _safe_float(hv_raw),
                "hv_normalized": _safe_float(hv_norm),
                "r2": _safe_float(r2),
                "igd_plus": _safe_float(igd) if igd is not None else None,
                "reference_point": ref_point_info,
                "cost_reference_min": shared_reference[0],
                "cost_reference_max": shared_reference[1],
            }
            monitor.report(
                f"Experiment: {exp_name}",
                current=index,
                total=len(all_sets),
                unit="fronts",
            )

    return per_exp, ref_point_info


def compute_and_save_mo_indicators_for_experiment(
    experiment_name: str,
    results_root: Path,
    n_weights: int = 101,
):
    log_event("PARETO", f"START | Computing cross-ablation indicators for {experiment_name}")
    orig_scans: Dict[str, List[Dict[str, Any]]] = {}
    test_scans: Dict[str, List[Dict[str, Any]]] = {}
    exp_ids: List[str] = []

    for abl in ABLATIONS:
        exp_id = f"{experiment_name}{ablation_suffix(abl)}"
        sum_file = results_root / exp_id / "summary.json"
        if sum_file.is_file():
            with open(sum_file) as f:
                sdata = json.load(f)
            o_scan = sdata.get("orig_pareto_scan") or []
            t_scan = sdata.get("pareto_scan") or []
            if o_scan:
                orig_scans[exp_id] = o_scan
            if t_scan:
                test_scans[exp_id] = t_scan
            if o_scan or t_scan:
                exp_ids.append(exp_id)

    if not exp_ids:
        log_event("PARETO", f"No completed Pareto scans found for {experiment_name}")
        return

    orig_mo, orig_ref_info = _compute_cross_mo_for_scans(orig_scans, n_weights=n_weights)
    test_mo, test_ref_info = _compute_cross_mo_for_scans(test_scans, n_weights=n_weights)

    log_event(
        "PARETO",
        f"COMPLETE | Cross-ablation summary: {experiment_name} | "
        f"orig_ref={orig_ref_info['raw'] if orig_ref_info else 'N/A'} | "
        f"test_ref={test_ref_info['raw'] if test_ref_info else 'N/A'}",
    )

    updated_csv_rows = []
    for exp_name in exp_ids:
        summary_out = results_root / exp_name / "summary.json"
        if not summary_out.is_file():
            continue

        with open(summary_out) as f:
            sdata = json.load(f)
        abl = sdata.get("ablation", "")
        metrics = sdata.get("metrics") or {}

        if exp_name in orig_mo:
            om = orig_mo[exp_name]
            metrics.update({
                "orig_hypervolume": om["hypervolume"],
                "orig_hv_normalized": om["hv_normalized"],
                "orig_r2": om["r2"],
                "orig_igd_plus": om["igd_plus"],
                "orig_reference_point": om["reference_point"],
            })

        if exp_name in test_mo:
            tm = test_mo[exp_name]
            metrics.update({
                "hypervolume": tm["hypervolume"],
                "hv_normalized": tm["hv_normalized"],
                "r2": tm["r2"],
                "igd_plus": tm["igd_plus"],
                "reference_point": tm["reference_point"],
            })

        sdata["metrics"] = metrics
        _atomic_write_json(summary_out, sdata)
        _print_experiment_summary(exp_name, metrics)

        if metrics.get("orig_ar") is not None:
            o_ref = metrics.get("orig_reference_point") or {}
            updated_csv_rows.append({
                "experiment": exp_name,
                "ablation": abl,
                "test_type": "original_test",
                "acc_ratio": f"{metrics['orig_ar']:.4f}",
                "deploy_cost": f"{metrics['orig_deploy_cost']:.2f}" if metrics.get("orig_deploy_cost") is not None else "",
                "hypervolume": f"{metrics['orig_hypervolume']:.4f}" if metrics.get("orig_hypervolume") is not None else "",
                "hv_normalized": f"{metrics['orig_hv_normalized']:.4f}" if metrics.get("orig_hv_normalized") is not None else "",
                "r2": f"{metrics['orig_r2']:.4f}" if metrics.get("orig_r2") is not None else "",
                "igd_plus": f"{metrics['orig_igd_plus']:.4f}" if metrics.get("orig_igd_plus") is not None else "",
                "ref_point": f"raw={o_ref.get('raw')},norm={o_ref.get('normalized')}",
            })

        if metrics.get("mean_ar") is not None:
            t_ref = metrics.get("reference_point") or {}
            updated_csv_rows.append({
                "experiment": exp_name,
                "ablation": abl,
                "test_type": "episode_test_mean",
                "acc_ratio": f"{metrics['mean_ar']:.4f}",
                "deploy_cost": f"{metrics['mean_deploy_cost']:.2f}" if metrics.get("mean_deploy_cost") is not None else "",
                "hypervolume": f"{metrics['hypervolume']:.4f}" if metrics.get("hypervolume") is not None else "",
                "hv_normalized": f"{metrics['hv_normalized']:.4f}" if metrics.get("hv_normalized") is not None else "",
                "r2": f"{metrics['r2']:.4f}" if metrics.get("r2") is not None else "",
                "igd_plus": f"{metrics['igd_plus']:.4f}" if metrics.get("igd_plus") is not None else "",
                "ref_point": f"raw={t_ref.get('raw')},norm={t_ref.get('normalized')}",
            })

    if updated_csv_rows:
        update_ablation_summary_table(results_root / "ablation_summary.csv", updated_csv_rows)


def train_one(train_file: Path, checkpoint: Path, csv_path: Path, epochs: int, ablation: str, device: str) -> int:
    ensure_dir(checkpoint.parent)
    ensure_dir(csv_path.parent)
    cmd = [
        sys.executable, str(PROJECT_ROOT / "scripts" / "train.py"),
        "--train-file", str(train_file),
        "--checkpoint", str(checkpoint),
        "--csv", str(csv_path),
        "--epochs", str(epochs),
        "--passes-per-file", str(PASSES_PER_FILE),
        "--warmup-epochs", str(WARMUP_EPOCHS),
        "--ablation", ablation,
        "--seed", str(DEFAULT_SEED),
        "--device", device,
    ]
    return run_cmd(cmd)


def evaluate_screen_single(checkpoint: Path, episode_path: Path, screen_out: Path, ablation: str, device: str) -> int:
    ensure_dir(screen_out.parent)
    cmd = [
        sys.executable, str(PROJECT_ROOT / "scripts" / "evaluate.py"),
        "--ar-cost-only",
        "--checkpoint", str(checkpoint),
        "--single-episode", str(episode_path),
        "--ar-cost-out", str(screen_out),
        "--ablation", ablation,
        "--seed", str(DEFAULT_SEED),
        "--device", device,
    ]
    return run_cmd(cmd)


def evaluate_screen_filelist(checkpoint: Path, episode_files: List[Path], screen_out: Path, ablation: str, device: str) -> int:
    ensure_dir(screen_out.parent)
    cmd = [
        sys.executable, str(PROJECT_ROOT / "scripts" / "evaluate.py"),
        "--ar-cost-only",
        "--checkpoint", str(checkpoint),
        "--episodes", *[str(ep) for ep in episode_files],
        "--max-episodes", str(len(episode_files)),
        "--ar-cost-out", str(screen_out),
        "--ablation", ablation,
        "--seed", str(DEFAULT_SEED),
        "--device", device,
    ]
    return run_cmd(cmd)


def evaluate_pareto_single(checkpoint: Path, episode_path: Path, pareto_out: Path, hv_out: Path,
                           ablation: str, device: str) -> int:
    ensure_dir(pareto_out.parent)
    ensure_dir(hv_out.parent)
    cmd = [
        sys.executable, str(PROJECT_ROOT / "scripts" / "evaluate.py"),
        "--pareto-scan",
        "--checkpoint", str(checkpoint),
        "--single-episode", str(episode_path),
        "--pareto-points", str(PARETO_POINTS),
        "--pareto-out", str(pareto_out),
        "--compute-hv",
        "--hv-out", str(hv_out),
        "--ablation", ablation,
        "--seed", str(DEFAULT_SEED),
        "--device", device,
    ]
    return run_cmd(cmd)


def update_ablation_summary_table(csv_path: Path, rows: List[Dict[str, Any]]):
    ensure_dir(csv_path.parent)
    fieldnames = [
        "experiment", "ablation", "test_type",
        "acc_ratio", "deploy_cost",
        "hypervolume", "hv_normalized", "r2", "igd_plus", "ref_point",
    ]
    existing_rows = []
    if csv_path.is_file():
        with open(csv_path, newline="") as f:
            for r in csv.DictReader(f):
                existing_rows.append(r)

    def row_key(d):
        return (str(d.get("experiment", "")), str(d.get("ablation", "")), str(d.get("test_type", "")))

    updated_keys = {row_key(r) for r in rows}
    merged = [r for r in existing_rows if row_key(r) not in updated_keys]
    merged.extend(rows)

    tmp_csv = csv_path.with_name(f".{csv_path.name}.tmp.{os.getpid()}")
    with open(tmp_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in merged:
            writer.writerow({k: r.get(k, "") for k in fieldnames})
    os.replace(tmp_csv, csv_path)


def run_experiment(
    topology: str,
    allocation: str,
    difficulty: str,
    *,
    exp_idx: int,
    total_exps: int,
    testcase_dir: Path,
    test_root: Path,
    results_root: Path,
    ckpt_root: Path,
    log_root: Path,
    epochs: int,
    ablation: str,
    eval_only: bool,
    force_train: bool,
    print_summary: bool,
    device: str,
    shared_episode_files: List[Path],
) -> bool:
    name = experiment_id_for(topology, allocation, difficulty, ablation)
    tc = testcase_path(testcase_dir, topology, allocation, difficulty)
    if not tc.is_file():
        log_event("ERROR", f"Missing testcase: {tc}")
        return False

    ckpt = ckpt_root / f"{name}.pt"
    csv_path = log_root / f"{name}.csv"
    out_test = shared_test_dir(test_root, topology, allocation, difficulty)
    res_dir = results_root / name

    orig_screen_tmp = res_dir / ".tmp_orig_screen.json"
    orig_pareto_tmp = res_dir / ".tmp_orig_pareto.json"
    orig_hv_tmp = res_dir / ".tmp_orig_hv.json"
    screen_tmp = res_dir / ".tmp_screen.json"
    pareto_tmp = res_dir / ".tmp_pareto.json"
    hv_tmp = res_dir / ".tmp_hv.json"

    summary_out = res_dir / "summary.json"
    summary_table_csv = results_root / "ablation_summary.csv"

    for d in (ckpt_root, log_root, res_dir):
        ensure_dir(d)

    t0 = time.perf_counter()
    ok = True

    if eval_only:
        should_train = False
        mode_label = "eval-only"
    elif force_train:
        _remove_files(ckpt, csv_path)
        should_train = True
        mode_label = "force-train"
    else:
        should_train = not ckpt.is_file()
        mode_label = "train+eval" if should_train else "reuse-ckpt"

    log_event("EXPERIMENT", f"START | {exp_idx}/{total_exps} | {name} | Mode: {mode_label}")

    # Step 1: Training
    if should_train:
        log_event("TRAIN", f"START | {name} | Epochs: {epochs}")
        if train_one(tc, ckpt, csv_path, epochs, ablation, device) != 0:
            ok = False
        else:
            log_event("TRAIN", f"COMPLETE | {name} | Checkpoint: {ckpt} | Log: {csv_path}")
    else:
        log_event("TRAIN", f"Skipped | {name} | Mode: {mode_label}")

    episode_files = shared_episode_files or _list_episode_files(out_test)[:NUM_TEST_EPISODES]
    metrics: Dict[str, Any] = {}

    if ok:
        if not ckpt.is_file():
            log_event("ERROR", f"Checkpoint not found: {ckpt}")
            ok = False
        elif not episode_files:
            log_event("ERROR", f"No test episodes in: {out_test}")
            ok = False
        else:
            # Step 2: Evaluate original testcase
            log_event("EVAL", f"START | {name} | Original testcase")
            if evaluate_screen_single(ckpt, tc, orig_screen_tmp, ablation, device) != 0:
                ok = False
            if ok and evaluate_pareto_single(ckpt, tc, orig_pareto_tmp, orig_hv_tmp, ablation, device) != 0:
                ok = False

            # Step 3: Evaluate shared test episodes & Pareto front
            if ok:
                log_event(
                    "EVAL",
                    f"START | {name} | Test episodes: {len(episode_files)} | Pareto scan",
                )
                if evaluate_screen_filelist(ckpt, episode_files, screen_tmp, ablation, device) != 0:
                    ok = False
                if ok and evaluate_pareto_single(ckpt, episode_files[0], pareto_tmp, hv_tmp, ablation, device) != 0:
                    ok = False

            if ok:
                metrics, rows_to_record = _consolidate_and_cleanup(
                    name=name,
                    topology=topology,
                    allocation=allocation,
                    difficulty=difficulty,
                    ablation=ablation,
                    duration_sec=round(time.perf_counter() - t0, 2),
                    summary_out=summary_out,
                    orig_screen_tmp=orig_screen_tmp,
                    orig_pareto_tmp=orig_pareto_tmp,
                    orig_hv_tmp=orig_hv_tmp,
                    screen_tmp=screen_tmp,
                    pareto_tmp=pareto_tmp,
                    hv_tmp=hv_tmp,
                )
                update_ablation_summary_table(summary_table_csv, rows_to_record)

    elapsed = time.perf_counter() - t0
    if not ok:
        _remove_files(orig_screen_tmp, orig_pareto_tmp, orig_hv_tmp, screen_tmp, pareto_tmp, hv_tmp)
        _atomic_write_json(summary_out, {"experiment": name, "ablation": ablation, "status": "failed"})
        log_event("EXPERIMENT", f"FAILED | {name} | Duration: {format_elapsed(elapsed)}")
    elif print_summary:
        _print_experiment_summary(name, metrics, elapsed)
    else:
        log_event(
            "EXPERIMENT",
            f"COMPLETE | {name} | Duration: {format_elapsed(elapsed)} | Waiting for cross-MO summary",
        )
    return ok


def _consolidate_and_cleanup(
    *,
    name: str,
    topology: str,
    allocation: str,
    difficulty: str,
    ablation: str,
    duration_sec: float,
    summary_out: Path,
    orig_screen_tmp: Path,
    orig_pareto_tmp: Path,
    orig_hv_tmp: Path,
    screen_tmp: Path,
    pareto_tmp: Path,
    hv_tmp: Path,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    orig_row: Dict[str, Any] = {}
    if orig_screen_tmp.is_file():
        with open(orig_screen_tmp) as f:
            od = json.load(f)
        orig_row = od[0] if od else {}

    orig_pareto_scan: List[Dict[str, Any]] = []
    if orig_pareto_tmp.is_file():
        with open(orig_pareto_tmp) as f:
            orig_pareto_scan = [
                {
                    key: r[key]
                    for key in (
                        "acc_ratio",
                        "deploy_cost",
                        "cost_per_accepted",
                        "normalized_cost",
                        "cost_reference_min",
                        "cost_reference_max",
                    )
                    if key in r
                }
                for r in json.load(f)
                if "acc_ratio" in r and "deploy_cost" in r
            ]

    orig_hv_val = None
    orig_hv_ref_raw = None
    if orig_hv_tmp.is_file():
        with open(orig_hv_tmp) as f:
            ohd = json.load(f)
        orig_hv_val = _safe_float(ohd.get("hypervolume"))
        orig_hv_ref_raw = ohd.get("ref_point")

    ep_data: List[Dict[str, Any]] = []
    if screen_tmp.is_file():
        with open(screen_tmp) as f:
            ep_data = json.load(f)

    pareto_scan: List[Dict[str, Any]] = []
    if pareto_tmp.is_file():
        with open(pareto_tmp) as f:
            pareto_scan = [
                {
                    key: r[key]
                    for key in (
                        "acc_ratio",
                        "deploy_cost",
                        "cost_per_accepted",
                        "normalized_cost",
                        "cost_reference_min",
                        "cost_reference_max",
                    )
                    if key in r
                }
                for r in json.load(f)
                if "acc_ratio" in r and "deploy_cost" in r
            ]

    hv_raw_val = None
    hv_ref_raw = None
    if hv_tmp.is_file():
        with open(hv_tmp) as f:
            hd = json.load(f)
        hv_raw_val = _safe_float(hd.get("hypervolume"))
        hv_ref_raw = hd.get("ref_point")

    mean_ar = _safe_float(np.mean([float(r["acc_ratio"]) for r in ep_data])) if ep_data else None
    mean_cost = _safe_float(np.mean([float(r["deploy_cost"]) for r in ep_data])) if ep_data else None
    orig_ar = _safe_float(orig_row.get("acc_ratio"))
    orig_cost = _safe_float(orig_row.get("deploy_cost"))

    orig_ref_info = {"raw": orig_hv_ref_raw, "normalized": [1.1, 1.1]}
    test_ref_info = {"raw": hv_ref_raw, "normalized": [1.1, 1.1]}

    metrics = {
        "orig_ar": orig_ar,
        "orig_deploy_cost": orig_cost,
        "orig_hypervolume": orig_hv_val,
        "orig_hv_normalized": None,
        "orig_r2": None,
        "orig_igd_plus": None,
        "orig_reference_point": orig_ref_info,
        "mean_ar": mean_ar,
        "mean_deploy_cost": mean_cost,
        "hypervolume": hv_raw_val,
        "hv_normalized": None,
        "r2": None,
        "igd_plus": None,
        "reference_point": test_ref_info,
    }

    summary_payload = {
        "experiment": name,
        "ablation": ablation,
        "status": "completed",
        "effective_config": {
            "base_instance": f"{topology}_{allocation}_{difficulty}",
            "topology": topology,
            "allocation": allocation,
            "difficulty": difficulty,
            "ablation": ablation,
        },
        "duration_sec": duration_sec,
        "metrics": metrics,
        "orig_pareto_scan": orig_pareto_scan,
        "pareto_scan": pareto_scan,
    }
    _atomic_write_json(summary_out, summary_payload)
    _remove_files(orig_screen_tmp, orig_pareto_tmp, orig_hv_tmp, screen_tmp, pareto_tmp, hv_tmp)

    rows = []
    if orig_ar is not None:
        rows.append({
            "experiment": name, "ablation": ablation, "test_type": "original_test",
            "acc_ratio": f"{orig_ar:.4f}",
            "deploy_cost": f"{orig_cost:.2f}" if orig_cost is not None else "",
            "hypervolume": f"{orig_hv_val:.4f}" if orig_hv_val is not None else "",
            "hv_normalized": "", "r2": "", "igd_plus": "",
            "ref_point": f"raw={orig_ref_info['raw']},norm={orig_ref_info['normalized']}",
        })
    if mean_ar is not None:
        rows.append({
            "experiment": name, "ablation": ablation, "test_type": "episode_test_mean",
            "acc_ratio": f"{mean_ar:.4f}",
            "deploy_cost": f"{mean_cost:.2f}" if mean_cost is not None else "",
            "hypervolume": f"{hv_raw_val:.4f}" if hv_raw_val is not None else "",
            "hv_normalized": "", "r2": "", "igd_plus": "",
            "ref_point": f"raw={test_ref_info['raw']},norm={test_ref_info['normalized']}",
        })
    return metrics, rows


def main():
    parser = argparse.ArgumentParser()
    is_kaggle = Path("/kaggle/working").is_dir() and os.access("/kaggle/working", os.W_OK)
    default_root = Path("/kaggle/working") if is_kaggle else Path(".")
    default_test_root = default_root / "data" / "test" if is_kaggle else Path("data/test")

    parser.add_argument("--testcase-dir", type=str, default="run/testcase")
    parser.add_argument("--test-root", type=str, default=str(default_test_root))
    parser.add_argument("--results-root", type=str, default=str(default_root / "results"))
    parser.add_argument("--ckpt-root", type=str, default=str(default_root / "checkpoints"))
    parser.add_argument("--log-root", type=str, default=str(default_root / "logs"))

    parser.add_argument("--topology", type=str, nargs="*", default=None, choices=list(TOPOLOGIES))
    parser.add_argument("--distribution", type=str, nargs="*", default=None, choices=list(ALLOCATIONS))
    parser.add_argument("--difficulty", type=str, nargs="*", default=None, choices=list(DIFFICULTIES))
    parser.add_argument("--ablation", type=str, nargs="*", default=list(ABLATIONS), choices=list(ABLATIONS))

    parser.add_argument("--epochs", type=int, default=20)
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--force-train", action="store_true",
                            help="Force training from scratch even if a checkpoint already exists")
    mode_group.add_argument("--eval-only", action="store_true",
                            help="Skip training and only run evaluation using existing checkpoints")

    parser.add_argument("--compute-cross-mo", action="store_true")
    parser.add_argument("--run-effectiveness", action="store_true",
                        help="Also run training effectiveness experiments (EXP-1..EXP-6)")
    parser.add_argument("--effectiveness-exp", type=str, default="all",
                        choices=["exp1", "exp2", "exp3", "exp5", "exp6", "all"])
    parser.add_argument("--device", type=str, default="auto")

    args = parser.parse_args()

    experiment_started = time.perf_counter()
    log_event("EXPERIMENT", "START | Kaggle multi-scenario training/evaluation")
    topologies = tuple(args.topology) if args.topology else TOPOLOGIES
    allocations = tuple(args.distribution) if args.distribution else ALLOCATIONS
    difficulties = tuple(args.difficulty) if args.difficulty else DIFFICULTIES

    testcase_dir = resolve_testcase_dir(Path(args.testcase_dir))
    test_root = Path(args.test_root)
    results_root = Path(args.results_root)
    ckpt_root = Path(args.ckpt_root)
    log_root = Path(args.log_root)

    for d in (test_root, results_root, ckpt_root, log_root):
        ensure_dir(d)

    experiments = [(t, a, d) for t in topologies for a in allocations for d in difficulties]
    total_exps = len(experiments)

    log_event("SCENARIO_LOADING", f"START | Preparing test episodes for {total_exps} instances")
    shared_episodes: Dict[Tuple[str, str, str], List[Path]] = {}
    with ProgressMonitor(
        "SCENARIO_LOADING",
        f"Preparing shared test episodes for {total_exps} scenarios",
    ) as monitor:
        for scenario_index, (topology, allocation, difficulty) in enumerate(experiments, start=1):
            key = (topology, allocation, difficulty)
            shared_episodes[key] = ensure_shared_test_episodes(
                topology, allocation, difficulty, testcase_dir, test_root
            )
            monitor.report(
                f"Scenario: {topology}_{allocation}_{difficulty} | "
                f"Episodes: {len(shared_episodes[key])}",
                current=scenario_index,
                total=total_exps,
                unit="scenarios",
            )

    succeeded, failed = [], []
    completed_experiments = 0
    for idx, (topology, allocation, difficulty) in enumerate(experiments, start=1):
        for abl in args.ablation:
            exp_id = experiment_id_for(topology, allocation, difficulty, abl)
            ok = run_experiment(
                topology, allocation, difficulty,
                exp_idx=idx,
                total_exps=total_exps,
                testcase_dir=testcase_dir,
                test_root=test_root,
                results_root=results_root,
                ckpt_root=ckpt_root,
                log_root=log_root,
                epochs=args.epochs,
                ablation=abl,
                eval_only=args.eval_only,
                force_train=args.force_train,
                print_summary=not args.compute_cross_mo,
                device=args.device,
                shared_episode_files=shared_episodes.get((topology, allocation, difficulty), []),
            )
            (succeeded if ok else failed).append(exp_id)
            completed_experiments += 1
            log_event(
                "EXPERIMENT",
                f"Progress: {completed_experiments}/{total_exps * len(args.ablation)} | "
                f"Completed: {exp_id} | Status: {'success' if ok else 'failed'}",
            )

    if args.compute_cross_mo:
        for topology, allocation, difficulty in experiments:
            compute_and_save_mo_indicators_for_experiment(
                f"{topology}_{allocation}_{difficulty}", results_root
            )

    if args.run_effectiveness:
        eff_cmd = [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "run_training_effectiveness.py"),
            "--exp", args.effectiveness_exp,
            "--epochs", str(args.epochs),
            "--out-dir", str(results_root / "training_effectiveness"),
        ]
        log_event("EXPERIMENT", f"START | Training-effectiveness study: {args.effectiveness_exp}")
        run_cmd(eff_cmd)

    log_event(
        "EXPERIMENT",
        f"COMPLETE | OK={len(succeeded)} | FAIL={len(failed)} | "
        f"Duration: {format_elapsed(time.perf_counter() - experiment_started)}",
    )
    if failed:
        log_event("WARNING", f"Failed experiments: {', '.join(failed)}")


if __name__ == "__main__":
    main()