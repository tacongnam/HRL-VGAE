"""
Generate N episode JSON files from a fixed topology JSON.

Each episode shares the same topology {V, E, F} but has a different
request workload {R}, making them suitable for fair multi-algorithm comparison.

The topology JSON is produced by generate_topology.py and has keys V, E, F
(and optionally an empty R).  This script fills in R and writes episode_NNNN.json.

Usage
-----
python data/generate_episodes.py \\
    --topology data/topologies/nsf_centers.json \\
    --num-episodes 50 \\
    --sim-duration 500 \\
    --seed 42 \\
    --out-dir data/episodes/nsf_centers/train

python data/generate_episodes.py --topology data/testcase/nsf_urban_hard.json --num-episodes 10 --sim-duration 50 --seed 42 --out-dir data/test/nsf/urban/hard

Determinism guarantee
---------------------
Given the same --topology + --seed + --num-episodes + --sim-duration, the
output is always identical.  Each episode gets its own child seed derived
from the master seed, so episodes are independent but reproducible.
"""

import argparse
import json
import math
import os
import re
import sys
from collections import defaultdict
from itertools import islice

import networkx as nx
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.logger import ProgressMonitor, log_event

_SCHEME_RANDOM_RATE = {"easy": 0.0, "normal": 0.5, "hard": 1.0}


def _node_id(name) -> int:
    if isinstance(name, int):
        return name
    match = re.search(r"\d+", str(name))
    if match:
        return int(match.group())
    return int(name)


def normalize_dataset_version(value) -> str:
    text = str(value).strip()
    if text.lower().startswith("v"):
        text = text[1:]
    if re.fullmatch(r"\d+", text):
        return str(int(text))
    return text


def _default_request_config(num_nodes: int, num_vnf_types: int):
    """Baseline generate_test() request params (scheme=easy, duration=50)."""
    return {
        "arrival_rate": 50.0,
        "bandwidth_r": (0.0, 10.0),
        "delay_ratio": (1.0, 1.2),
        "segments": min(8, max(1, num_vnf_types)),
        "scheme": "easy",
        "vnf_len_min": 1,
        "vnf_len_max": min(8, num_vnf_types),
        "bw_req_min": 0.0,
        "bw_req_max": 10.0,
        "chain_lengths": None,
        "bandwidth_values": None,
    }


def _infer_request_config(R_existing: list, num_nodes: int, num_vnf_types: int):
    """Infer request generation parameters from an existing R list."""
    cfg = _default_request_config(num_nodes, num_vnf_types)
    if not R_existing:
        return cfg
    times = sorted(r["T"] for r in R_existing)
    bws = [r["b_r"] for r in R_existing]
    lens = [len(r["F_r"]) for r in R_existing]
    if len(times) > 1:
        duration = max(1, int(math.ceil(max(times) - min(times))) + 1)
        cfg["arrival_rate"] = float(len(times) / duration)
    cfg["bw_req_min"] = float(min(bws))
    cfg["bw_req_max"] = float(max(bws))
    cfg["bandwidth_r"] = (cfg["bw_req_min"], cfg["bw_req_max"])
    mean_chain = sum(lens) / len(lens)
    cfg["vnf_len_min"] = int(min(lens))
    cfg["vnf_len_max"] = int(max(lens))
    cfg["segments"] = min(num_vnf_types, max(1, int(round(mean_chain))))
    cfg["chain_lengths"] = lens
    cfg["bandwidth_values"] = bws
    return cfg


def validate_generated_episode(data: dict, source_requests: list,
                               sim_duration: int) -> tuple[bool, str]:
    if not isinstance(data, dict) or not isinstance(data.get("R"), list):
        return False, "episode has no R list"
    requests = data["R"]
    if not requests:
        return False, "episode contains no requests"
    try:
        times = [float(r["T"]) for r in requests]
        source_times = [float(r["T"]) for r in source_requests]
        source_chains = [len(r["F_r"]) for r in source_requests]
        generated_chains = [len(r["F_r"]) for r in requests]
        source_mean_chain = sum(source_chains) / len(source_chains)
        generated_mean_chain = sum(generated_chains) / len(generated_chains)
    except (KeyError, TypeError, ZeroDivisionError) as exc:
        return False, f"invalid request record: {exc}"

    observed_span = max(times) - min(times)
    if observed_span > sim_duration + 1:
        return False, f"time span {observed_span:.1f} exceeds sim-duration {sim_duration}"
    if source_times:
        source_duration = max(1, int(math.ceil(max(source_times) - min(source_times))) + 1)
        expected_count = max(1, len(source_requests) * sim_duration / source_duration)
        if abs(len(requests) - expected_count) / expected_count > 0.35:
            return False, (
                f"request count {len(requests)} differs from source-scaled "
                f"expectation {expected_count:.0f}"
            )
    if abs(generated_mean_chain - source_mean_chain) > 1.25:
        return False, (
            f"mean SFC chain length differs: source={source_mean_chain:.2f}, "
            f"generated={generated_mean_chain:.2f}"
        )
    return True, "ok"


def _require_reusable_episode(path: str, source_requests: list, sim_duration: int) -> None:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if (
        not isinstance(data, dict)
        or "V" not in data
        or "E" not in data
        or "R" not in data
        or not isinstance(data["R"], list)
    ):
        raise ValueError(f"Existing output file has invalid episode structure: {path}")
    valid, reason = validate_generated_episode(data, source_requests, sim_duration)
    if not valid:
        raise ValueError(f"Existing output file is invalid ({reason}): {path}")


def _build_work_graph(V: dict, E: list) -> nx.Graph:
    G = nx.Graph()
    for name, nd in V.items():
        uid = _node_id(name)
        is_server = bool(nd.get("server", False))
        cpu = float(nd["c_v"]) if is_server else 0.0
        ram = float(nd.get("r_v", 0.0)) if is_server else 0.0
        hdd = float(nd.get("h_v", 0.0)) if is_server else 0.0
        G.add_node(
            uid,
            server=is_server,
            cpu_free=cpu,
            ram_free=ram,
            hdd_free=hdd,
            proc_delay=float(nd.get("d_v", 0.0)) if is_server else 0.0,
        )
    for e in E:
        u, v = _node_id(e["u"]), _node_id(e["v"])
        bw = float(e["b_l"])
        G.add_edge(u, v, bw_free=bw, delay=float(e["d_l"]))
    return G


def _vnf_delay_at(ftype: dict, node: int) -> float:
    raw = ftype.get("d_f") or {}
    if node in raw:
        return float(raw[node])
    if str(node) in raw:
        return float(raw[str(node)])
    key = f"v{node}"
    if key in raw:
        return float(raw[key])
    return 0.0


class _GenManager:
    """Track host and link reservations over their actual occupation intervals."""

    def __init__(self, G: nx.Graph):
        self.G = G
        self.t = 0
        self._host_reservations = defaultdict(list)
        self._bw_reservations = defaultdict(list)

    def copy_fresh(self) -> "_GenManager":
        return _GenManager(self.G.copy())

    def advance(self):
        self.t += 1

    @staticmethod
    def _minimum_free(capacity: float, reservations, start: float, end: float, tentative=()) -> float:
        start, end = float(start), float(end)
        points = {start}
        if end > start:
            points.update(
                boundary
                for ts, te, _ in reservations
                for boundary in (ts, te)
                if start < boundary < end
            )
            points.update(
                boundary
                for ts, te, _ in tentative
                for boundary in (ts, te)
                if start < boundary < end
            )
        return min(
            float(capacity)
            - sum(amount for ts, te, amount in reservations if ts <= point < te)
            - sum(amount for ts, te, amount in tentative if ts <= point < te)
            for point in points
        )

    def path_intervals(self, path, start: float):
        cursor = float(start)
        intervals = []
        for i in range(len(path) - 1):
            u, v = path[i], path[i + 1]
            delay = float(self.G[u][v].get("delay", 0.0))
            if delay < 0.0:
                raise ValueError("Link delay must be non-negative.")
            link_end = cursor + delay
            if link_end > cursor:
                intervals.append((u, v, cursor, link_end))
            cursor = link_end
        return intervals, cursor

    def check_deploy_vnf(self, node: int, ftype: dict, tentative, t_start: float, t_end: float) -> bool:
        nd = self.G.nodes[node]
        cpu = float(ftype["c_f"])
        ram = float(ftype.get("r_f", 0.0))
        hdd = float(ftype.get("h_f", 0.0))
        if self._minimum_free(
            float(nd.get("cpu_total", nd["cpu_free"])),
            self._host_reservations[(node, "cpu")],
            t_start,
            t_end,
            tentative[(node, "cpu")],
        ) + 1e-9 < cpu:
            return False
        if self._minimum_free(
            float(nd.get("ram_total", nd["ram_free"])),
            self._host_reservations[(node, "ram")],
            t_start,
            t_end,
            tentative[(node, "ram")],
        ) + 1e-9 < ram:
            return False
        hdd_cap = float(nd.get("hdd_total", nd["hdd_free"]))
        if hdd_cap > 0.0 and self._minimum_free(
            hdd_cap,
            self._host_reservations[(node, "hdd")],
            t_start,
            t_end,
            tentative[(node, "hdd")],
        ) + 1e-9 < hdd:
            return False
        return True

    def remaining_bw(self, u: int, v: int, start=None, end=None, tentative=()) -> float:
        start = float(self.t if start is None else start)
        end = start if end is None else float(end)
        edge_key = tuple(sorted((u, v)))
        reservations = self._bw_reservations[edge_key]
        points = {start}
        if end > start:
            points.update(
                boundary
                for ts, te, _ in reservations
                for boundary in (ts, te)
                if start < boundary < end
            )
            points.update(
                boundary
                for eu, ev, ts, te in tentative
                if tuple(sorted((eu, ev))) == edge_key
                for boundary in (ts, te)
                if start < boundary < end
            )
        capacity = float(self.G[u][v]["bw_total"])
        return min(
            (
                capacity
                - sum(amount for ts, te, amount in reservations if ts <= point < te)
            )
            / (
                1
                + sum(
                    1
                    for eu, ev, ts, te in tentative
                    if tuple(sorted((eu, ev))) == edge_key and ts <= point < te
                )
            )
            for point in points
        )

    def deploy(self, sfc: dict):
        t = float(sfc["start"])
        bw = sfc["br"]
        for node, path, ftype in sfc["placements"]:
            intervals, t = self.path_intervals(path, t)
            for u, v, link_start, link_end in intervals:
                self._bw_reservations[tuple(sorted((u, v)))].append((link_start, link_end, bw))
            if ftype is not None:
                cpu_req = float(ftype["c_f"])
                ram_req = float(ftype.get("r_f", 0.0))
                hdd_req = float(ftype.get("h_f", 0.0))
                nd = self.G.nodes[node]
                for kind, amount in (("cpu", cpu_req), ("ram", ram_req), ("hdd", hdd_req)):
                    if amount > 0.0:
                        self._host_reservations[(node, kind)].append((t, t + nd["proc_delay"] + _vnf_delay_at(ftype, node), amount))
                proc = nd["proc_delay"] + _vnf_delay_at(ftype, node)
                finish_serve = t + proc
                t = finish_serve
        dest_path = sfc["dest_path"]
        if dest_path is not None:
            intervals, _ = self.path_intervals(dest_path, t)
            for u, v, link_start, link_end in intervals:
                self._bw_reservations[tuple(sorted((u, v)))].append((link_start, link_end, bw))


def _choose_close_node(G: nx.Graph, current: int, candidates: list, rng: np.random.Generator):
    """Baseline ``choose_close_node``: linear distance weighting.

    The original generator weights a candidate at hop-distance ``d`` by
    ``max(d) - d + 1`` (a linear ramp favouring close nodes) instead of the old
    ``1/d`` inverse weighting.  ``1/d`` collapsed the distribution onto the single
    nearest node, packing VNF chains too tightly so they consumed almost no link
    bandwidth.  The linear ramp spreads chains further, matching baseline load.
    """
    if not candidates:
        return None
    dists = []
    for n in candidates:
        try:
            d = nx.shortest_path_length(G, current, n)
        except nx.NetworkXNoPath:
            d = 1e9
        dists.append(float(d))
    max_d = max(dists)
    weights = np.array([max_d - d + 1.0 for d in dists], dtype=np.float64)
    w = np.clip(weights, 1e-9, None)
    s = w.sum()
    if s <= 0 or not np.isfinite(s):
        return int(candidates[int(rng.integers(0, len(candidates)))])
    return int(candidates[int(rng.choice(len(candidates), p=w / s))])


def _create_path(G: nx.Graph, src: int, dst: int, rng: np.random.Generator, k: int = 5):
    if src == dst:
        return [src]
    try:
        paths = list(islice(nx.shortest_simple_paths(G, src, dst), k))
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return None
    if not paths:
        return None
    return list(paths[int(rng.integers(0, len(paths)))])


def _sfc_min_delay(G: nx.Graph, placements, dest_path) -> float:
    total = 0.0
    for node, path, ftype in placements:
        for i in range(len(path) - 1):
            total += G[path[i]][path[i + 1]]["delay"]
        if ftype is not None:
            total += G.nodes[node]["proc_delay"] + _vnf_delay_at(ftype, node)
    if dest_path is not None:
        for i in range(len(dest_path) - 1):
            total += G[dest_path[i]][dest_path[i + 1]]["delay"]
    return total


def create_feasible_sfc(
    manager: _GenManager,
    F: list,
    rng: np.random.Generator,
    arrival: float,
    start: int,
    segments: int,
    bandwidth: tuple,
    delay_ratio: tuple,
    chain_lengths: list | None = None,
    bandwidth_values: list | None = None,
):
    G = manager.G
    server_nodes = [u for u, nd in G.nodes(data=True) if nd["server"]]
    switch_nodes = [u for u, nd in G.nodes(data=True) if not nd["server"]]
    if not server_nodes or not switch_nodes or not F:
        return None
    if chain_lengths:
        n_vnf = int(chain_lengths[int(rng.integers(0, len(chain_lengths)))])
        n_vnf = max(1, min(n_vnf, len(F)))
    else:
        n_vnf = int(rng.integers(1, max(1, segments) + 1))
    st = int(switch_nodes[int(rng.integers(0, len(switch_nodes)))])
    current = st
    Fr = []
    placements = []
    tentative_hosts = defaultdict(lambda: defaultdict(list))
    tentative_edges = []
    planning_t = float(start)
    for _ in range(n_vnf):
        type_ids = [i for i in range(len(F)) if not Fr or i != Fr[-1]]
        if not type_ids:
            return None
        placed = False
        for _try in range(20):
            fi = int(type_ids[int(rng.integers(0, len(type_ids)))])
            ftype = F[fi]
            candidate_paths = {}
            for n in server_nodes:
                path = _create_path(G, current, n, rng)
                if path is None:
                    continue
                intervals, host_start = manager.path_intervals(path, planning_t)
                proc = G.nodes[n]["proc_delay"] + _vnf_delay_at(ftype, n)
                serve_end = host_start + proc
                if manager.check_deploy_vnf(
                    n, ftype, tentative_hosts, host_start, serve_end
                ):
                    candidate_paths[n] = (path, intervals, host_start, serve_end)
            candidates = list(candidate_paths)
            if not candidates:
                continue
            chosen = _choose_close_node(G, current, candidates, rng)
            path, intervals, host_start, serve_end = candidate_paths[chosen]
            Fr.append(fi)
            placements.append((chosen, path, ftype))
            for kind, amount in (
                ("cpu", float(ftype["c_f"])),
                ("ram", float(ftype.get("r_f", 0.0))),
                ("hdd", float(ftype.get("h_f", 0.0))),
            ):
                if amount > 0.0:
                    tentative_hosts[(chosen, kind)].append((host_start, serve_end, amount))
            tentative_edges.extend(intervals)
            planning_t = serve_end
            current = chosen
            placed = True
            break
        if not placed:
            return None
    dest = _choose_close_node(G, current, switch_nodes, rng)
    dest_path = _create_path(G, current, dest, rng)
    if dest_path is None:
        return None
    dest_intervals, _ = manager.path_intervals(dest_path, planning_t)
    all_link_intervals = [*tentative_edges, *dest_intervals]
    min_delay = _sfc_min_delay(G, placements, dest_path)
    bw_lo, bw_hi = bandwidth
    if all_link_intervals:
        max_bw = bw_hi
        planned_edges = []
        for u, v, link_start, link_end in all_link_intervals:
            max_bw = min(
                max_bw,
                manager.remaining_bw(
                    u,
                    v,
                    link_start,
                    link_end,
                    tentative=planned_edges,
                ),
            )
            planned_edges.append((u, v, link_start, link_end))
    else:
        max_bw = bw_hi
    if max_bw < bw_lo:
        return None
    ratio = float(rng.uniform(delay_ratio[0], delay_ratio[1]))
    dr = (start - arrival) + min_delay * ratio
    if bandwidth_values:
        sampled_bw = float(bandwidth_values[int(rng.integers(0, len(bandwidth_values)))])
        br = float(min(max_bw, max(bw_lo, sampled_bw)))
    else:
        br = float(rng.uniform(bw_lo, max_bw)) if max_bw > bw_lo else float(max_bw)
    return {
        "arrival": float(arrival),
        "start": int(start),
        "st": st,
        "dest": dest,
        "Fr": Fr,
        "br": br,
        "dr": dr,
        "placements": placements,
        "dest_path": dest_path,
    }


def _serialize_request(sfc: dict) -> dict:
    """Serialize d_max as a duration from arrival; planned start slack is included."""
    return {
        "T": round(float(sfc["arrival"]), 10),
        "st_r": f"v{sfc['st']}",
        "d_r": f"v{sfc['dest']}",
        "F_r": [int(x) for x in sfc["Fr"]],
        "b_r": round(float(sfc["br"]), 4),
        "d_max": round(float(sfc["dr"]), 10),
    }


def generate_requests(
    V: dict,
    E: list,
    F: list,
    sim_duration: int,
    rng: np.random.Generator,
    arrival_rate: float = 50.0,
    bandwidth: tuple = (0.0, 10.0),
    delay_ratio: tuple = (1.0, 1.2),
    segments: int = None,
    scheme: str = "easy",
    chain_lengths: list | None = None,
    bandwidth_values: list | None = None,
    **_ignored,
) -> list:
    """Baseline generate_requests: Poisson arrivals, Exponential start, feasible SFC."""
    if segments is None:
        segments = max(1, len(F))
    random_rate = _SCHEME_RANDOM_RATE.get(scheme, 0.0)
    G0 = _build_work_graph(V, E)
    manager = _GenManager(G0)
    base_manager = _GenManager(G0.copy())

    arrival_counts = rng.poisson(arrival_rate, size=max(1, int(sim_duration)))
    arrivals = [t for t in range(int(sim_duration)) for _ in range(int(arrival_counts[t]))]
    if not arrivals:
        return []
    offsets = rng.exponential(scale=1.0, size=len(arrivals)).astype(int)
    starts = [int(a + o) for a, o in zip(arrivals, offsets)]
    timeline = defaultdict(list)
    for arr, st in zip(arrivals, starts):
        timeline[st].append(arr)
    lifetime = max(starts)

    R = []
    for st in range(lifetime + 1):
        while manager.t < st:
            manager.advance()
            while base_manager.t < manager.t:
                base_manager.advance()
        for arr in timeline[st]:
            use_base = rng.random() < random_rate
            if use_base:
                # Hard-style: ignore already-used resources (may be infeasible).
                sfc = create_feasible_sfc(
                    base_manager, F, rng, arr, st, segments, bandwidth, delay_ratio,
                    chain_lengths=chain_lengths,
                    bandwidth_values=bandwidth_values,
                )
                deploy_on_manager = False
            else:
                sfc = create_feasible_sfc(
                    manager, F, rng, arr, st, segments, bandwidth, delay_ratio,
                    chain_lengths=chain_lengths,
                    bandwidth_values=bandwidth_values,
                )
                if sfc is None:
                    # Silent-drop fix: the current manager is saturated here. The
                    # original baseline forces the request to exist rather than
                    # dropping it, so retry on the pristine base_manager (which
                    # ignores current load).  The request is recorded but is NOT
                    # deployed on ``manager`` (it is infeasible there), so the
                    # manager's resource accounting stays uncorrupted.
                    sfc = create_feasible_sfc(
                        base_manager, F, rng, arr, st, segments, bandwidth, delay_ratio,
                        chain_lengths=chain_lengths,
                        bandwidth_values=bandwidth_values,
                    )
                    deploy_on_manager = False
                else:
                    deploy_on_manager = True
            if sfc is None:
                continue
            if deploy_on_manager:
                manager.deploy(sfc)
            R.append(_serialize_request(sfc))
    R.sort(key=lambda r: r["T"])
    return R


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Generate episode JSONs from a fixed topology"
    )
    parser.add_argument(
        "--topology",
        type=str,
        required=True,
        help="Path to topology JSON {V,E,F} (from generate_topology.py)",
    )
    parser.add_argument(
        "--num-episodes",
        type=int,
        default=50,
        help="Number of episode files to generate",
    )
    parser.add_argument(
        "--sim-duration", type=int, default=50, help="Simulation duration (time units)"
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Master seed — deterministic for same args"
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        required=True,
        help="Output directory for episode_NNNN.json files",
    )
    parser.add_argument(
        "--infer-cfg",
        action="store_true",
        help="Infer request cfg from existing R in topology file (if any)",
    )
    parser.add_argument(
        "--scheme",
        type=str,
        default="easy",
        choices=["easy", "normal", "hard"],
        help="Baseline random_rate: easy=0, normal=0.5, hard=1.0",
    )
    parser.add_argument("--arrival-rate", type=float, default=None)
    parser.add_argument("--segments", type=int, default=None)
    parser.add_argument("--bw-min", type=float, default=None)
    parser.add_argument("--bw-max", type=float, default=None)
    parser.add_argument("--delay-ratio-min", type=float, default=1.0)
    parser.add_argument("--delay-ratio-max", type=float, default=1.2)
    args = parser.parse_args()

    log_event(
        "DATA_GENERATION",
        f"START | Episodes: {args.num_episodes} | Duration: {args.sim_duration} | Seed: {args.seed}",
    )

    # Load topology
    with open(args.topology) as f:
        topo = json.load(f)
    V = topo["V"]
    E = topo["E"]
    F = topo.get("F", [])
    R_existing = topo.get("R", [])

    num_nodes = len(V)
    num_vnf_types = len(F)

    if args.infer_cfg and R_existing:
        req_cfg = _infer_request_config(R_existing, num_nodes, num_vnf_types)
        log_event("DATA_GENERATION", "Inferred request config from topology R list")
    else:
        req_cfg = _default_request_config(num_nodes, num_vnf_types)
        log_event("DATA_GENERATION", "Using baseline request config")

    req_cfg["scheme"] = args.scheme
    if args.arrival_rate is not None:
        req_cfg["arrival_rate"] = args.arrival_rate
    if args.segments is not None:
        req_cfg["segments"] = args.segments
    bw_lo = args.bw_min if args.bw_min is not None else req_cfg["bandwidth_r"][0]
    bw_hi = args.bw_max if args.bw_max is not None else req_cfg["bandwidth_r"][1]
    req_cfg["bandwidth_r"] = (bw_lo, bw_hi)
    req_cfg["delay_ratio"] = (args.delay_ratio_min, args.delay_ratio_max)

    log_event(
        "DATA_GENERATION",
        f"Topology: {args.topology} ({num_nodes} nodes, {len(E)} edges, {num_vnf_types} VNF types)",
    )
    log_event(
        "DATA_GENERATION",
        f"Config: arrival_rate={req_cfg['arrival_rate']:.3f} | scheme={req_cfg['scheme']} | "
        f"T={args.sim_duration} | episodes={args.num_episodes} | seed={args.seed}",
    )
    log_event("DATA_GENERATION", f"Output: {args.out_dir}")

    os.makedirs(args.out_dir, exist_ok=True)
    master_rng = np.random.default_rng(args.seed)

    with ProgressMonitor(
        "DATA_GENERATION",
        f"Generating {args.num_episodes} episodes into {args.out_dir}",
    ) as monitor:
        for ep in range(args.num_episodes):
            ep_seed = int(master_rng.integers(0, 2**31))
            out_path = os.path.join(args.out_dir, f"episode_{ep:04d}.json")
            if os.path.isfile(out_path):
                _require_reusable_episode(out_path, R_existing, args.sim_duration)
                log_event(
                    "DATA_GENERATION",
                    f"Episode {ep + 1}/{args.num_episodes} | Reusing {os.path.basename(out_path)}",
                )
                monitor.report(
                    "Reusing existing episode",
                    current=ep + 1,
                    total=args.num_episodes,
                    unit="episodes",
                )
                continue
            ep_rng = np.random.default_rng(ep_seed)
            R = generate_requests(
                V,
                E,
                F,
                args.sim_duration,
                ep_rng,
                arrival_rate=req_cfg["arrival_rate"],
                bandwidth=req_cfg["bandwidth_r"],
                delay_ratio=req_cfg["delay_ratio"],
                segments=req_cfg["segments"],
                scheme=req_cfg["scheme"],
                chain_lengths=req_cfg.get("chain_lengths"),
                bandwidth_values=req_cfg.get("bandwidth_values"),
            )
            episode = {"V": V, "E": E, "F": F, "R": R}
            if R_existing:
                valid, reason = validate_generated_episode(episode, R_existing, args.sim_duration)
                if not valid:
                    log_event("WARNING", f"Generated episode differs from source scenario: {reason}")
            with open(out_path, "x", encoding="utf-8") as f:
                json.dump(episode, f, indent=2)
            log_event(
                "DATA_GENERATION",
                f"Episode {ep + 1}/{args.num_episodes} | Requests: {len(R)} | "
                f"Seed: {ep_seed} | File: {os.path.basename(out_path)}",
            )
            monitor.report(
                f"Generated requests: {len(R)}",
                current=ep + 1,
                total=args.num_episodes,
                unit="episodes",
            )

    log_event(
        "DATA_GENERATION",
        f"COMPLETE | Episodes: {args.num_episodes} | Output: {os.path.abspath(args.out_dir)} | "
        "Reproducible with the same topology, seed, and episode count",
    )


if __name__ == "__main__":
    main()
