import numpy as np
import networkx as nx
from pathlib import Path
from typing import Dict, Iterable, List, Tuple
from config import Config
from utils.logger import ProgressMonitor


def node_deploy_cost(
    G: nx.Graph, node: int, cpu_req: float, ram_req: float, hdd_req: float, cfg: Config
) -> Tuple[float, float, float]:
    nd = G.nodes[node]
    cost_cpu = nd.get("cost_cpu", 1.0) * cpu_req
    cost_ram = nd.get("cost_ram", 1.0) * ram_req
    cost_storage = nd.get("cost_stor", 1.0) * hdd_req
    return cost_cpu, cost_ram, cost_storage


def link_deploy_cost(bw_req: float, path_len: int, cfg: Config) -> float:
    return bw_req * path_len


def init_cost(path_len: int, cfg: Config) -> float:
    return cfg.deploy_cost.init_cost_per_hop * path_len


def total_deploy_cost(G: nx.Graph, allocations: List[Tuple], cfg: Config) -> float:
    """Sum the modeled node, bandwidth, and initialization charges for allocations."""
    dc = cfg.deploy_cost
    total = 0.0
    for item in allocations:
        node = item[0]
        path = item[1]
        cpu_req = item[2]
        bw = item[3]
        ram_req = item[4] if len(item) > 4 else 0.0
        hdd_req = item[5] if len(item) > 5 else 0.0
        path_len = max(0, len(path) - 1)
        if cpu_req > 0.0:
            c_cpu, c_ram, c_stor = node_deploy_cost(G, node, cpu_req, ram_req, hdd_req, cfg)
            total += dc.w_cpu * c_cpu + dc.w_ram * c_ram + dc.w_storage * c_stor
        total += dc.w_bw * link_deploy_cost(bw, path_len, cfg)
        total += dc.w_init * init_cost(path_len, cfg)
    return total


def normalize_cost(cost: float, reference_min: float, reference_max: float) -> float:
    """Normalize average deployment cost per accepted SFC to a relative degradation.

    The metric is episode total deployment cost divided by accepted SFC count.
    Acceptance ratio remains accepted/offered in [0, 1]; higher is better for
    acceptance ratio, while lower normalized cost is better. A zero-width
    reference range maps to 0.0 because no relative degradation can be measured.
    """
    cost = float(cost)
    reference_min = float(reference_min)
    reference_max = float(reference_max)
    if not all(np.isfinite(value) for value in (cost, reference_min, reference_max)):
        raise ValueError("Cost and reference bounds must be finite.")
    if reference_max < reference_min:
        raise ValueError("cost_reference_max must be >= cost_reference_min.")
    span = reference_max - reference_min
    if span <= 1e-12:
        return 0.0
    return float(np.clip((cost - reference_min) / span, 0.0, 1.0))


def scenario_cost_reference_bounds(env, requests: Iterable) -> Tuple[float, float]:
    """Return fixed scenario bounds for cost per accepted SFC.

    The lower reference is the theoretical non-negative cost floor (0). The
    upper reference is the largest conservative per-request deployment-cost
    bound across the supplied scenario request population. It uses only request
    and topology data, never method outcomes; all methods and episodes in the
    same scenario therefore use the same fixed bounds.
    """
    upper = max(
        (float(env.estimate_sfc_max_cost(request)) for request in requests),
        default=0.0,
    )
    if not np.isfinite(upper) or upper < 0.0:
        raise ValueError(f"Invalid scenario cost reference maximum: {upper}")
    return 0.0, upper


def cost_reference_bounds_for_paths(paths: Iterable[str], cfg: Config) -> Dict[str, Tuple[float, float]]:
    """Build common cost bounds for each input folder/scenario.

    For evaluation files under data/test/<topology>/<distribution>/<difficulty>,
    all sibling episode files contribute to one scenario reference. For flat
    training episode files, the configured scenario and topology ID define the
    reference group.
    """
    from data import parse_episode
    from env import NFVEnvironment

    requested = [Path(path).resolve() for path in paths]
    candidates = set(requested)
    for path in requested:
        parts = {part.lower() for part in path.parts}
        if "test" in parts and path.name.startswith("episode_"):
            candidates.update(sibling.resolve() for sibling in path.parent.glob("episode_*.json"))

    group_max: Dict[tuple, float] = {}
    requested_group: Dict[str, tuple] = {}
    candidate_paths = sorted(candidates)
    with ProgressMonitor(
        "SCENARIO_LOADING",
        f"Computing cost reference bounds for {len(candidate_paths)} episode files",
    ) as monitor:
        for index, path in enumerate(candidate_paths, start=1):
            graph, requests, _, topology_id = parse_episode(str(path))
            env = NFVEnvironment(cfg)
            env.reset(graph, requests, topology_id=topology_id)
            _, reference_max = scenario_cost_reference_bounds(env, requests)

            parts = {part.lower() for part in path.parts}
            if "test" in parts:
                group = ("evaluation", str(path.parent))
            else:
                group = (
                    "training",
                    str(path.parent),
                    str(cfg.experiment_scenario.scenario_key),
                    str(topology_id),
                )
            group_max[group] = max(group_max.get(group, 0.0), reference_max)
            if path in requested:
                requested_group[str(path)] = group
            monitor.report(
                f"File: {path.name}",
                current=index,
                total=len(candidate_paths),
                unit="files",
            )

    return {
        path: (0.0, group_max[group])
        for path, group in requested_group.items()
    }


def deploy_cost_breakdown(G: nx.Graph, allocations: List[Tuple], cfg: Config) -> dict:
    dc = cfg.deploy_cost
    parts = {"cpu": 0.0, "ram": 0.0, "storage": 0.0, "bw": 0.0, "init": 0.0}
    for item in allocations:
        node = item[0]
        path = item[1]
        cpu_req = item[2]
        bw = item[3]
        ram_req = item[4] if len(item) > 4 else 0.0
        hdd_req = item[5] if len(item) > 5 else 0.0
        path_len = max(0, len(path) - 1)
        if cpu_req > 0.0:
            c_cpu, c_ram, c_stor = node_deploy_cost(G, node, cpu_req, ram_req, hdd_req, cfg)
            parts["cpu"] += dc.w_cpu * c_cpu
            parts["ram"] += dc.w_ram * c_ram
            parts["storage"] += dc.w_storage * c_stor
        parts["bw"] += dc.w_bw * link_deploy_cost(bw, path_len, cfg)
        parts["init"] += dc.w_init * init_cost(path_len, cfg)
    return parts
