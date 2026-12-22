import bisect
import heapq
import math

import networkx as nx
import numpy as np


def _query_sparse(times: list[float], values: list[float], t: float) -> float:
    if len(times) == 1 or t >= times[-1]:
        return values[-1]
    idx = bisect.bisect_right(times, t) - 1
    if idx < 0:
        idx = 0
    return values[idx]


def _query_interval_min(
    times: list[float], values: list[float], t_start: float, t_end: float
) -> float:
    minimum = _query_sparse(times, values, t_start)
    if t_end > t_start:
        start_idx = bisect.bisect_right(times, t_start)
        end_idx = bisect.bisect_left(times, t_end)
        for idx in range(start_idx, end_idx):
            minimum = min(minimum, values[idx])
    return minimum


def custom_dijkstra(
    G: nx.Graph,
    source: int,
    target: int,
    req_bw: float,
    omega_bw: float = 100.0,
    lambda_penalty: float = 1.0,
    t: float = 0.0,
    t_end: float | None = None,
) -> list[int] | None:
    if source == target:
        return [source]
    dist = {source: 0.0}
    arrival_times = {source: float(t)}
    prev = {source: None}
    heap = [(0.0, source)]
    visited = set()
    log_omega = math.log(omega_bw)
    adj = G._adj
    heappop = heapq.heappop
    heappush = heapq.heappush
    exp = math.exp
    inf = math.inf
    availability_cache = {}

    while heap:
        d, u = heappop(heap)
        if u in visited or d > dist.get(u, inf):
            continue
        visited.add(u)
        if u == target:
            break
        u_nbrs = adj[u]
        for v, e in u_nbrs.items():
            if v in visited:
                continue
            times = e["_bw_times"]
            vals = e["_bw_values"]
            edge_start = arrival_times[u]
            edge_end = edge_start + float(e["delay"])
            interval_start = edge_start if t_end is None else float(t)
            interval_end = edge_end if t_end is None else float(t_end)
            availability_key = (id(times), interval_start, interval_end)
            try:
                bw_free = availability_cache[availability_key]
            except KeyError:
                bw_free = _query_interval_min(
                    times, vals, interval_start, interval_end
                )
                availability_cache[availability_key] = bw_free
            if bw_free < req_bw:
                continue
            rho = 1.0 - bw_free / e["bw_total"]
            if rho < 0.0:
                rho = 0.0
            elif rho > 0.999999999:
                rho = 0.999999999
            w = e["delay"] + lambda_penalty * (exp(rho * log_omega) - 1.0)
            new_dist = d + w
            if new_dist < dist.get(v, inf):
                dist[v] = new_dist
                arrival_times[v] = edge_end
                prev[v] = u
                heappush(heap, (new_dist, v))

    if target not in dist:
        return None
    path, cur = [], target
    while cur is not None:
        path.append(cur)
        cur = prev[cur]
    path.reverse()
    return path


def compute_path_cost_delay(G: nx.Graph, path: list[int], t: float = 0.0) -> tuple[float, float]:
    p_len = len(path)
    if p_len < 2:
        return 0.0, 0.0
    cost, delay = 0.0, 0.0
    current_time = float(t)
    adj = G._adj
    for i in range(p_len - 1):
        e = adj[path[i]][path[i + 1]]
        edge_delay = float(e["delay"])
        bw_free = _query_interval_min(
            e["_bw_times"], e["_bw_values"], current_time, current_time + edge_delay
        )
        cost += 1.0 - bw_free / e["bw_total"]
        delay += edge_delay
        current_time += edge_delay
    return float(cost), float(delay)


def compute_load_std(G: nx.Graph, t: float = 0.0) -> float:
    edges = G.edges(data=True)
    if len(edges) < 2:
        return 0.0
    utils = [
        1.0 - _query_sparse(d["_bw_times"], d["_bw_values"], t) / d["bw_total"]
        for _, _, d in edges
    ]
    return float(np.std(utils, ddof=1))