import bisect
import hashlib
import heapq
import math
import random
from typing import Any, Dict, List, Optional, Tuple
import networkx as nx
import numpy as np
import torch
from config import Config
from data import get_node_features_from_graph
from utils import (
    SFCRequest,
    build_substrate_network,
    compute_load_std,
    generate_sfc_requests,
)
from utils.graph_generator import get_node_features


class NFVEnvironment:
    def __init__(self, cfg: Config, seed: Optional[int] = None):
        self.cfg = cfg
        effective_seed = cfg.train.seed if seed is None else int(seed)
        self.rng = random.Random(effective_seed)
        np.random.seed(effective_seed)
        self.G: nx.Graph = None
        self._all_requests: List[SFCRequest] = []
        self.queue: List[SFCRequest] = []
        self.active_embeddings: List[Dict[str, Any]] = []
        self.t: float = 0.0
        self.next_sfc_id: int = 0
        self.accepted: int = 0
        self.rejected: int = 0
        self.expired: int = 0
        self.total_attempted: int = 0
        self._dataset_mode: bool = False
        self._req_cursor: int = 0
        self.topology_id: Optional[str] = None
        self.total_deploy_cost: float = 0.0
        self.total_node_placement_cost: float = 0.0
        self._load_std_cache: Optional[float] = None
        self._edge_index_cache: Optional[np.ndarray] = None
        self._edge_index_tensor_cache: Dict[str, torch.Tensor] = {}
        self._topo_stats_cache: Dict[str, Tuple[Dict[int, Dict[int, int]], float, float]] = {}
        self._server_nodes: List[int] = []
        self._edge_bw_timelines: List[Tuple[List[float], List[float], float]] = []
        self._res_version: int = 0
        self._obs_cache_key: Optional[Tuple[bool, int, float]] = None
        self._obs_cache: Optional[Dict[str, Any]] = None
        self._op_heap: list = []
        self._op_counter: int = 0
        self._hop_dists: Dict[int, Dict[int, int]] = {}
        self._max_hop_dist: float = 1.0
        self._mean_hop_dist: float = 1.0
        self._c_cpu_max: float = 1.0
        self._c_ram_max: float = 0.0
        self._c_stor_max: float = 0.0
        self._sfc_bw_scale: float = float(cfg.sfc.bw_req_max)
        self._sfc_fk_scale: float = float(cfg.sfc.vnf_len_max)
        self._sfc_dl_scale: float = float(cfg.sfc.deadline_max)
        self._sfc_cpu_scale: float = float(cfg.network.cpu_capacity_mips)
        self._vnf_cpu_scale: float = float(cfg.network.cpu_capacity_mips)
        self._max_norm_revenue: float = self._canonical_max_revenue(cfg)

    @staticmethod
    def _canonical_max_revenue(cfg: Config) -> float:
        sc, rc = cfg.sfc, cfg.reward
        if rc.mu_cpu < 0.0 or rc.mu_bw < 0.0:
            raise ValueError("Revenue coefficients must be non-negative.")
        if sc.cpu_req_max < 0.0 or sc.bw_req_max < 0.0:
            raise ValueError("Maximum request resource values must be non-negative.")
        max_chain_length = max(1, int(sc.vnf_len_max))
        return max(
            (
                rc.mu_cpu * chain_length * sc.cpu_req_max
                + rc.mu_bw * sc.bw_req_max * (chain_length + 1)
            )
            / chain_length
            for chain_length in range(1, max_chain_length + 1)
        ) or 1e-6

    @staticmethod
    def _res_query(times: List[float], values: List[float], t: float) -> float:
        if len(times) == 1 or t >= times[-1]:
            return float(values[-1])
        idx = bisect.bisect_right(times, float(t)) - 1
        if idx < 0:
            idx = 0
        return float(values[idx])

    @staticmethod
    def _res_interval_min(
        times: List[float],
        values: List[float],
        t_start: float,
        t_end: Optional[float] = None,
    ) -> float:
        ts = float(t_start)
        te = None if t_end is None else float(t_end)
        if te is not None and te <= ts:
            return float("inf")
        if len(times) == 1:
            return float(values[-1])
        if te is None:
            te = float(times[-1])

        start_idx, end_idx = NFVEnvironment._res_range(times, ts, te)
        minimum = values[start_idx]
        for idx in range(start_idx + 1, end_idx):
            minimum = min(minimum, values[idx])
        return float(minimum)

    @staticmethod
    def _res_set(
        times: List[float],
        values: List[float],
        t_start: float,
        t_end: float,
        val: float,
    ):
        t_s = float(t_start)
        t_e = float(t_end)
        if t_e <= t_s:
            return
        cur_s = NFVEnvironment._res_query(times, values, t_s)
        delta = float(val) - cur_s
        if abs(delta) < 1e-9:
            return
        if delta < 0.0:
            minimum = NFVEnvironment._res_interval_min(times, values, t_s, t_e)
            if minimum + delta < -1e-9:
                raise ValueError("Resource overcommit: insufficient capacity for reservation interval.")
        NFVEnvironment._res_apply_delta(times, values, t_s, t_e, delta)

    @staticmethod
    def _res_apply_delta(
        times: List[float],
        values: List[float],
        t_start: float,
        t_end: float,
        delta: float,
    ):
        t_s = float(t_start)
        t_e = float(t_end)
        if t_e <= t_s or abs(delta) < 1e-9:
            return
        cur_s = NFVEnvironment._res_query(times, values, t_s)
        cur_e = NFVEnvironment._res_query(times, values, t_e)
        idx_s = bisect.bisect_left(times, t_s)
        if idx_s == len(times) or times[idx_s] != t_s:
            times.insert(idx_s, t_s)
            values.insert(idx_s, cur_s)
        idx_e = bisect.bisect_left(times, t_e)
        if idx_e == len(times) or times[idx_e] != t_e:
            times.insert(idx_e, t_e)
            values.insert(idx_e, cur_e)
        start_idx = bisect.bisect_left(times, t_s)
        end_idx = bisect.bisect_left(times, t_e)
        for i in range(start_idx, end_idx):
            values[i] += delta
        for idx in sorted((end_idx, start_idx), reverse=True):
            if 0 < idx < len(times) and abs(values[idx] - values[idx - 1]) < 1e-9:
                times.pop(idx)
                values.pop(idx)

    @staticmethod
    def _res_range(times: List[float], t_start: float, t_end: float) -> Tuple[int, int]:
        start_idx = max(0, bisect.bisect_right(times, float(t_start)) - 1)
        end_idx = max(start_idx + 1, bisect.bisect_left(times, float(t_end)))
        return start_idx, end_idx

    @staticmethod
    def _release_resource_timeline(
        times: List[float],
        values: List[float],
        t_start: float,
        t_end: float,
        amount: float,
    ):
        ts = float(t_start)
        te = float(t_end)
        cur = NFVEnvironment._res_query(times, values, ts)
        NFVEnvironment._res_set(times, values, ts, te, cur + float(amount))

    @staticmethod
    def _release_bw_timeline(
        times: List[float],
        values: List[float],
        t_start: float,
        t_end: float,
        amount: float,
    ):
        NFVEnvironment._release_resource_timeline(times, values, t_start, t_end, amount)

    def _init_timelines(self):
        for _, nd in self.G.nodes(data=True):
            cpu = float(nd.get("cpu_total", 0.0))
            nd["_cpu_times"] = [0.0]
            nd["_cpu_values"] = [cpu]
            ram = float(nd.get("ram_total", 0.0))
            nd["_ram_times"] = [0.0]
            nd["_ram_values"] = [ram]
            hdd = float(nd.get("hdd_total", 0.0))
            nd["_hdd_times"] = [0.0]
            nd["_hdd_values"] = [hdd]
        for _, _, ed in self.G.edges(data=True):
            bw = float(ed.get("bw_total", 0.0))
            ed["_bw_times"] = [0.0]
            ed["_bw_values"] = [bw]
        self._res_version += 1
        self._obs_cache = None

    def reset(
        self,
        G: nx.Graph = None,
        requests: List[SFCRequest] = None,
        topology_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        self.accepted = 0
        self.rejected = 0
        self.expired = 0
        self.total_attempted = 0
        self.total_deploy_cost = 0.0
        self.total_node_placement_cost = 0.0
        self.t = 0.0
        self.queue = []
        self.active_embeddings = []
        self._load_std_cache = None
        self._edge_index_cache = None
        self._edge_index_tensor_cache.clear()
        self._obs_cache_key = None
        self._obs_cache = None
        self._op_heap = []
        self._op_counter = 0
        if G is not None and requests is not None:
            self._dataset_mode = True
            self.G = G.copy()
            self._init_timelines()
            self.topology_id = topology_id or self._topology_fingerprint(self.G)
            self._all_requests = sorted(requests, key=lambda r: r.arrival_time)
            for request in self._all_requests:
                if (
                    isinstance(request, SFCRequest)
                    and self.norm_revenue(request) > self._max_norm_revenue + 1e-6
                ):
                    raise ValueError(
                        "Dataset request revenue exceeds the configured canonical "
                        "normalization bound; update the SFC request limits."
                    )
            self._req_cursor = 0
            self._flush_arrivals_initial()
        else:
            self._dataset_mode = False
            self.G = build_substrate_network(self.cfg, self.rng)
            self._init_timelines()
            self.topology_id = self._topology_fingerprint(self.G)
            self._all_requests = []
            self.next_sfc_id = 0
            self._arrive_sfcs_random()
        self._init_scales_and_topology_stats()
        return self._get_obs()

    @staticmethod
    def _topology_fingerprint(G: nx.Graph) -> str:
        nodes = tuple(sorted(G.nodes()))
        edges = tuple(
            sorted((u, v) if u <= v else (v, u) for u, v in G.edges())
        )
        signature = repr((nodes, edges)).encode("utf-8")
        return "runtime-" + hashlib.sha256(signature).hexdigest()[:16]

    def _init_scales_and_topology_stats(self):
        if self.topology_id and self.topology_id in self._topo_stats_cache:
            self._hop_dists, self._max_hop_dist, self._mean_hop_dist = self._topo_stats_cache[self.topology_id]
        else:
            self._hop_dists = {u: d for u, d in nx.all_pairs_shortest_path_length(self.G)}
            all_hops = [
                dist
                for src_map in self._hop_dists.values()
                for dst, dist in src_map.items()
                if dist > 0
            ]
            self._max_hop_dist = float(max(all_hops)) if all_hops else 1.0
            self._mean_hop_dist = float(np.mean(all_hops)) if all_hops else 1.0
            if self.topology_id:
                self._topo_stats_cache[self.topology_id] = (self._hop_dists, self._max_hop_dist, self._mean_hop_dist)

        self._server_nodes = [u for u, nd in self.G.nodes(data=True) if nd.get("is_function_node", False)]
        self._edge_bw_timelines = [
            (d["_bw_times"], d["_bw_values"], float(d["bw_total"]))
            for _, _, d in self.G.edges(data=True)
        ]

        server_nodes = [nd for _, nd in self.G.nodes(data=True) if nd.get("is_function_node", False)]
        self._c_cpu_max = max((float(nd.get("cost_cpu", 0.0)) for nd in server_nodes), default=1.0)
        self._c_ram_max = max((float(nd.get("cost_ram", 0.0)) for nd in server_nodes), default=0.0)
        self._c_stor_max = max((float(nd.get("cost_stor", 0.0)) for nd in server_nodes), default=0.0)

        if self._dataset_mode:
            self._sfc_bw_scale = max(float(self.cfg.sfc.bw_req_max), 1.0)
            self._sfc_fk_scale = max(float(self.cfg.sfc.vnf_len_max), 1.0)
            self._sfc_dl_scale = max(float(self.cfg.sfc.deadline_max), 1.0)
            self._sfc_cpu_scale = max(float(self.cfg.network.cpu_capacity_mips), 1.0)
            self._vnf_cpu_scale = max(float(self.cfg.network.cpu_capacity_mips), 1.0)
        else:
            sc, nc = self.cfg.sfc, self.cfg.network
            self._sfc_bw_scale = max(float(sc.bw_req_max), 1.0)
            self._sfc_fk_scale = max(float(sc.vnf_len_max), 1.0)
            self._sfc_dl_scale = max(float(sc.deadline_max), 1.0)
            self._sfc_cpu_scale = max(float(sc.vnf_len_max * sc.cpu_req_max), float(nc.cpu_capacity_mips), 1.0)
            self._vnf_cpu_scale = max(float(sc.cpu_req_max), float(nc.cpu_capacity_mips), 1.0)

    def get_hop_distance_norm(self, src: int, dst: int) -> float:
        d = self._hop_dists.get(src, {}).get(dst, self.num_nodes - 1)
        return float(d) / max(1, self.num_nodes - 1)

    def get_sfc_scalar_features(self, sfc: SFCRequest, t: Optional[float] = None) -> np.ndarray:
        q_t = self.t if t is None else float(t)
        return sfc.to_feature_vector(
            q_t,
            bw_scale=self._sfc_bw_scale,
            fk_scale=self._sfc_fk_scale,
            dl_scale=self._sfc_dl_scale,
            cpu_scale=self._sfc_cpu_scale,
            hop_dist_norm=self.get_hop_distance_norm(sfc.source, sfc.dest),
        )

    def get_vnf_cpu_norm(self, vnf) -> float:
        return float(np.clip(vnf.cpu_req / max(1e-6, self._vnf_cpu_scale), 0.0, 1.0))

    def estimate_sfc_max_cost(self, sfc: SFCRequest) -> float:
        dc = self.cfg.deploy_cost
        node_max = sum(
            dc.w_cpu * self._c_cpu_max * v.cpu_req
            + dc.w_ram * self._c_ram_max * v.ram_req
            + dc.w_storage * self._c_stor_max * v.hdd_req
            for v in sfc.vnf_sequence
        )
        link_max = (sfc.F_k + 1) * max(1.0, self._max_hop_dist) * (
            dc.w_bw * sfc.bandwidth + dc.w_init * dc.init_cost_per_hop
        )
        return max(1e-6, float(node_max + link_max))

    def _flush_arrivals_initial(self):
        reqs = self._all_requests
        n_reqs = len(reqs)
        cur = self._req_cursor
        t = self.t
        while cur < n_reqs and reqs[cur].arrival_time <= t:
            r = reqs[cur]
            if r.deadline > t:
                self.queue.append(r)
            else:
                self.rejected += 1
                self.expired += 1
                self.total_attempted += 1
            cur += 1
        self._req_cursor = cur

    def _flush_arrivals(self):
        reqs = self._all_requests
        n_reqs = len(reqs)
        cur = self._req_cursor
        t = self.t
        while cur < n_reqs and reqs[cur].arrival_time <= t:
            r = reqs[cur]
            if r.deadline > t:
                self.queue.append(r)
            else:
                self.rejected += 1
                self.expired += 1
                self.total_attempted += 1
            cur += 1
        self._req_cursor = cur
        if self.queue:
            valid = []
            for q in self.queue:
                if q.deadline <= t:
                    self.rejected += 1
                    self.expired += 1
                    self.total_attempted += 1
                else:
                    valid.append(q)
            self.queue = valid

    def _arrive_sfcs_random(self):
        new_sfcs = generate_sfc_requests(self.cfg, int(self.t), self.next_sfc_id, self.G, self.rng)
        self.next_sfc_id += len(new_sfcs)
        self.queue.extend(new_sfcs)
        self._purge_expired_queue()

    def _purge_expired_queue(self):
        t = self.t
        valid = []
        for q in self.queue:
            if q.deadline <= t:
                self.rejected += 1
                self.expired += 1
                self.total_attempted += 1
            else:
                valid.append(q)
        self.queue = valid

    @staticmethod
    def _unpack_alloc(item: Tuple):
        node = item[0]
        path = item[1]
        cpu_req = item[2]
        bw = item[3]
        ram_req = item[4] if len(item) > 4 else 0.0
        hdd_req = item[5] if len(item) > 5 else 0.0
        t_start = item[6] if len(item) > 6 else None
        t_end = item[7] if len(item) > 7 else None
        return node, path, cpu_req, bw, ram_req, hdd_req, t_start, t_end

    def _route_timing(
        self, path: List[int], t_start: float
    ) -> Tuple[float, List[Tuple[int, int, float, float]]]:
        adj = self.G._adj
        route_end = float(t_start)
        link_intervals = []
        for i in range(len(path) - 1):
            edge = adj[path[i]][path[i + 1]]
            delay = float(edge.get("delay", 0.0))
            if delay < 0.0:
                raise ValueError("Link delay must be non-negative.")
            link_end = route_end + delay
            if link_end > route_end:
                link_intervals.append((path[i], path[i + 1], route_end, link_end))
            route_end = link_end
        return route_end, link_intervals

    def route_arrival_time(self, path: List[int], t_start: float) -> float:
        return self._route_timing(path, t_start)[0]

    def allocate(
        self,
        node: int,
        path: List[int],
        cpu_req: float,
        bw: float,
        ram_req: float = 0.0,
        hdd_req: float = 0.0,
        t_start: Optional[float] = None,
        t_end: Optional[float] = None,
    ):
        ts = float(self.t) if t_start is None else float(t_start)
        adj = self.G._adj
        route_end, link_intervals = self._route_timing(path, ts)
        if t_end is None:
            proc_d = self.G.nodes[node].get("proc_delay", 0.0) if cpu_req > 0.0 else 0.0
            te = ts + max(1.0, route_end - ts + proc_d)
        else:
            te = float(t_end)
        if te < ts:
            raise ValueError("Allocation end time must not precede start time.")
        if cpu_req < 0.0 or ram_req < 0.0 or hdd_req < 0.0 or bw < 0.0:
            raise ValueError("Resource requests must be non-negative.")
        nd = self.G.nodes[node]
        host_start = route_end
        host_interval = (host_start, te) if te > host_start else None
        if te < host_start:
            raise ValueError("Allocation end time precedes host arrival.")
        if host_interval and cpu_req > 0.0:
            if self._res_interval_min(nd["_cpu_times"], nd["_cpu_values"], *host_interval) + 1e-9 < cpu_req:
                raise ValueError("CPU overcommit: insufficient host capacity.")
        if host_interval and ram_req > 0.0:
            if "_ram_times" not in nd or self._res_interval_min(nd["_ram_times"], nd["_ram_values"], *host_interval) + 1e-9 < ram_req:
                raise ValueError("RAM overcommit: insufficient host capacity.")
        if host_interval and hdd_req > 0.0:
            if "_hdd_times" not in nd or self._res_interval_min(nd["_hdd_times"], nd["_hdd_values"], *host_interval) + 1e-9 < hdd_req:
                raise ValueError("HDD overcommit: insufficient host capacity.")
        for u, v, link_start, link_end in link_intervals:
            e = adj[u][v]
            if self._res_interval_min(e["_bw_times"], e["_bw_values"], link_start, link_end) + 1e-9 < bw:
                raise ValueError("Bandwidth overcommit: insufficient link capacity.")
        updates = []
        if host_interval:
            if cpu_req > 0.0:
                updates.append((nd["_cpu_times"], nd["_cpu_values"], *host_interval, cpu_req))
            if ram_req > 0.0:
                updates.append((nd["_ram_times"], nd["_ram_values"], *host_interval, ram_req))
            if hdd_req > 0.0:
                updates.append((nd["_hdd_times"], nd["_hdd_values"], *host_interval, hdd_req))
        for u, v, link_start, link_end in link_intervals:
            e = adj[u][v]
            if bw > 0.0:
                updates.append((e["_bw_times"], e["_bw_values"], link_start, link_end, bw))
        update_counts = {}
        for times, values, start, end, amount in updates:
            key = id(times)
            update_counts[key] = update_counts.get(key, 0) + 1

        staged = {}
        for times, values, start, end, amount in updates:
            key = id(times)
            if update_counts[key] == 1:
                continue
            if key not in staged:
                staged[key] = (times, values, times.copy(), values.copy())
            _, _, simulated_times, simulated_values = staged[key]
            current = self._res_query(simulated_times, simulated_values, start)
            self._res_set(simulated_times, simulated_values, start, end, current - amount)

        for times, values, start, end, amount in updates:
            if update_counts[id(times)] != 1:
                continue
            self._res_apply_delta(times, values, start, end, -amount)

        for times, values, simulated_times, simulated_values in staged.values():
            times[:] = simulated_times
            values[:] = simulated_values
        if len(path) > 1:
            self._load_std_cache = None
        self._res_version += 1
        self._obs_cache = None

    def _schedule_operation_releases(
        self, allocations: List[Tuple], t_start: float, sfc: Optional[SFCRequest] = None
    ) -> float:
        adj = self.G._adj
        t = float(t_start)
        latest_release = t
        for item in allocations:
            node, path, cpu_req, bw, ram_req, hdd_req, alloc_start, alloc_end = self._unpack_alloc(item)
            allocation_start = t if alloc_start is None else float(alloc_start)
            route_start = allocation_start
            route_end = route_start
            for i in range(len(path) - 1):
                u, v = path[i], path[i + 1]
                route_end += float(adj[u][v].get("delay", 0.0))
                if route_end > route_start:
                    ctr = self._op_counter
                    heapq.heappush(self._op_heap, (route_end, ctr, ("link", (u, v), bw)))
                    self._op_counter += 1
                    latest_release = max(latest_release, route_end)
                route_start = route_end
            host_resources = cpu_req > 0.0 or ram_req > 0.0 or hdd_req > 0.0
            finish_serve = route_end
            if host_resources:
                proc_delay = float(self.G.nodes[node].get("proc_delay", 0.0))
                finish_serve = (
                    allocation_start + max(1.0, route_end - allocation_start + proc_delay)
                    if alloc_end is None
                    else float(alloc_end)
                )
                ctr = self._op_counter
                heapq.heappush(
                    self._op_heap,
                    (finish_serve, ctr, ("host", node, cpu_req, ram_req, hdd_req)),
                )
                self._op_counter += 1
                latest_release = max(latest_release, finish_serve)
            t = max(t, finish_serve)
        return latest_release

    def compute_embedding_delay(
        self, allocations: List[Tuple], sfc: Optional[SFCRequest] = None
    ) -> float:
        total = 0.0
        adj = self.G._adj
        nodes_data = self.G.nodes
        vnf_iter = iter(sfc.vnf_sequence) if sfc is not None else iter(())
        for item in allocations:
            node, path, cpu_req, _, _, _, _, _ = self._unpack_alloc(item)
            for i in range(len(path) - 1):
                total += adj[path[i]][path[i + 1]].get("delay", 0.0)
            if cpu_req > 0.0:
                total += nodes_data[node].get("proc_delay", 0.0)
                try:
                    total += next(vnf_iter).delay_at(node)
                except StopIteration:
                    pass
        return total

    def _release_expired_active_sfcs(self):
        t_float = float(self.t)
        changed = False
        while self._op_heap and self._op_heap[0][0] <= t_float:
            heapq.heappop(self._op_heap)
            changed = True
        self.active_embeddings = [
            a for a in self.active_embeddings
            if a.get("release_time", a["deadline"]) > self.t
        ]
        if changed:
            self._load_std_cache = None

    def drain_pending_operations(self):
        release_times = [float(item[0]) for item in self._op_heap]
        release_times.extend(
            float(item.get("release_time", item["deadline"]))
            for item in self.active_embeddings
        )
        if release_times:
            self.t = max(float(self.t), max(release_times))
        self._release_expired_active_sfcs()

    def _get_obs(self, t: Optional[float] = None) -> Dict[str, Any]:
        q_t = self.t if t is None else float(t)
        key = (self._dataset_mode, self._res_version, q_t)
        if self._obs_cache is not None and self._obs_cache_key == key:
            return self._obs_cache
        obs = {
            "node_features": (
                get_node_features_from_graph(self.G, self.cfg.vgae.d_in, q_t)
                if self._dataset_mode
                else get_node_features(self.G, self.cfg, q_t)
            ),
            "edge_index": self._build_edge_index(),
            "queue": self.queue,
            "t": q_t,
        }
        self._obs_cache_key = key
        self._obs_cache = obs
        return obs

    def _build_edge_index(self) -> np.ndarray:
        if self._edge_index_cache is not None:
            return self._edge_index_cache
        edges = list(self.G.edges())
        if not edges:
            self._edge_index_cache = np.zeros((2, 0), dtype=np.int64)
        else:
            src = [u for u, v in edges] + [v for u, v in edges]
            dst = [v for u, v in edges] + [u for u, v in edges]
            self._edge_index_cache = np.array([src, dst], dtype=np.int64)
        return self._edge_index_cache

    def get_node_features_tensor(self, device: torch.device, t: Optional[float] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        obs = self._get_obs(t=t)
        dev_key = str(device)
        ei_t = self._edge_index_tensor_cache.get(dev_key)
        if ei_t is None:
            ei_t = torch.from_numpy(obs["edge_index"]).to(device)
            self._edge_index_tensor_cache[dev_key] = ei_t
        return torch.from_numpy(obs["node_features"]).to(device), ei_t

    def get_edge_bw_free(self, u: int, v: int, t: float) -> float:
        e = self.G._adj[u][v]
        return NFVEnvironment._res_query(
            e.get("_bw_times", [0.0]),
            e.get("_bw_values", [float(e.get("bw_total", 0.0))]),
            float(t),
        )

    def get_node_cpu_free(self, node: int, t: float) -> float:
        nd = self.G.nodes[node]
        return NFVEnvironment._res_query(
            nd.get("_cpu_times", [0.0]),
            nd.get("_cpu_values", [float(nd.get("cpu_total", 0.0))]),
            float(t),
        )

    def get_node_ram_free(self, node: int, t: float) -> float:
        nd = self.G.nodes[node]
        return NFVEnvironment._res_query(
            nd.get("_ram_times", [0.0]),
            nd.get("_ram_values", [float(nd.get("ram_total", 0.0))]),
            float(t),
        )

    def get_node_hdd_free(self, node: int, t: float) -> float:
        nd = self.G.nodes[node]
        return NFVEnvironment._res_query(
            nd.get("_hdd_times", [0.0]),
            nd.get("_hdd_values", [float(nd.get("hdd_total", 0.0))]),
            float(t),
        )

    def build_ll_mask(
        self,
        cpu_req: float,
        ram_req: float = 0.0,
        hdd_req: float = 0.0,
        t: float = None,
        t_end: Optional[float] = None,
    ) -> np.ndarray:
        mask = np.zeros(self.G.number_of_nodes(), dtype=bool)
        t = self.t if t is None else t
        nodes_iter = self._server_nodes if self._server_nodes else [
            u for u, nd in self.G.nodes(data=True) if nd.get("is_function_node", False)
        ]
        for u in nodes_iter:
            nd = self.G.nodes[u]
            cpu_free = (
                self._res_query(nd["_cpu_times"], nd["_cpu_values"], t)
                if t_end is None
                else self._res_interval_min(nd["_cpu_times"], nd["_cpu_values"], t, t_end)
            )
            if cpu_free + 1e-9 < cpu_req:
                continue
            if ram_req > 0.0 and (
                "_ram_times" not in nd
                or (
                    self._res_query(nd["_ram_times"], nd["_ram_values"], t)
                    if t_end is None
                    else self._res_interval_min(nd["_ram_times"], nd["_ram_values"], t, t_end)
                ) + 1e-9 < ram_req
            ):
                continue
            if hdd_req > 0.0 and (
                "_hdd_times" not in nd
                or (
                    self._res_query(nd["_hdd_times"], nd["_hdd_values"], t)
                    if t_end is None
                    else self._res_interval_min(nd["_hdd_times"], nd["_hdd_values"], t, t_end)
                ) + 1e-9 < hdd_req
            ):
                continue
            mask[u] = True
        return mask

    def _rollback_resources(self, allocations):
        if not allocations:
            return
        adj = self.G._adj
        nodes = self.G.nodes
        for item in allocations:
            node, path, cpu_req, bw, ram_req, hdd_req, t_start, t_end = self._unpack_alloc(item)
            ts = float(self.t) if t_start is None else float(t_start)
            route_end = ts
            for i in range(len(path) - 1):
                u, v = path[i], path[i + 1]
                e = adj[u][v]
                link_end = route_end + float(e.get("delay", 0.0))
                if link_end > route_end:
                    self._release_bw_timeline(e["_bw_times"], e["_bw_values"], route_end, link_end, bw)
                route_end = link_end
            if t_end is None:
                proc_d = nodes[node].get("proc_delay", 0.0) if cpu_req > 0.0 else 0.0
                te = ts + max(1.0, route_end - ts + proc_d)
            else:
                te = float(t_end)
            if te < route_end:
                raise ValueError("Allocation end time precedes host arrival during rollback.")
            host_start = route_end
            if te > host_start:
                nd = nodes[node]
                if cpu_req > 0.0:
                    self._release_resource_timeline(nd["_cpu_times"], nd["_cpu_values"], host_start, te, cpu_req)
                if ram_req > 0.0 and "_ram_times" in nd:
                    self._release_resource_timeline(nd["_ram_times"], nd["_ram_values"], host_start, te, ram_req)
                if hdd_req > 0.0 and "_hdd_times" in nd:
                    self._release_resource_timeline(nd["_hdd_times"], nd["_hdd_values"], host_start, te, hdd_req)
        self._load_std_cache = None
        self._res_version += 1
        self._obs_cache = None

    def get_load_std(self, t: Optional[float] = None) -> float:
        q_t = self.t if t is None else float(t)
        if q_t == self.t:
            if self._load_std_cache is None:
                self._load_std_cache = self._compute_load_std_fast(self.t)
            return self._load_std_cache
        return self._compute_load_std_fast(q_t)

    def _compute_load_std_fast(self, t: float) -> float:
        if len(self._edge_bw_timelines) < 2:
            return compute_load_std(self.G, t)
        res_query = self._res_query
        utils = [1.0 - res_query(bt, bv, t) / tot for bt, bv, tot in self._edge_bw_timelines]
        return float(np.std(utils, ddof=1))

    def _node_placement_cost(self, allocations: List[Tuple]) -> float:
        total = 0.0
        nodes_data = self.G.nodes
        for item in allocations:
            node, _, cpu_req, _, ram_req, hdd_req, _, _ = self._unpack_alloc(item)
            if cpu_req > 0.0:
                nd = nodes_data[node]
                total += (
                    nd.get("cost_cpu", 1.0) * cpu_req
                    + nd.get("cost_ram", 1.0) * ram_req
                    + nd.get("cost_stor", 1.0) * hdd_req
                )
        return total

    def commit_sfc(self, sfc: SFCRequest, allocations: List[Tuple], deploy_cost: float = 0.0):
        release_time = self._schedule_operation_releases(
            allocations, float(self.t), sfc=sfc
        )
        self.active_embeddings.append(
            {
                "sfc_id": sfc.sfc_id,
                "deadline": sfc.deadline,
                "release_time": release_time,
            }
        )
        self.accepted += 1
        self.total_attempted += 1
        self.total_deploy_cost += deploy_cost
        self.total_node_placement_cost += self._node_placement_cost(allocations)

    def reject_sfc(self, sfc: SFCRequest, allocations: List[Tuple]):
        self._rollback_resources(allocations)
        self.rejected += 1
        self.total_attempted += 1

    def norm_revenue(self, sfc: SFCRequest) -> float:
        rc = self.cfg.reward
        return (
            rc.mu_cpu * sfc.total_cpu_req() + rc.mu_bw * sfc.bandwidth * (sfc.F_k + 1)
        ) / max(1, sfc.F_k)

    def _next_event_time(self) -> Optional[float]:
        times = []
        if self._op_heap:
            times.append(self._op_heap[0][0])
        if self._dataset_mode and self._req_cursor < len(self._all_requests):
            times.append(float(self._all_requests[self._req_cursor].arrival_time))
        return min(times) if times else None

    def step_time(self) -> bool:
        if self._dataset_mode:
            next_int_t = float(math.floor(self.t) + 1)
            if self._op_heap and self._op_heap[0][0] < next_int_t:
                self.t = self._op_heap[0][0]
                self._release_expired_active_sfcs()
                return False
            self.t = next_int_t
            self._release_expired_active_sfcs()
            self._flush_arrivals()
            if self._req_cursor >= len(self._all_requests):
                unexpired = [q for q in self.queue if q.deadline > self.t]
                if unexpired:
                    candidates = []
                    if self._op_heap:
                        candidates.append(self._op_heap[0][0])
                    if self.active_embeddings:
                        candidates.append(
                            float(min(
                                e.get("release_time", e["deadline"])
                                for e in self.active_embeddings
                            ))
                        )
                    if candidates:
                        next_t = min(candidates)
                        if next_t > self.t:
                            self.t = next_t
                            self._release_expired_active_sfcs()
                            self._purge_expired_queue()
            return self._req_cursor >= len(self._all_requests) and not any(
                q.deadline > self.t for q in self.queue
            )
        else:
            self.t = float(math.floor(self.t) + 1)
            self._release_expired_active_sfcs()
            if (
                self.t < self.cfg.train.episode_horizon
                and int(self.t) % self.cfg.sfc.arrival_interval == 0
            ):
                self._arrive_sfcs_random()
            else:
                self._purge_expired_queue()
            return self.t >= self.cfg.train.episode_horizon

    def remove_sfc_from_queue(self, sfc: SFCRequest):
        self.queue = [q for q in self.queue if q.sfc_id != sfc.sfc_id]

    def acceptance_ratio(self) -> float:
        return (self.accepted / self.total_attempted) if self.total_attempted > 0 else 0.0

    @property
    def num_nodes(self) -> int:
        return self.G.number_of_nodes()