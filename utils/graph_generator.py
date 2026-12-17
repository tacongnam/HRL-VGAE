import random
import bisect
import numpy as np
import networkx as nx
from dataclasses import dataclass, field
from typing import List
from config import Config


def _query_sparse(times: list[float], values: list[float], t: float) -> float:
    if len(times) == 1 or t >= times[-1]:
        return values[-1]
    idx = bisect.bisect_right(times, t) - 1
    if idx < 0:
        idx = 0
    return values[idx]


@dataclass
class VNF:
    vnf_id: int
    cpu_req: float
    ram_req: float = 0.0
    hdd_req: float = 0.0
    delay_by_node: dict = field(default_factory=dict)

    def delay_at(self, node: int) -> float:
        dmap = self.delay_by_node
        if not dmap:
            return 0.0
        if node in dmap:
            return float(dmap[node])
        return float(dmap.get(str(node), 0.0))


@dataclass
class SFCRequest:
    sfc_id: int
    source: int
    dest: int
    bandwidth: float
    vnf_sequence: List[VNF]
    deadline: int
    arrival_time: int

    @property
    def F_k(self):
        return len(self.vnf_sequence)

    def urgency(self, t: int) -> float:
        return 1.0 / max(1, self.deadline - t)

    def total_cpu_req(self) -> float:
        return sum(v.cpu_req for v in self.vnf_sequence)

    def is_expired(self, t: int) -> bool:
        return self.deadline <= t

    def to_feature_vector(
        self,
        t: float,
        bw_scale: float = 100.0,
        fk_scale: float = 8.0,
        dl_scale: float = 100.0,
        cpu_scale: float = 4000.0,
        hop_dist_norm: float = 0.0,
    ) -> np.ndarray:
        return np.array(
            [
                float(np.clip(self.bandwidth / max(1e-6, bw_scale), 0.0, 1.0)),
                float(np.clip(self.F_k / max(1.0, fk_scale), 0.0, 1.0)),
                float(np.clip((self.deadline - t) / max(1.0, dl_scale), 0.0, 1.0)),
                float(self.urgency(t)),
                float(np.clip(self.total_cpu_req() / max(1e-6, cpu_scale), 0.0, 1.0)),
                float(np.clip(hop_dist_norm, 0.0, 1.0)),
            ],
            dtype=np.float32,
        )


def build_substrate_network(cfg: Config, rng: random.Random = None) -> nx.Graph:
    if rng is None:
        rng = random.Random()
    nc = cfg.network
    G = nx.barabasi_albert_graph(nc.num_nodes, 3, seed=rng.randint(0, 9999))
    G = nx.Graph(G)
    num_fn = int(nc.num_nodes * nc.function_node_ratio)
    fn_nodes = set(rng.sample(range(nc.num_nodes), num_fn))
    for u in G.nodes():
        G.nodes[u]["cpu_total"] = nc.cpu_capacity_mips
        G.nodes[u]["cpu_free"] = nc.cpu_capacity_mips
        G.nodes[u]["_cpu_times"] = [0.0]
        G.nodes[u]["_cpu_values"] = [nc.cpu_capacity_mips]
        G.nodes[u]["is_function_node"] = u in fn_nodes
        G.nodes[u]["cost_cpu"] = rng.uniform(100.0, 200.0)
        G.nodes[u]["cost_ram"] = rng.uniform(50.0, 100.0)
        G.nodes[u]["cost_stor"] = rng.uniform(10.0, 30.0)
        G.nodes[u]["proc_delay"] = rng.uniform(0.1, 0.5) if u in fn_nodes else 0.0
    for u, v in G.edges():
        bw = rng.uniform(nc.bw_min_mbps, nc.bw_max_mbps)
        delay = rng.uniform(nc.delay_min_ms, nc.delay_max_ms)
        G[u][v]["bw_total"] = bw
        G[u][v]["bw_free"] = bw
        G[u][v]["_bw_times"] = [0.0]
        G[u][v]["_bw_values"] = [bw]
        G[u][v]["delay"] = delay
    return G


def generate_sfc_requests(
    cfg: Config, current_t: int, next_id_start: int, G: nx.Graph, rng: random.Random = None
) -> List[SFCRequest]:
    if rng is None:
        rng = random.Random()
    sc = cfg.sfc
    nc = cfg.network

    switch_nodes = [u for u, d in G.nodes(data=True) if not d.get("is_function_node", False)]
    if len(switch_nodes) < 2:
        switch_nodes = list(G.nodes())

    num_arrivals = np.random.poisson(sc.arrival_rate / sc.arrival_interval)
    requests = []
    for i in range(num_arrivals):
        src, dst = rng.sample(switch_nodes, 2)
        F_k = rng.randint(sc.vnf_len_min, sc.vnf_len_max)
        vnfs = []
        cpu_mean = (sc.cpu_req_min + sc.cpu_req_max) / 2.0
        cpu_std = (sc.cpu_req_max - sc.cpu_req_min) / 2.0
        for j in range(F_k):
            vnf_id = rng.randint(0, 9)
            if vnfs and vnfs[-1].vnf_id == vnf_id:
                vnf_id = (vnf_id + 1) % 10
            vnfs.append(VNF(vnf_id, max(0.0, rng.gauss(cpu_mean, cpu_std)), max(0.0, rng.gauss(cpu_mean, cpu_std)), max(0.0, rng.gauss(cpu_mean, cpu_std))))
        deadline = current_t + rng.randint(sc.deadline_min, sc.deadline_max)
        bw = rng.uniform(sc.bw_req_min, sc.bw_req_max)
        requests.append(
            SFCRequest(
                sfc_id=next_id_start + i,
                source=src,
                dest=dst,
                bandwidth=bw,
                vnf_sequence=vnfs,
                deadline=deadline,
                arrival_time=current_t,
            )
        )
    return requests


def get_node_features(G: nx.Graph, cfg: Config, t: float = 0.0) -> np.ndarray:
    adj = G._adj
    d_in = cfg.vgae.d_in
    cache_key = (G.number_of_nodes(), G.number_of_edges(), d_in)
    cache = G.graph.get("_static_node_feat_cache")
    if cache is None or cache[0] != cache_key:
        nodes = sorted(G.nodes())
        n_count = len(nodes)
        n_nodes = max(1, n_count - 1)
        nodes_data = G.nodes
        server_nodes = [u for u in nodes if nodes_data[u].get("is_function_node", False)]
        cpu_totals = [float(nodes_data[u].get("cpu_total", 0.0)) for u in nodes]
        cpu_max = max(cpu_totals) if cpu_totals else 0.0
        proc_max = max((float(nodes_data[u].get("proc_delay", 0.0)) for u in server_nodes), default=0.0)
        cost_max = max((float(nodes_data[u].get("cost_cpu", 0.0)) for u in server_nodes), default=0.0)

        static_feats = np.zeros((n_count, d_in), dtype=np.float32)
        node_meta = []
        for idx, u in enumerate(nodes):
            nd = nodes_data[u]
            cpu_total = float(nd.get("cpu_total", 0.0))
            is_fn = float(nd.get("is_function_node", False))
            if d_in > 2:
                static_feats[idx, 2] = cpu_total / cpu_max if cpu_max > 1e-12 else 0.0
            if d_in > 3:
                static_feats[idx, 3] = is_fn
            if d_in > 5:
                static_feats[idx, 5] = G.degree(u) / n_nodes
            if d_in > 6:
                static_feats[idx, 6] = (float(nd.get("proc_delay", 0.0)) / proc_max) if (is_fn > 0.5 and proc_max > 1e-12) else 0.0
            if d_in > 7:
                static_feats[idx, 7] = (float(nd.get("cost_cpu", 0.0)) / cost_max) if (is_fn > 0.5 and cost_max > 1e-12) else 0.0
            nbr_edges = list(adj[u].values())
            node_meta.append((nd, cpu_total, nbr_edges))
        cache = (cache_key, static_feats, node_meta, cpu_max)
        G.graph["_static_node_feat_cache"] = cache

    _, static_feats, node_meta, cpu_max = cache
    out = static_feats.copy()
    tf = float(t)
    inv_cpu_max = (1.0 / cpu_max) if cpu_max > 1e-12 else 0.0
    for idx, (nd, cpu_total, nbr_edges) in enumerate(node_meta):
        cpu_free = _query_sparse(nd.get("_cpu_times", [0.0]), nd.get("_cpu_values", [cpu_total]), tf)
        out[idx, 0] = 1.0 - cpu_free / cpu_total if cpu_total > 0 else 0.0
        out[idx, 1] = cpu_free * inv_cpu_max
        if nbr_edges:
            util_sum = 0.0
            for e in nbr_edges:
                bw_total = float(e.get("bw_total", 0.0))
                if bw_total > 0:
                    bw_free = _query_sparse(e.get("_bw_times", [0.0]), e.get("_bw_values", [bw_total]), tf)
                    util_sum += 1.0 - bw_free / bw_total
            out[idx, 4] = util_sum / len(nbr_edges)
    return out