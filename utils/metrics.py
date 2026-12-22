from dataclasses import dataclass, field
from typing import List
import numpy as np


@dataclass
class EpisodeMetrics:
    episode: int = 0
    hl_reward: float = 0.0
    ll_reward: float = 0.0
    vgae_loss: float = 0.0
    hl_loss: float = 0.0
    ll_loss: float = 0.0
    accepted: int = 0
    rejected: int = 0
    expired: int = 0
    acceptance_ratio: float = 0.0
    avg_hops: float = 0.0
    avg_link_util: float = 0.0
    avg_cpu_util: float = 0.0
    total_revenue: float = 0.0
    total_deploy_cost: float = 0.0
    cost_per_accepted: float | None = None
    normalized_cost: float | None = None
    cost_reference_min: float = 0.0
    cost_reference_max: float = 0.0
    epsilon: float = 1.0
    w_accept: float = 0.5
    w_cost: float = 0.5


class MetricsTracker:
    def __init__(self):
        self.history: List[EpisodeMetrics] = []
        self._hop_buf: List[float] = []
        self._revenue_buf: List[float] = []

    def record_sfc_success(self, num_hops: int, revenue: float):
        self._hop_buf.append(float(num_hops))
        self._revenue_buf.append(revenue)

    def flush_episode(self, ep: int, env, stats: dict) -> EpisodeMetrics:
        link_utils = []
        for u, v, e in env.G.edges(data=True):
            bw_total = float(e.get("bw_total", 0.0))
            if hasattr(env, "get_edge_bw_free"):
                bw_free = float(env.get_edge_bw_free(u, v, env.t))
            else:
                bw_free = float(e.get("bw_free", bw_total))
            link_utils.append(1.0 - bw_free / bw_total if bw_total > 0 else 0.0)
        cpu_utils = []
        for u in env.G.nodes():
            nd = env.G.nodes[u]
            if nd.get("cpu_total", 0) > 0:
                if hasattr(env, "get_node_cpu_free"):
                    cpu_free = float(env.get_node_cpu_free(u, env.t))
                else:
                    cpu_free = float(nd.get("cpu_free", float(nd["cpu_total"])))
                cpu_utils.append(1.0 - cpu_free / float(nd["cpu_total"]))
        m = EpisodeMetrics(
            episode=ep,
            hl_reward=stats["hl_reward"],
            ll_reward=stats["ll_reward"],
            vgae_loss=stats["vgae_loss"],
            hl_loss=stats["hl_loss"],
            ll_loss=stats["ll_loss"],
            accepted=stats["accepted"],
            rejected=stats["rejected"],
            expired=stats.get("expired", 0),
            acceptance_ratio=stats["acceptance_ratio"],
            avg_hops=float(np.mean(self._hop_buf)) if self._hop_buf else 0.0,
            avg_link_util=float(np.mean(link_utils)) if link_utils else 0.0,
            avg_cpu_util=float(np.mean(cpu_utils)) if cpu_utils else 0.0,
            total_revenue=float(np.sum(self._revenue_buf)),
            total_deploy_cost=stats.get("total_deploy_cost", 0.0),
            cost_per_accepted=(
                float(stats["cost_per_accepted"])
                if stats.get("cost_per_accepted") is not None else None
            ),
            normalized_cost=(
                float(stats["normalized_cost"])
                if stats.get("normalized_cost") is not None else None
            ),
            cost_reference_min=float(stats.get("cost_reference_min", 0.0)),
            cost_reference_max=float(stats.get("cost_reference_max", 0.0)),
            epsilon=stats.get("epsilon_hl", 1.0),
            w_accept=stats.get("w_accept", 0.5),
            w_cost=stats.get("w_cost", 0.5),
        )
        self.history.append(m)
        self._hop_buf.clear()
        self._revenue_buf.clear()
        return m

    def last_n_mean(self, key: str, n: int = 50) -> float:
        if not self.history:
            return 0.0
        window = self.history[-n:]
        return float(np.mean([getattr(m, key) for m in window]))

    CSV_HEADER = (
        "episode,hl_reward,ll_reward,vgae_loss,hl_loss,ll_loss,accepted,rejected,expired,acceptance_ratio,"
        "avg_hops,avg_link_util,avg_cpu_util,total_revenue,total_deploy_cost,"
        "cost_per_accepted,normalized_cost,cost_reference_min,cost_reference_max,"
        "epsilon,w_accept,w_cost\n"
    )
