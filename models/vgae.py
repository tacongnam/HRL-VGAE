import warnings
from collections import OrderedDict
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    message=r".*torch\.jit\.script.*",
)

from torch_geometric.nn import GCNConv
from torch_geometric.nn.conv.gcn_conv import gcn_norm
from config import Config

class MNVGAE(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        d_in, d_h, d_z = cfg.vgae.d_in, cfg.vgae.d_hidden, cfg.vgae.d_latent
        self.encoder_type = getattr(cfg.vgae, "encoder_type", "vgae").lower()
        self._encoder_version = 0
        self._replay_embedding_cache = OrderedDict()
        self.gcn0 = GCNConv(d_in, d_h, normalize=False)
        self.skip = nn.Linear(d_in, d_h, bias=False)
        self.gcn_mu = GCNConv(d_h, d_z, normalize=False)
        self.gcn_logvar = GCNConv(d_h, d_z, normalize=False)
        if self.encoder_type == "mlp":
            self.mlp_hidden = nn.Linear(d_in, d_h)
            self.mlp_out = nn.Linear(d_h, d_z)
        self._norm_cache = {}
        self.temporal_enabled = cfg.vgae.temporal
        if self.temporal_enabled:
            self.temporal_cell = nn.GRUCell(2 * d_z, 2 * d_z)
            self._graph_states = {}
            self._graph_observation_keys = {}
            self._graph_previous_states = {}

    def _get_norm_edge_index(self, edge_index: torch.Tensor, num_nodes: int, graph_id=None):
        key = (graph_id, num_nodes, edge_index.size(1), edge_index.device)
        cached = self._norm_cache.get(key)
        if cached is not None:
            return cached
        with torch.inference_mode(False):
            with torch.no_grad():
                ei_clean = edge_index.detach().clone()
                norm_ei, norm_ew = gcn_norm(ei_clean, num_nodes=num_nodes, add_self_loops=True)
        self._norm_cache[key] = (norm_ei, norm_ew)
        return norm_ei, norm_ew

    def encode(
        self, x: torch.Tensor, edge_index: torch.Tensor, graph_id=None,
        norm_graph_id=None,
    ):
        if self.encoder_type == "mlp":
            h1 = F.relu(self.mlp_hidden(x)) + self.skip(x)
            mu = self.mlp_out(h1)
            return mu, torch.zeros_like(mu)
        norm_ei, norm_ew = self._get_norm_edge_index(
            edge_index,
            x.size(0),
            graph_id=graph_id if norm_graph_id is None else norm_graph_id,
        )
        h1 = F.relu(self.gcn0(x, norm_ei, norm_ew)) + self.skip(x)
        return self.gcn_mu(h1, norm_ei, norm_ew), self.gcn_logvar(h1, norm_ei, norm_ew)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if self.encoder_type == "vgae" and self.training:
            return mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
        return mu

    def reset_temporal_state(self, graph_id=None):
        if self.temporal_enabled:
            if graph_id is not None:
                self._graph_states.pop(graph_id, None)
                self._graph_observation_keys.pop(graph_id, None)
                self._graph_previous_states.pop(graph_id, None)
            else:
                self._graph_states.clear()
                self._graph_observation_keys.clear()
                self._graph_previous_states.clear()

    def mark_encoder_updated(self):
        self._encoder_version += 1
        self._replay_embedding_cache.clear()

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        graph_id=None,
        update_temporal: bool = True,
        observation_id=None,
        norm_graph_id=None,
    ):
        mu, logvar = self.encode(
            x, edge_index, graph_id=graph_id, norm_graph_id=norm_graph_id
        )
        z_nodes = self.reparameterize(mu, logvar)
        z_global = torch.cat([z_nodes.mean(dim=0), z_nodes.max(dim=0).values], dim=-1)

        if self.temporal_enabled and graph_id is not None:
            same_observation = (
                observation_id is not None
                and self._graph_observation_keys.get(graph_id) == observation_id
            )
            if same_observation:
                prev = self._graph_previous_states[graph_id]
            else:
                prev = self._graph_states.get(graph_id, z_global.detach())
            new_state = self.temporal_cell(
                z_global.unsqueeze(0), prev.clone().unsqueeze(0)
            ).squeeze(0)
            z_global = new_state
            if update_temporal:
                if not same_observation:
                    self._graph_previous_states[graph_id] = prev.detach()
                    if observation_id is not None:
                        self._graph_observation_keys[graph_id] = observation_id
                self._graph_states[graph_id] = new_state.detach()

        return z_nodes, z_global, mu, logvar

    def kl_loss(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if self.encoder_type != "vgae":
            return mu.new_zeros(())
        return -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
