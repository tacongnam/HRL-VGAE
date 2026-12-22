import argparse
import copy
import csv as _csv
import os
import random
import sys
import time
import uuid
import warnings
from pathlib import Path
from typing import Callable

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    message=r".*torch\.jit\.script.*",
)

import numpy as np
import torch
import torch.nn.functional as F
from torch import optim

from agents import HLAgent, LLAgent
from config import Config
from data import discover_episodes, parse_episode
from env import NFVEnvironment
from models import MNVGAE
from experiment_config import load_experiment_config, resolve_checkpoint_output, resolve_scenario
from utils import (
    AdaptivePreferenceController,
    MetricsTracker,
    ParetoArchive,
    ParetoScalarizer,
    TrainingLogger,
    compute_path_cost_delay,
    custom_dijkstra,
    total_deploy_cost,
    normalize_cost,
    scenario_cost_reference_bounds,
    cost_reference_bounds_for_paths,
    ProgressMonitor,
    log_event,
    format_elapsed,
)
from utils.experiment_metadata import (
    build_checkpoint_metadata,
    validate_disjoint_splits,
    validate_checkpoint_compatibility,
)

DEFAULT_SEED = 42
DEFAULT_ARCHIVE_SIZE = 200
DEFAULT_LOG_DIR = "runs"


def set_seeds(seed: int = DEFAULT_SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _auto_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _atomic_torch_save(payload: dict, path: str):
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = f"{path}.tmp.{os.getpid()}"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def _runtime_env_meta(device: torch.device, seed: int) -> dict:
    return {
        "seed": int(seed),
        "python_version": sys.version.split()[0],
        "torch_version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda) if torch.version.cuda is not None else None,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    }


def encode_graph(vgae, env, device, cfg=None, update_temporal=True, t=None):
    x, ei = env.get_node_features_tensor(device, t=t)
    if getattr(vgae, "_replay_history", None) is not None:
        observation_id = (
            int(getattr(env, "_res_version", 0)),
            float(env.t if t is None else t),
        )
        vgae._last_replay_context = (
            vgae._replay_history,
            vgae._replay_history.add(observation_id, x, ei),
        )
    if cfg is not None and cfg.train.ablation_mode == "HRL-noVGAE":
        n = env.G.number_of_nodes()
        d_z = cfg.vgae.d_latent
        z_nodes = x.detach()
        z_global = torch.cat([z_nodes.mean(dim=0), z_nodes.max(dim=0).values], dim=-1)
        mu = torch.zeros(n, d_z, device=device)
        logvar = torch.zeros(n, d_z, device=device)
        return z_nodes, z_global, x, ei, mu, logvar
    vgae.eval()
    with torch.no_grad():
        observation_id = (
            int(getattr(env, "_res_version", 0)),
            float(env.t if t is None else t),
        )
        z_nodes, z_global, mu, logvar = vgae(
            x,
            ei,
            graph_id=env.topology_id,
            update_temporal=update_temporal,
            observation_id=observation_id,
        )
    return z_nodes.detach(), z_global.detach(), x, ei, mu, logvar


class ReplayObservationHistory:
    def __init__(self, topology_id):
        self.topology_id = topology_id
        self.cache_id = uuid.uuid4().hex
        self.graph_id = ("replay", self.cache_id, topology_id)
        self.edge_index = None
        self.snapshots = []
        self.observation_ids = []
        self._indices = {}

    def add(self, observation_id, x, edge_index):
        index = self._indices.get(observation_id)
        if index is not None:
            return index
        if self.edge_index is None:
            self.edge_index = edge_index.detach().cpu().contiguous()
        index = len(self.snapshots)
        self._indices[observation_id] = index
        self.snapshots.append(x.detach().cpu().contiguous())
        self.observation_ids.append(observation_id)
        return index


def refresh_replay_embeddings(contexts, vgae, device, cfg):
    unique_contexts = {
        (history.cache_id, int(index)): (history, int(index))
        for history, index in contexts
        if history is not None and index is not None
    }
    if not unique_contexts or cfg.train.ablation_mode == "HRL-noVGAE":
        return {}

    cache = vgae._replay_embedding_cache
    version = vgae._encoder_version
    max_indices = {}
    histories = {}
    for history, index in unique_contexts.values():
        history_key = history.cache_id
        histories[history_key] = history
        max_indices[history_key] = max(max_indices.get(history_key, -1), index)

    refreshed = {}
    missing = []
    for history, index in unique_contexts.values():
        history_key = history.cache_id
        cache_key = (history_key, index, version)
        cached = cache.get(cache_key)
        if cached is None:
            missing.append((history_key, index))
        else:
            cache.move_to_end(cache_key)
            refreshed[(history_key, index)] = cached[:2]
    if not missing:
        return refreshed

    was_training = vgae.training
    saved_temporal = None
    if getattr(vgae, "temporal_enabled", False):
        saved_temporal = (
            vgae._graph_states.copy(),
            vgae._graph_observation_keys.copy(),
            vgae._graph_previous_states.copy(),
        )
        vgae._graph_states = {}
        vgae._graph_observation_keys = {}
        vgae._graph_previous_states = {}
    vgae.eval()
    try:
        with torch.no_grad():
            for history_key, history in histories.items():
                edge_index = history.edge_index.to(device)
                graph_id = history.graph_id
                temporal = getattr(vgae, "temporal_enabled", False)
                start_index = 0
                if temporal:
                    cached_prefixes = [
                        index for index in range(max_indices[history_key] + 1)
                        if (history_key, index, version) in cache
                    ]
                    if cached_prefixes:
                        start_index = max(cached_prefixes) + 1
                        prefix = max(cached_prefixes)
                        prefix_data = cache[(history_key, prefix, version)]
                        vgae._graph_states[graph_id] = prefix_data[2].to(device)
                        vgae._graph_observation_keys[graph_id] = prefix
                        if prefix_data[3] is not None:
                            vgae._graph_previous_states[graph_id] = prefix_data[3].to(device)
                for index in range(start_index, max_indices[history_key] + 1):
                    cache_key = (history_key, index, version)
                    cached = cache.get(cache_key)
                    if cached is not None:
                        z_nodes, z_global, temporal_state, previous_state = cached
                        if temporal:
                            vgae._graph_states[graph_id] = temporal_state.to(device)
                            vgae._graph_observation_keys[graph_id] = index
                            if previous_state is not None:
                                vgae._graph_previous_states[graph_id] = previous_state.to(device)
                    else:
                        z_nodes, z_global, _, _ = vgae(
                            history.snapshots[index].to(device),
                            edge_index,
                            graph_id=graph_id,
                            observation_id=index,
                            update_temporal=True,
                            norm_graph_id=history.topology_id,
                        )
                        temporal_state = (
                            vgae._graph_states[graph_id].detach().cpu()
                            if temporal else None
                        )
                        previous_state = (
                            vgae._graph_previous_states.get(graph_id)
                            if temporal else None
                        )
                        previous_state = (
                            previous_state.detach().cpu()
                            if previous_state is not None else None
                        )
                        cached = (
                            z_nodes.detach().cpu(),
                            z_global.detach().cpu(),
                            temporal_state,
                            previous_state,
                        )
                        cache[cache_key] = cached
                        cache.move_to_end(cache_key)
                    context_key = (history_key, index)
                    if context_key in unique_contexts:
                        refreshed[context_key] = cached[:2]
        while len(cache) > 4096:
            cache.popitem(last=False)
    finally:
        if saved_temporal is not None:
            (
                vgae._graph_states,
                vgae._graph_observation_keys,
                vgae._graph_previous_states,
            ) = saved_temporal
        vgae.train(was_training)
    return refreshed


def refresh_online_temporal_history(history, vgae, device):
    if history is None or not getattr(vgae, "temporal_enabled", False):
        return None
    was_training = vgae.training
    vgae.eval()
    vgae.reset_temporal_state(history.topology_id)
    edge_index = history.edge_index.to(device)
    output = None
    try:
        with torch.no_grad():
            for index, x_cpu in enumerate(history.snapshots):
                output = vgae(
                    x_cpu.to(device),
                    edge_index,
                    graph_id=history.topology_id,
                    observation_id=history.observation_ids[index],
                    update_temporal=True,
                )
    finally:
        vgae.train(was_training)
    return output


def build_vnf_feature(vnf, cfg, device, env=None):
    cpu_norm = env.get_vnf_cpu_norm(vnf) if env is not None else float(np.clip(vnf.cpu_req / max(1e-6, cfg.network.cpu_capacity_mips), 0.0, 1.0))
    return torch.tensor([cpu_norm], dtype=torch.float32, device=device)


def build_vnf_feature_cpu(vnf, cfg, env=None) -> torch.Tensor:
    cpu_norm = env.get_vnf_cpu_norm(vnf) if env is not None else float(np.clip(vnf.cpu_req / max(1e-6, cfg.network.cpu_capacity_mips), 0.0, 1.0))
    return torch.tensor([cpu_norm], dtype=torch.float32)


def build_sfc_feature(sfc, t: float, z_nodes: torch.Tensor, env: NFVEnvironment, device: torch.device) -> torch.Tensor:
    scalars = env.get_sfc_scalar_features(sfc, t)
    scalar_t = torch.from_numpy(scalars).to(z_nodes.device)
    return torch.cat([z_nodes[sfc.source], z_nodes[sfc.dest], scalar_t], dim=-1).to(device)


def build_sfc_feature_cpu(sfc, t: float, z_nodes_cpu: torch.Tensor, env: NFVEnvironment) -> torch.Tensor:
    scalars = env.get_sfc_scalar_features(sfc, t)
    return torch.cat([z_nodes_cpu[sfc.source], z_nodes_cpu[sfc.dest], torch.from_numpy(scalars)], dim=-1)


def _compute_recon_loss_sampled(z_nodes, edge_index, num_nodes, neg_ratio, device):
    num_pos = edge_index.shape[1]
    if num_pos == 0:
        return torch.tensor(0.0, device=device)
    pos_score = (z_nodes[edge_index[0]] * z_nodes[edge_index[1]]).sum(dim=-1)
    num_neg = max(1, int(num_pos * neg_ratio))
    positive_pairs = set(
        tuple(sorted((int(u), int(v))))
        for u, v in edge_index.detach().cpu().t().tolist()
    )
    negative_pairs = set()
    attempts = 0
    max_attempts = max(100, num_neg * 20)
    while len(negative_pairs) < num_neg and attempts < max_attempts:
        u = int(torch.randint(0, num_nodes, (1,), device=device).item())
        v = int(torch.randint(0, num_nodes, (1,), device=device).item())
        attempts += 1
        if u == v:
            continue
        pair = tuple(sorted((u, v)))
        if pair not in positive_pairs:
            negative_pairs.add(pair)
    if not negative_pairs:
        return F.binary_cross_entropy_with_logits(
            pos_score, torch.ones_like(pos_score), reduction="mean"
        )
    neg_pairs = torch.tensor(sorted(negative_pairs), dtype=torch.long, device=device).t()
    neg_src, neg_dst = neg_pairs[0], neg_pairs[1]
    neg_score = (z_nodes[neg_src] * z_nodes[neg_dst]).sum(dim=-1)
    pos_loss = F.binary_cross_entropy_with_logits(
        pos_score, torch.ones_like(pos_score), reduction="mean"
    )
    neg_loss = F.binary_cross_entropy_with_logits(
        neg_score, torch.zeros_like(neg_score), reduction="mean"
    )
    return pos_loss + neg_loss


def _build_reward_vec_2obj(r_perf: float, r_cost: float) -> np.ndarray:
    return np.array([r_perf, r_cost], dtype=np.float32)


def _validate_ckpt_arch(
    ckpt: dict,
    cfg: Config,
    *,
    check_rl: bool = True,
    require_ablation_match: bool = False,
):
    arch = ckpt.get("arch_cfg") or ckpt.get("pretrain_cfg")
    if arch:
        checks = [
            ("d_in", cfg.vgae.d_in),
            ("d_latent", cfg.vgae.d_latent),
            ("encoder_type", cfg.vgae.encoder_type),
            ("temporal", cfg.vgae.temporal),
        ]
        if check_rl:
            checks.extend([
                ("d_sfc", cfg.qnet.d_sfc),
                ("d_vnf", cfg.qnet.d_vnf),
                ("d_hl_input", cfg.d_hl_input),
                ("d_ll_input", cfg.d_ll_input),
            ])
        mismatches = [f"{k}: ckpt={arch[k]} != cfg={v}" for k, v in checks if k in arch and arch[k] != v]
        if mismatches:
            raise ValueError(f"Incompatible checkpoint architecture ({', '.join(mismatches)})")
    ckpt_abl = ckpt.get("ablation_mode")
    if check_rl and ckpt_abl and ckpt_abl != cfg.train.ablation_mode:
        if require_ablation_match:
            raise ValueError(
                f"Checkpoint ablation_mode={ckpt_abl} "
                f"does not match current={cfg.train.ablation_mode}"
            )
        log_event(
            "WARNING",
            f"Checkpoint ablation_mode={ckpt_abl} differs from current={cfg.train.ablation_mode}",
        )


def _validate_disjoint_episode_paths(
    train_paths: list[str],
    val_paths: list[str],
    test_paths: list[str] | None = None,
) -> dict:
    return validate_disjoint_splits(train_paths, val_paths, test_paths or [])


def _scenario_label(path: str) -> str:
    parts = Path(path).parts
    return "-".join(parts[-4:-1]) if len(parts) >= 4 else Path(path).stem


def load_pretrained_vgae(vgae: MNVGAE, checkpoint_path: str, device: torch.device, cfg: Config = None) -> optim.Optimizer | None:
    with ProgressMonitor("PRETRAIN", f"Loading pretrained VGAE: {checkpoint_path}"):
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if cfg is not None:
            _validate_ckpt_arch(ckpt, cfg, check_rl=False)
        state = ckpt.get("vgae", ckpt)
        if cfg is not None and not cfg.vgae.temporal:
            state = {k: v for k, v in state.items() if not k.startswith("temporal_cell.")}
        vgae.load_state_dict(state)
    _STATIC_PREFIXES = ("gcn0.", "skip.", "gcn_mu.", "gcn_logvar.")
    temporal_params = []
    for name, param in vgae.named_parameters():
        if any(name.startswith(p) for p in _STATIC_PREFIXES):
            param.requires_grad_(False)
        elif name.startswith("temporal_cell"):
            temporal_params.append(param)
    log_event(
        "PRETRAIN",
        f"Loaded VGAE from {checkpoint_path} | "
        f"Trainable temporal params: {len(temporal_params)}",
    )
    return optim.Adam(temporal_params, lr=1e-3) if temporal_params else None


def run_episode(
    env: NFVEnvironment,
    vgae: MNVGAE,
    hl_agent: HLAgent,
    ll_agent: LLAgent,
    vgae_optimizer: optim.Optimizer | None,
    scalarizer: ParetoScalarizer,
    cfg: Config,
    device: torch.device,
    pareto_archive: ParetoArchive | None = None,
    tracker: MetricsTracker | None = None,
    train: bool = True,
    verbose: bool = False,
    fixed_weight: tuple | None = None,
    ll_frozen: bool = False,
    online_adaptation: bool = False,
    adaptation_window_size: int = 50,
    preference_updates_enabled: bool = True,
    cost_reference_bounds: tuple[float, float] | None = None,
    progress_callback: Callable[[dict], None] | None = None,
) -> dict:
    ep_hl_r, ep_ll_r, ep_r_acc, ep_r_cost = 0.0, 0.0, 0.0, 0.0
    vgae_loss_acc, hl_loss_acc, ll_loss_acc = 0.0, 0.0, 0.0
    vgae_updates, hl_updates, ll_updates = 0, 0, 0
    sfc_vgae_count, sfc_total_count, sfc_step_count = 0, 0, 0
    done = False
    evaluation_scalarizer_state = (
        copy.deepcopy(scalarizer.state_dict()) if not train else None
    )
    failure_vec = cfg.pareto.failure_penalty_vector()
    if cost_reference_bounds is None:
        cost_reference_bounds = scenario_cost_reference_bounds(
            env,
            getattr(env, "_all_requests", []),
        )
    scalarizer.controller.set_cost_reference_bounds(*cost_reference_bounds)

    if vgae is not None:
        vgae.reset_temporal_state()
        vgae._replay_history = (
            ReplayObservationHistory(env.topology_id)
            if train and cfg.train.ablation_mode != "HRL-noVGAE"
            else None
        )
        vgae._last_replay_context = None

    w_accept, w_cost = (
        (float(fixed_weight[0]), float(fixed_weight[1]))
        if fixed_weight is not None
        else (float(scalarizer.w_accept), float(scalarizer.w_cost))
    )
    init_w_accept, init_w_cost = w_accept, w_cost
    init_theta = float(scalarizer.controller.theta)
    pareto_w = torch.tensor([w_accept, w_cost], dtype=torch.float32, device=device)

    win_accepted = 0
    win_attempted = 0
    win_cost = 0.0
    window_logs = []

    z_nodes, z_global, x, ei, mu, logvar = encode_graph(vgae, env, device, cfg)
    z_nodes_cpu = z_nodes.cpu() if train else None

    while not done:
        if not env.queue:
            done = env.step_time()
            if not done:
                z_nodes, z_global, x, ei, mu, logvar = encode_graph(vgae, env, device, cfg)
                z_nodes_cpu = z_nodes.cpu() if train else None
            continue

        if (
            train
            and vgae_optimizer is not None
            and sfc_vgae_count >= cfg.vgae.train_every_steps
            and cfg.train.ablation_mode != "HRL-noVGAE"
        ):
            vgae_optimizer.zero_grad(set_to_none=True)
            vgae.train()
            z_nodes_tr, z_global_tr, mu_tr, logvar_tr = vgae(
                x,
                ei,
                graph_id=env.topology_id,
                update_temporal=False,
                observation_id=(
                    int(getattr(env, "_res_version", 0)),
                    float(env.t),
                ),
            )
            v_loss = _compute_recon_loss_sampled(
                z_nodes_tr, ei, env.num_nodes, cfg.vgae.neg_sample_ratio, device
            ) + vgae.kl_loss(mu_tr, logvar_tr)
            v_loss.backward()
            vgae_optimizer.step()
            vgae.mark_encoder_updated()
            vgae_loss_acc += v_loss.item()
            vgae_updates += 1
            vgae.eval()
            temporal_output = refresh_online_temporal_history(
                getattr(vgae, "_replay_history", None), vgae, device
            )
            if temporal_output is not None:
                z_nodes, z_global, mu, logvar = temporal_output
            else:
                z_nodes, z_global, x, ei, mu, logvar = encode_graph(
                    vgae, env, device, cfg
                )
            z_nodes_cpu = z_nodes.cpu() if train else None
            sfc_vgae_count = 0

        hl_res = hl_agent.select_sfc(
            z_global, env.queue, env.t, pareto_w, z_nodes=z_nodes, env=env, scalarizer=scalarizer
        )
        if hl_res is None:
            done = env.step_time()
            if not done:
                z_nodes, z_global, x, ei, mu, logvar = encode_graph(vgae, env, device, cfg)
                z_nodes_cpu = z_nodes.cpu() if train else None
            continue

        pre_sfc_replay_ref = getattr(vgae, "_last_replay_context", None)
        prev_hl_z_global = z_global.detach().cpu() if train else None
        sfc_idx, selected_sfc = hl_res
        sfc_scalar_cpu = torch.from_numpy(
            env.get_sfc_scalar_features(selected_sfc, env.t)
        ).float()
        sfc_feat = build_sfc_feature(selected_sfc, env.t, z_nodes, env, device)
        sfc_feat_cpu = sfc_feat.cpu() if train else None
        pareto_w_cpu = pareto_w.cpu() if train else None
        ll_records, partial_allocations, embedding_failed = [], [], False
        curr_src = selected_sfc.source
        cur_t = float(env.t)

        for i in range(selected_sfc.F_k):
            vnf = selected_sfc.vnf_sequence[i]
            ll_mask_i = env.build_ll_mask(vnf.cpu_req, vnf.ram_req, vnf.hdd_req, t=cur_t)
            if train and i > 0:
                ll_records[-1]["next_mask"] = ll_mask_i
            z_prev = z_nodes[curr_src].detach()
            vnf_feat = build_vnf_feature(vnf, cfg, device, env=env)

            chosen_node = ll_agent.select_node(
                z_global, z_prev, z_nodes, vnf_feat, sfc_feat, ll_mask_i, pareto_w,
                current_source=curr_src, G=env.G, k_hop=cfg.train.k_hop_explore, t=cur_t,
                scalarizer=scalarizer,
            )
            if chosen_node is None:
                embedding_failed = True
                break

            state_record = (
                z_global.cpu(), z_prev.cpu(), z_nodes_cpu[chosen_node],
                vnf_feat.cpu(), sfc_feat_cpu, pareto_w_cpu,
            ) if train else None
            state_ref = (
                {
                    "graph": getattr(vgae, "_last_replay_context", None),
                    "source": int(curr_src),
                    "candidate": int(chosen_node),
                    "sfc_source": int(selected_sfc.source),
                    "sfc_dest": int(selected_sfc.dest),
                    "scalars": sfc_scalar_cpu,
                }
                if train else None
            )

            path = custom_dijkstra(
                env.G, curr_src, chosen_node, selected_sfc.bandwidth,
                cfg.reward.omega_bw,
                0.0 if cfg.train.ablation_mode == "DefaultBaseline" else cfg.reward.lambda_penalty,
                t=cur_t,
            )
            if path is None:
                embedding_failed = True
                ll_records.append({
                    "state": state_record, "path_cost": 0.0, "path_delay": 0.0,
                    "target_node": chosen_node, "serve_end": cur_t, "load_std": 0.0,
                    "state_ref": state_ref,
                })
                break

            serve_start = env.route_arrival_time(path, cur_t)
            proc_delay = env.G.nodes[chosen_node].get("proc_delay", 0.0) + vnf.delay_at(chosen_node)
            serve_end = serve_start + proc_delay
            host_mask = env.build_ll_mask(
                vnf.cpu_req, vnf.ram_req, vnf.hdd_req,
                t=serve_start, t_end=serve_end,
            )
            if not host_mask[chosen_node]:
                embedding_failed = True
                ll_records.append({
                    "state": state_record, "path_cost": 0.0, "path_delay": 0.0,
                    "target_node": chosen_node, "serve_end": serve_end, "load_std": 0.0,
                    "state_ref": state_ref,
                })
                break

            env.allocate(
                chosen_node, path, vnf.cpu_req, selected_sfc.bandwidth,
                ram_req=vnf.ram_req, hdd_req=vnf.hdd_req, t_start=cur_t, t_end=serve_end,
            )
            partial_allocations.append((
                chosen_node, path, vnf.cpu_req, selected_sfc.bandwidth,
                vnf.ram_req, vnf.hdd_req, cur_t, serve_end,
            ))
            p_cost, p_delay = compute_path_cost_delay(env.G, path, cur_t)
            load_std_step = env.get_load_std(t=cur_t)
            ll_records.append({
                "state": state_record, "path_cost": p_cost, "path_delay": p_delay,
                "target_node": chosen_node, "serve_end": serve_end, "load_std": load_std_step,
                "state_ref": state_ref,
            })
            curr_src = chosen_node
            cur_t = serve_end

            if i < selected_sfc.F_k - 1:
                z_nodes, z_global, x, ei, _, _ = encode_graph(
                    vgae, env, device, cfg, t=cur_t
                )
                if train:
                    z_nodes_cpu = z_nodes.cpu()
                    ll_records[-1]["next_z_global"] = z_global.cpu()
                    ll_records[-1]["next_z_nodes"] = z_nodes_cpu
                    ll_records[-1]["next_replay_ref"] = getattr(
                        vgae, "_last_replay_context", None
                    )

        dest_cost, dest_delay, load_std_dest = 0.0, 0.0, 0.0
        if not embedding_failed:
            dest_path = custom_dijkstra(
                env.G, curr_src, selected_sfc.dest, selected_sfc.bandwidth,
                cfg.reward.omega_bw,
                0.0 if cfg.train.ablation_mode == "DefaultBaseline" else cfg.reward.lambda_penalty,
                t=cur_t,
            )
            if dest_path is None:
                embedding_failed = True
            else:
                dest_end = env.route_arrival_time(dest_path, cur_t)
                env.allocate(selected_sfc.dest, dest_path, 0.0, selected_sfc.bandwidth, t_start=cur_t, t_end=dest_end)
                partial_allocations.append(
                    (selected_sfc.dest, dest_path, 0.0, selected_sfc.bandwidth, 0.0, 0.0, cur_t, dest_end)
                )
                dest_cost, dest_delay = compute_path_cost_delay(env.G, dest_path, cur_t)
                load_std_dest = env.get_load_std(t=cur_t)
            if not embedding_failed:
                total_delay = env.compute_embedding_delay(partial_allocations, selected_sfc)
                if float(env.t) + total_delay > selected_sfc.deadline:
                    embedding_failed = True

        sfc_total_count += 1

        if embedding_failed:
            env.remove_sfc_from_queue(selected_sfc)
            env.reject_sfc(selected_sfc, partial_allocations)
            if partial_allocations:
                z_nodes, z_global, x, ei, _, _ = encode_graph(
                    vgae, env, device, cfg
                )
                z_nodes_cpu = z_nodes.cpu() if train else None
            hl_reward_vec = failure_vec.copy()
            r_H = scalarizer.scalarize(float(failure_vec[0]), float(failure_vec[1]), w_accept, w_cost)
            if train and ll_records:
                ll_fail_vec = failure_vec / max(1, len(ll_records))
                for rec in ll_records:
                    ll_agent.store_transition(
                        rec["state"], None, ll_fail_vec, 1.0,
                        state_ref=rec["state_ref"],
                    )
        else:
            deploy_cost = total_deploy_cost(env.G, partial_allocations, cfg)
            env.commit_sfc(selected_sfc, partial_allocations, deploy_cost=deploy_cost)
            env.remove_sfc_from_queue(selected_sfc)
            sfc_vgae_count += 1

            z_nodes, z_global, x, ei, _, _ = encode_graph(
                vgae, env, device, cfg
            )
            z_nodes_cpu = z_nodes.cpu() if train else None

            n_steps = selected_sfc.F_k + 1
            dl_budget = max(1.0, float(selected_sfc.deadline - selected_sfc.arrival_time))
            hop_ref = max(1.0, env._mean_hop_dist)
            w_q_sum = max(1e-6, cfg.reward.alpha + cfg.reward.beta + cfg.reward.gamma_load)
            for rec in ll_records:
                q_pen = (
                    cfg.reward.alpha * min(1.0, rec["path_cost"] / hop_ref)
                    + cfg.reward.beta * min(1.0, rec["path_delay"] / dl_budget)
                    + cfg.reward.gamma_load * min(1.0, 2.0 * rec["load_std"])
                ) / w_q_sum
                rec["r_quality"] = float(np.clip(1.0 - q_pen, 0.0, 1.0))
            q_pen_dest = (
                cfg.reward.alpha * min(1.0, dest_cost / hop_ref)
                + cfg.reward.beta * min(1.0, dest_delay / dl_budget)
                + cfg.reward.gamma_load * min(1.0, 2.0 * load_std_dest)
            ) / w_q_sum
            r_dest = float(np.clip(1.0 - q_pen_dest, 0.0, 1.0))
            r_bar_quality = (sum(r["r_quality"] for r in ll_records) + r_dest) / n_steps

            revenue = env.norm_revenue(selected_sfc)
            norm_rev = float(np.clip(revenue / max(1e-6, env._max_norm_revenue), 0.0, 1.0))
            norm_urg = float(np.clip(selected_sfc.urgency(env.t), 0.0, 1.0))
            r_acc_c = float(
                np.clip(
                    (norm_rev + cfg.reward.theta * norm_urg + cfg.reward.lambda_L * r_bar_quality)
                    / max(1e-6, 1.0 + cfg.reward.theta + cfg.reward.lambda_L),
                    0.0,
                    1.0,
                )
            )
            max_sfc_cost = env.estimate_sfc_max_cost(selected_sfc)
            norm_cost = float(np.clip(deploy_cost / max_sfc_cost, 0.0, 1.0))
            r_cost_c = float(1.0 - norm_cost)
            hl_reward_vec = _build_reward_vec_2obj(r_acc_c, r_cost_c)
            r_H = scalarizer.scalarize(r_acc_c, r_cost_c, w_accept, w_cost)
            if train:
                scalarizer.update_utopia(r_acc_c, r_cost_c)
            ep_r_acc += r_acc_c
            ep_r_cost += r_cost_c
            ep_ll_r += r_bar_quality

            if tracker:
                tracker.record_sfc_success(selected_sfc.F_k + 1, revenue)

            if train:
                for k, cur_rec in enumerate(ll_records):
                    is_term = k == len(ll_records) - 1
                    r_vec = _build_reward_vec_2obj(cur_rec["r_quality"], r_cost_c)
                    next_s = (
                        None
                        if is_term
                        else (
                            cur_rec["next_z_global"],
                            cur_rec["next_z_nodes"][cur_rec["target_node"]],
                            cur_rec["next_z_nodes"],
                            build_vnf_feature_cpu(selected_sfc.vnf_sequence[k + 1], cfg, env=env),
                            sfc_feat_cpu,
                            cur_rec["next_mask"],
                            pareto_w_cpu,
                        )
                    )
                    next_state_ref = (
                        None
                        if is_term
                        else {
                            "graph": cur_rec["next_replay_ref"],
                            "source": int(cur_rec["target_node"]),
                            "sfc_source": int(selected_sfc.source),
                            "sfc_dest": int(selected_sfc.dest),
                            "scalars": sfc_scalar_cpu,
                        }
                    )
                    ll_agent.store_transition(
                        cur_rec["state"], next_s, r_vec, float(is_term),
                        state_ref=cur_rec["state_ref"],
                        next_state_ref=next_state_ref,
                    )

        ep_hl_r += r_H
        if env._dataset_mode:
            env._flush_arrivals()

        if train:
            while not env.queue and not done:
                done = env.step_time()
                if done:
                    break
                z_nodes, z_global, x, ei, mu, logvar = encode_graph(vgae, env, device, cfg)
                z_nodes_cpu = z_nodes.cpu()
            next_sfcs = [q for q in env.queue if not q.is_expired(env.t)]
            next_feats = [
                build_sfc_feature_cpu(q, env.t, z_nodes_cpu, env)
                for q in next_sfcs
            ]
            hl_done = not env.queue and (
                not hasattr(env, "_req_cursor") or env._req_cursor >= len(env._all_requests)
            )
            next_replay_ref = getattr(vgae, "_last_replay_context", None)
            next_candidate_refs = [
                {
                    "source": int(q.source),
                    "dest": int(q.dest),
                    "scalars": torch.from_numpy(
                        env.get_sfc_scalar_features(q, env.t)
                    ).float(),
                }
                for q in next_sfcs
            ]
            hl_agent.store_transition(
                prev_hl_z_global, sfc_feat_cpu, pareto_w_cpu, sfc_idx, hl_reward_vec,
                z_global.cpu(), next_feats, pareto_w_cpu,
                float(hl_done), valid_action_mask=np.ones(len(next_feats), dtype=bool),
                state_ref={
                    "graph": pre_sfc_replay_ref,
                    "source": int(selected_sfc.source),
                    "dest": int(selected_sfc.dest),
                    "scalars": sfc_scalar_cpu,
                },
                next_state_ref={
                    "graph": next_replay_ref,
                    "candidates": next_candidate_refs,
                },
            )

        if train and (sfc_total_count % cfg.train.train_interval_sfc == 0):
            replay_refresh = (
                None
                if cfg.train.ablation_mode == "HRL-noVGAE"
                else lambda contexts: refresh_replay_embeddings(
                    contexts, vgae, device, cfg
                )
            )
            if cfg.train.ablation_mode in [
                "HRL-VGAE", "HRL-noVGAE", "HRL-MLP", "HRL-noGRU", "HRL-noPref",
                "Random-Fit", "Random-HL", "GreedyFIFO", "FIFO-HL",
            ] and not ll_frozen:
                loss_ll = ll_agent.train_step(refresh_fn=replay_refresh)
                if loss_ll is not None:
                    ll_loss_acc += loss_ll
                    ll_updates += 1
            if cfg.train.ablation_mode in [
                "HRL-VGAE", "HRL-noVGAE", "HRL-MLP", "HRL-noGRU", "HRL-noPref",
                "GreedyLowLevel", "Greedy-LL",
            ]:
                loss_hl = hl_agent.train_step(refresh_fn=replay_refresh)
                if loss_hl is not None:
                    hl_loss_acc += loss_hl
                    hl_updates += 1

        if (not train) and online_adaptation and (fixed_weight is None):
            win_attempted += 1
            if not embedding_failed:
                win_accepted += 1
                win_cost += deploy_cost
            if win_attempted >= max(1, int(adaptation_window_size)):
                win_ar = win_accepted / win_attempted
                win_cpa = (win_cost / win_accepted) if win_accepted > 0 else None
                prev_w = (w_accept, w_cost)
                w_accept, w_cost = scalarizer.adapt_weights(
                    win_ar,
                    win_cpa,
                    accepted=win_accepted,
                    total_cost=win_cost,
                )
                pareto_w = torch.tensor([w_accept, w_cost], dtype=torch.float32, device=device)
                window_logs.append({
                    "window_idx": len(window_logs) + 1,
                    "attempted": win_attempted,
                    "accepted": win_accepted,
                    "ar": win_ar,
                    "total_cost": win_cost,
                    "cost_per_accepted": win_cpa,
                    "normalized_cost": (
                        normalize_cost(win_cpa, *cost_reference_bounds)
                        if win_cpa is not None else None
                    ),
                    "cost_reference_min": cost_reference_bounds[0],
                    "cost_reference_max": cost_reference_bounds[1],
                    "prev_w_acc": prev_w[0],
                    "prev_w_cost": prev_w[1],
                    "new_w_acc": w_accept,
                    "new_w_cost": w_cost,
                })
                win_accepted, win_attempted, win_cost = 0, 0, 0.0

        sfc_step_count += 1
        if progress_callback is not None:
            total_requests = (
                len(env._all_requests) if getattr(env, "_dataset_mode", False) else None
            )
            progress_callback(
                {
                    "steps": sfc_step_count,
                    "requests_processed": (
                        min(env.total_attempted, total_requests)
                        if total_requests is not None
                        else env.total_attempted
                    ),
                    "total_requests": total_requests,
                    "accepted": env.accepted,
                    "rejected": env.rejected,
                    "acceptance_ratio": env.acceptance_ratio(),
                    "total_deploy_cost": env.total_deploy_cost,
                    "vgae_updates": vgae_updates,
                    "hl_updates": hl_updates,
                    "ll_updates": ll_updates,
                    "hl_buffer_size": len(hl_agent.buffer),
                    "ll_buffer_size": len(ll_agent.buffer),
                }
            )
        if not env.queue:
            done = env.step_time()
            if not done:
                z_nodes, z_global, x, ei, _mu, _logvar = encode_graph(vgae, env, device, cfg)
                z_nodes_cpu = z_nodes.cpu() if train else None

    env.drain_pending_operations()
    if progress_callback is not None:
        total_requests = (
            len(env._all_requests) if getattr(env, "_dataset_mode", False) else None
        )
        progress_callback(
            {
                "steps": sfc_step_count,
                "requests_processed": (
                    min(env.total_attempted, total_requests)
                    if total_requests is not None
                    else env.total_attempted
                ),
                "total_requests": total_requests,
                "accepted": env.accepted,
                "rejected": env.rejected,
                "acceptance_ratio": env.acceptance_ratio(),
                "total_deploy_cost": env.total_deploy_cost,
                "vgae_updates": vgae_updates,
                "hl_updates": hl_updates,
                "ll_updates": ll_updates,
                "hl_buffer_size": len(hl_agent.buffer),
                "ll_buffer_size": len(ll_agent.buffer),
            }
        )

    if (not train) and online_adaptation and (fixed_weight is None) and win_attempted > 0:
        win_ar = win_accepted / win_attempted
        win_cpa = (win_cost / win_accepted) if win_accepted > 0 else None
        prev_w = (w_accept, w_cost)
        w_accept, w_cost = scalarizer.adapt_weights(
            win_ar,
            win_cpa,
            accepted=win_accepted,
            total_cost=win_cost,
        )
        pareto_w = torch.tensor([w_accept, w_cost], dtype=torch.float32, device=device)
        window_logs.append({
            "window_idx": len(window_logs) + 1,
            "attempted": win_attempted,
            "accepted": win_accepted,
            "ar": win_ar,
            "total_cost": win_cost,
            "cost_per_accepted": win_cpa,
            "normalized_cost": (
                normalize_cost(win_cpa, *cost_reference_bounds)
                if win_cpa is not None else None
            ),
            "cost_reference_min": cost_reference_bounds[0],
            "cost_reference_max": cost_reference_bounds[1],
            "prev_w_acc": prev_w[0],
            "prev_w_cost": prev_w[1],
            "new_w_acc": w_accept,
            "new_w_cost": w_cost,
        })

    if pareto_archive is not None and env.accepted > 0:
        pareto_archive.add(
            np.array(
                [ep_r_acc / max(1, env.accepted), ep_r_cost / max(1, env.accepted)],
                dtype=np.float64,
            ),
            episode=getattr(env, "_episode_id", 0),
            w_accept=w_accept, w_cost=w_cost,
            acceptance_ratio=env.acceptance_ratio(),
            total_deploy_cost=env.total_deploy_cost,
        )

    cost_per_accepted_val = (env.total_deploy_cost / env.accepted) if env.accepted > 0 else None
    post_w_accept, post_w_cost = w_accept, w_cost
    controller = scalarizer.controller
    preference_update = {
        "called": False,
        "status": "skipped",
        "reason": "adaptation_disabled",
        "ar": env.acceptance_ratio(),
        "cost_per_accepted": cost_per_accepted_val,
        "normalized_cost": (
            normalize_cost(cost_per_accepted_val, *cost_reference_bounds)
            if cost_per_accepted_val is not None else None
        ),
        "cost_reference_min": cost_reference_bounds[0],
        "cost_reference_max": cost_reference_bounds[1],
        "ar_history_size": len(controller.ar_history),
        "cost_history_size": len(controller.cost_history),
        "required_history_size": controller.window_n if controller.mode == "adaptive" else 0,
        "theta_before": float(controller.theta),
        "theta_after": float(controller.theta),
        "w_before": (float(controller.w_acc), float(controller.w_cost)),
        "w_after": (float(controller.w_acc), float(controller.w_cost)),
        "delta_w_acc": 0.0,
        "propagated_to_next_policy_decision": False,
    }
    if train and fixed_weight is None:
        controller.observe_training_sample(
            env.acceptance_ratio(), env.accepted, cost_per_accepted_val
        )
        if preference_updates_enabled:
            theta_before = float(controller.theta)
            w_before = controller.weights
            post_w_accept, post_w_cost = scalarizer.adapt_weights(
                env.acceptance_ratio(),
                cost_per_accepted_val,
                accepted=env.accepted,
                total_cost=env.total_deploy_cost,
            )
            record = controller.history[-1]
            preference_update = {
                "called": True,
                "status": record.status,
                "reason": record.reason,
                "ar": record.ar,
                "cost_per_accepted": record.cost_per_accepted,
                "normalized_cost": record.normalized_cost,
                "cost_reference_min": record.cost_reference_min,
                "cost_reference_max": record.cost_reference_max,
                "ar_history_size": record.ar_history_size,
                "cost_history_size": record.cost_history_size,
                "required_history_size": record.required_history_size,
                "theta_before": theta_before,
                "theta_after": float(controller.theta),
                "w_before": w_before,
                "w_after": controller.weights,
                "delta_w_acc": float(controller.w_acc - w_before[0]),
                "propagated_to_next_policy_decision": True,
            }
        else:
            preference_update["reason"] = "training_warmup"
            preference_update["propagated_to_next_policy_decision"] = True
    elif train and fixed_weight is not None:
        preference_update["reason"] = "fixed_weight_override"

    post_theta = float(controller.theta)
    if evaluation_scalarizer_state is not None:
        scalarizer.load_state_dict(evaluation_scalarizer_state)

    generated_requests = len(env._all_requests) if getattr(env, "_dataset_mode", False) else env.total_attempted
    if vgae is not None:
        vgae._replay_history = None
        vgae._last_replay_context = None

    return {
        "hl_reward": ep_hl_r, "ll_reward": ep_ll_r,
        "r_acc_mean": (ep_r_acc / env.accepted) if env.accepted > 0 else 0.0,
        "r_cost_mean": (ep_r_cost / env.accepted) if env.accepted > 0 else 0.0,
        "acceptance_ratio": env.acceptance_ratio(),
        "generated_requests": int(generated_requests),
        "attempted_requests": int(env.total_attempted),
        "accepted": env.accepted, "rejected": env.rejected,
        "expired": int(getattr(env, "expired", 0)),
        "vgae_loss": vgae_loss_acc / max(1, vgae_updates),
        "hl_loss": hl_loss_acc / max(1, hl_updates),
        "ll_loss": ll_loss_acc / max(1, ll_updates),
        "hl_updates": hl_updates, "ll_updates": ll_updates,
        "epsilon_hl": hl_agent.epsilon, "epsilon_ll": ll_agent.epsilon,
        "total_deploy_cost": env.total_deploy_cost,
        "avg_cost_per_accepted": cost_per_accepted_val if cost_per_accepted_val is not None else 0.0,
        "cost_per_accepted": cost_per_accepted_val,
        "normalized_cost": (
            normalize_cost(cost_per_accepted_val, *cost_reference_bounds)
            if cost_per_accepted_val is not None else None
        ),
        "cost_reference_min": cost_reference_bounds[0],
        "cost_reference_max": cost_reference_bounds[1],
        "total_node_placement_cost": env.total_node_placement_cost,
        "w_accept": init_w_accept, "w_cost": init_w_cost,
        "post_w_accept": post_w_accept, "post_w_cost": post_w_cost,
        "preference_theta": init_theta,
        "post_preference_theta": post_theta,
        "preference_update": preference_update,
        "window_logs": window_logs,
        "pareto_archive_size": len(pareto_archive) if pareto_archive else 0,
    }


def main():
    experiment_started = time.perf_counter()
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dir", type=str, default="")
    parser.add_argument("--train-file", type=str, default="")
    parser.add_argument("--val-dir", type=str, default="")
    parser.add_argument("--val-file", type=str, default="")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--pretrained-vgae", type=str, default="")
    parser.add_argument("--ll-checkpoint", type=str, default="")
    parser.add_argument("--csv", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--passes-per-file", type=int, default=1)
    parser.add_argument("--warmup-epochs", type=int, default=2)
    parser.add_argument("--log-interval-steps", type=int, default=25)
    parser.add_argument("--log-interval-seconds", type=float, default=30.0)
    parser.add_argument("--resume-train", action="store_true")
    parser.add_argument("--save-replay-buffer", action="store_true")
    parser.add_argument("--verbose", action="store_true")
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
    parser.add_argument(
        "--controller-mode",
        type=str,
        default="adaptive",
        choices=["adaptive", "target_feedback", "operational_feedback", "ar_only", "fixed"],
    )
    parser.add_argument("--target-ar", type=float, default=None)
    parser.add_argument("--cost-budget", type=float, default=None)
    parser.add_argument("--alpha-w", type=float, default=0.05)
    parser.add_argument("--lambda-cost", type=float, default=1.0)
    parser.add_argument("--deadband", type=float, default=0.05)
    parser.add_argument("--chebyshev-rho", type=float, default=0.05)
    parser.add_argument("--temporal", action="store_true")
    parser.add_argument("--no-gru", action="store_true")
    parser.add_argument("--encoder-type", type=str, default="vgae", choices=["vgae", "gcn", "mlp"])
    parser.add_argument("--no-pref-state", action="store_true")
    parser.add_argument("--topology", type=str, default=None)
    parser.add_argument("--distribution", type=str, default=None)
    parser.add_argument("--difficulty", "--workload", dest="difficulty", type=str, default=None)
    args = parser.parse_args()

    log_event("EXPERIMENT", "START | Initializing training experiment")
    experiment_config = load_experiment_config()
    topology, distribution, difficulty = resolve_scenario(
        experiment_config,
        args.topology,
        args.distribution,
        args.difficulty,
    )
    args.ablation = args.ablation or experiment_config["experiment"]["ablation"]
    scenario = f"{topology.lower()}_{distribution.lower()}_{difficulty.lower()}"
    if not args.train_file:
        args.train_file = str(Path(experiment_config["paths"]["testcase_dir"]).resolve() / f"{scenario}.json")
    if args.checkpoint is None:
        args.checkpoint = resolve_checkpoint_output(
            experiment_config, topology, distribution, difficulty, args.ablation
        )
    if args.csv is None:
        args.csv = str(Path(experiment_config["paths"]["logs_dir"]).resolve() / f"{scenario}.csv")

    cfg = Config()
    cfg.train.ablation_mode = args.ablation
    cfg.train.seed = DEFAULT_SEED
    cfg.vgae.encoder_type = "mlp" if args.ablation == "HRL-MLP" else args.encoder_type
    if args.ablation == "HRL-noGRU" or args.no_gru:
        cfg.vgae.temporal = False
    elif args.temporal:
        cfg.vgae.temporal = True
    if args.ablation == "HRL-noPref" or args.no_pref_state:
        cfg.train.use_preference_in_state = False

    cfg.pareto.controller_mode = args.controller_mode
    cfg.pareto.target_ar = args.target_ar
    cfg.pareto.cost_budget = args.cost_budget
    cfg.pareto.alpha_w = float(args.alpha_w)
    cfg.pareto.lambda_cost = float(args.lambda_cost)
    cfg.pareto.deadband = float(args.deadband)
    cfg.pareto.chebyshev_rho = float(args.chebyshev_rho)

    set_seeds(DEFAULT_SEED)
    device = _auto_device()
    env_meta = _runtime_env_meta(device, DEFAULT_SEED)

    with ProgressMonitor("SCENARIO_LOADING", "Resolving training episode paths"):
        train_paths = [args.train_file] if args.train_file else discover_episodes(args.train_dir)
    if not train_paths:
        raise FileNotFoundError("No training files found.")
    with ProgressMonitor("SCENARIO_LOADING", "Resolving validation episode paths"):
        val_paths = [args.val_file] if args.val_file else (discover_episodes(args.val_dir) if args.val_dir else [])
    log_event(
        "EXPERIMENT",
        f"Configuration resolved | Scenario: {topology}-{distribution}-{difficulty} | "
        f"Training files: {len(train_paths)} | Validation files: {len(val_paths)} | "
        f"Device: {device} | Seed: {DEFAULT_SEED}",
    )
    log_event(
        "SCENARIO_LOADING",
        f"Resolved training and validation paths for {topology}-{distribution}-{difficulty}",
    )
    test_root = Path(experiment_config["paths"]["test_episode_dir"])
    if not test_root.is_absolute():
        test_root = Path(__file__).resolve().parent.parent / test_root
    test_root = test_root.resolve()
    test_scenario_dir = (
        test_root / topology.lower() / distribution.lower() / difficulty.lower()
    )
    test_paths = sorted(str(path) for path in test_scenario_dir.glob("episode_*.json"))
    with ProgressMonitor(
        "SCENARIO_LOADING",
        f"Validating train/validation/test splits ({len(train_paths)}/{len(val_paths)}/{len(test_paths)} files)",
    ):
        split_manifests = _validate_disjoint_episode_paths(
            train_paths, val_paths, test_paths
        )
        checkpoint_metadata = build_checkpoint_metadata(
            cfg, split_manifests, str(test_root)
        )
    best_ckpt_path = ""
    if val_paths:
        root, ext = os.path.splitext(args.checkpoint)
        best_ckpt_path = f"{root}_best{ext or '.pt'}"

    is_target_mode = cfg.pareto.controller_mode in ("target_feedback", "operational_feedback")
    controller = AdaptivePreferenceController(
        cfg.pareto,
        seed=DEFAULT_SEED,
        validate_targets=is_target_mode,
    )
    scalarizer = ParetoScalarizer(cfg, controller=controller)
    with ProgressMonitor("ENV_INIT", f"Initializing environment and policies on {device}"):
        env = NFVEnvironment(cfg)
        vgae = MNVGAE(cfg).to(device)
        hl_agent = HLAgent(cfg, device, scalarizer=scalarizer)
        ll_agent = LLAgent(cfg, device, scalarizer=scalarizer)
    vgae_optimizer = (
        load_pretrained_vgae(vgae, args.pretrained_vgae, device, cfg)
        if args.pretrained_vgae else optim.Adam(vgae.parameters(), lr=cfg.vgae.lr)
    )

    ll_frozen = False
    if args.ll_checkpoint:
        with ProgressMonitor("CHECKPOINT", f"Loading frozen LL policy: {args.ll_checkpoint}"):
            _ckpt = torch.load(args.ll_checkpoint, map_location=device, weights_only=False)
            _validate_ckpt_arch(_ckpt, cfg, check_rl=True)
            ll_agent.q_net.load_state_dict(_ckpt["ll_q"])
            ll_agent.target_net.load_state_dict(_ckpt["ll_q"])
        ll_agent.epsilon = cfg.qnet.eps_end
        ll_frozen = True
        log_event("CHECKPOINT", f"LL policy loaded from {args.ll_checkpoint}; training frozen")

    tracker = MetricsTracker()
    pareto_archive = ParetoArchive(max_size=DEFAULT_ARCHIVE_SIZE)

    best_val_ar = -1.0
    best_val_cost = float("inf")
    start_epoch = 1
    global_ep = 0
    total_train_episodes = args.epochs * len(train_paths) * args.passes_per_file
    warmup_episodes = args.warmup_epochs * len(train_paths) * args.passes_per_file
    decay_episodes = int((total_train_episodes - warmup_episodes) * 0.75)
    eps_decay_per_ep = (cfg.qnet.eps_end / cfg.qnet.eps_start) ** (1.0 / max(1, decay_episodes))

    if args.resume_train and os.path.isfile(args.checkpoint):
        with ProgressMonitor("CHECKPOINT", f"Loading resume checkpoint: {args.checkpoint}"):
            _rckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        validate_checkpoint_compatibility(
            _rckpt.get("experiment_metadata"), cfg
        )
        saved_split = _rckpt["experiment_metadata"].get("data_split")
        if saved_split != checkpoint_metadata["data_split"]:
            raise ValueError(
                "Cannot resume training with different train/validation/test episode splits."
            )
        _validate_ckpt_arch(
            _rckpt, cfg, check_rl=True, require_ablation_match=True
        )
        vgae_state = _rckpt["vgae"]
        if not cfg.vgae.temporal:
            vgae_state = {k: v for k, v in vgae_state.items() if not k.startswith("temporal_cell.")}
        vgae.load_state_dict(vgae_state)
        hl_agent.q_net.load_state_dict(_rckpt["hl_q"])
        hl_agent.target_net.load_state_dict(_rckpt.get("hl_target_q", _rckpt["hl_q"]))
        ll_agent.q_net.load_state_dict(_rckpt["ll_q"])
        ll_agent.target_net.load_state_dict(_rckpt.get("ll_target_q", _rckpt["ll_q"]))
        if "hl_opt" in _rckpt:
            hl_agent.optimizer.load_state_dict(_rckpt["hl_opt"])
        if "ll_opt" in _rckpt:
            ll_agent.optimizer.load_state_dict(_rckpt["ll_opt"])
        if vgae_optimizer is not None and _rckpt.get("vgae_opt") is not None:
            vgae_optimizer.load_state_dict(_rckpt["vgae_opt"])
        hl_agent.epsilon = float(_rckpt.get("epsilon_hl", hl_agent.epsilon))
        if not ll_frozen:
            ll_agent.epsilon = float(_rckpt.get("epsilon_ll", ll_agent.epsilon))
        hl_agent.train_steps = int(_rckpt.get("hl_train_steps", 0))
        ll_agent.train_steps = int(_rckpt.get("ll_train_steps", 0))
        if "scalarizer_state" in _rckpt:
            scalarizer.load_state_dict(_rckpt["scalarizer_state"])
        else:
            scalarizer.w_accept = float(_rckpt.get("w_accept", scalarizer.w_accept))
            scalarizer.w_cost = float(_rckpt.get("w_cost", scalarizer.w_cost))
        if getattr(vgae, "temporal_enabled", False) and "vgae_graph_states" in _rckpt:
            vgae._graph_states = {
                k: v.to(device) for k, v in _rckpt["vgae_graph_states"].items()
            }
        start_epoch = int(_rckpt.get("epoch", 0)) + 1
        global_ep = int(_rckpt.get("global_ep", 0))
        best_val_ar = float(_rckpt.get("best_val_ar", -1.0))
        best_val_cost = float(_rckpt.get("best_val_cost", float("inf")))
        if "hl_buffer" in _rckpt:
            if any(len(transition) < 12 for transition in _rckpt["hl_buffer"]):
                raise ValueError(
                    "Saved HL replay lacks raw observations; resume without legacy replay "
                    "or retrain to refresh embeddings."
                )
            hl_agent.buffer.buf.extend(_rckpt["hl_buffer"])
        if "ll_buffer" in _rckpt:
            if any(len(transition) < 6 for transition in _rckpt["ll_buffer"]):
                raise ValueError(
                    "Saved LL replay lacks raw observations; resume without legacy replay "
                    "or retrain to refresh embeddings."
                )
            ll_agent.buffer.buf.extend(_rckpt["ll_buffer"])
        rng_s = _rckpt.get("rng_states")
        if rng_s:
            random.setstate(rng_s["python"])
            np.random.set_state(rng_s["numpy"])
            torch.set_rng_state(rng_s["torch"].cpu())
            if torch.cuda.is_available() and rng_s.get("cuda") is not None:
                torch.cuda.set_rng_state_all([t.cpu() for t in rng_s["cuda"]])
        log_event(
            "CHECKPOINT",
            f"Resumed from {args.checkpoint} at epoch {start_epoch}, global_ep={global_ep}",
        )

    parsed_cache = {}
    val_cache = {}
    paths_to_parse = (train_paths if len(train_paths) <= 50 else []) + val_paths
    with ProgressMonitor(
        "SCENARIO_LOADING",
        f"Parsing {len(paths_to_parse)} training and validation episodes",
    ) as parse_monitor:
        for index, path in enumerate(paths_to_parse, start=1):
            cache = parsed_cache if path in train_paths else val_cache
            cache[path] = parse_episode(path)
            parse_monitor.report(
                f"Loaded {Path(path).name}",
                current=index,
                total=len(paths_to_parse),
                unit="files",
            )
    train_cost_bounds = cost_reference_bounds_for_paths(train_paths, cfg)
    val_cost_bounds = cost_reference_bounds_for_paths(val_paths, cfg) if val_paths else {}

    def _build_ckpt_payload(epoch_num: int) -> dict:
        payload = {
            "vgae": vgae.state_dict(),
            "hl_q": hl_agent.q_net.state_dict(),
            "ll_q": ll_agent.q_net.state_dict(),
            "ablation_mode": cfg.train.ablation_mode,
            "arch_cfg": {
                "d_in": cfg.vgae.d_in,
                "d_hidden": cfg.vgae.d_hidden,
                "d_latent": cfg.vgae.d_latent,
                "temporal": cfg.vgae.temporal,
                "encoder_type": cfg.vgae.encoder_type,
                "d_sfc": cfg.qnet.d_sfc,
                "d_vnf": cfg.qnet.d_vnf,
                "d_hl_input": cfg.d_hl_input,
                "d_ll_input": cfg.d_ll_input,
            },
            "experiment_metadata": checkpoint_metadata,
            "env_meta": env_meta,
            "hl_target_q": hl_agent.target_net.state_dict(),
            "ll_target_q": ll_agent.target_net.state_dict(),
            "hl_opt": hl_agent.optimizer.state_dict(),
            "ll_opt": ll_agent.optimizer.state_dict(),
            "vgae_opt": vgae_optimizer.state_dict() if vgae_optimizer is not None else None,
            "w_accept": float(scalarizer.w_accept),
            "w_cost": float(scalarizer.w_cost),
            "scalarizer_state": scalarizer.state_dict(),
            "vgae_graph_states": (
                {k: v.detach().cpu() for k, v in vgae._graph_states.items()}
                if getattr(vgae, "temporal_enabled", False)
                else {}
            ),
            "epsilon_hl": hl_agent.epsilon,
            "epsilon_ll": ll_agent.epsilon,
            "hl_train_steps": hl_agent.train_steps,
            "ll_train_steps": ll_agent.train_steps,
            "epoch": epoch_num,
            "global_ep": global_ep,
            "best_val_ar": best_val_ar,
            "best_val_cost": best_val_cost,
            "rng_states": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            },
        }
        if args.save_replay_buffer:
            payload["hl_buffer"] = list(hl_agent.buffer.buf)
            payload["ll_buffer"] = list(ll_agent.buffer.buf)
        return payload

    completed_training_episodes = 0
    completed_scenarios = set()
    successful_requests = 0
    failed_requests = 0
    evaluation_successful_requests = 0
    evaluation_failed_requests = 0
    total_deploy_cost = 0.0
    training_duration = 0.0
    evaluation_duration = 0.0
    last_train_ar = None
    last_train_cost = None
    last_eval_ar = None
    last_eval_cost = None
    if warmup_episodes:
        log_event(
            "WARMUP",
            f"START | Collecting initial experiences across {warmup_episodes} episodes",
        )
    log_event(
        "TRAIN",
        f"START | Policy optimization across {max(0, args.epochs - start_epoch + 1)} epochs",
    )
    with TrainingLogger(log_dir=DEFAULT_LOG_DIR, csv_path=args.csv) as logger:
        try:
            for epoch in range(start_epoch, args.epochs + 1):
                epoch_paths = train_paths.copy()
                random.shuffle(epoch_paths)
                is_warmup = epoch <= args.warmup_epochs

                for path in epoch_paths:
                    if path in parsed_cache:
                        G, reqs, _, topo_id = parsed_cache[path]
                    else:
                        log_event("SCENARIO_LOADING", f"Loading training scenario: {path}")
                        G, reqs, _, topo_id = parse_episode(path)
                    for _ in range(args.passes_per_file):
                        global_ep += 1
                        if is_warmup:
                            hl_agent.epsilon, ll_agent.epsilon = 1.0, 1.0

                        phase = "WARMUP" if is_warmup else "TRAIN"
                        scenario_name = _scenario_label(path)
                        log_event(
                            "ENV_INIT",
                            f"Scenario: {scenario_name} | Episode: {global_ep}/{total_train_episodes}",
                        )
                        env.reset(G, reqs, topology_id=topo_id)
                        env._episode_id = global_ep
                        ep_start = time.perf_counter()

                        with ProgressMonitor(
                            phase,
                            f"Episode {global_ep}/{total_train_episodes} | Scenario: {scenario_name}",
                            log_interval_steps=args.log_interval_steps,
                            log_interval_seconds=args.log_interval_seconds,
                        ) as episode_monitor:
                            def report_training_progress(progress):
                                request_total = progress["total_requests"]
                                detail = (
                                    f"Episode {global_ep}/{total_train_episodes} | "
                                    f"Scenario: {scenario_name} | "
                                    f"Accepted: {progress['accepted']} | "
                                    f"Rejected: {progress['rejected']} | "
                                    f"AR: {progress['acceptance_ratio']:.3f} | "
                                    f"Cost: {progress['total_deploy_cost']:.2f} | "
                                    f"VGAE updates: {progress['vgae_updates']} | "
                                    f"HL updates: {progress['hl_updates']} | "
                                    f"LL updates: {progress['ll_updates']} | "
                                    f"Replay HL/LL: {progress['hl_buffer_size']}/"
                                    f"{progress['ll_buffer_size']}"
                                )
                                episode_monitor.report(
                                    detail,
                                    current=progress["requests_processed"],
                                    total=request_total,
                                    unit="requests",
                                )

                            stats = run_episode(
                                env, vgae, hl_agent, ll_agent, vgae_optimizer, scalarizer, cfg, device,
                                pareto_archive=pareto_archive, tracker=tracker, train=True,
                                verbose=args.verbose and global_ep <= 2,
                                fixed_weight=None,
                                ll_frozen=ll_frozen,
                                preference_updates_enabled=not is_warmup,
                                cost_reference_bounds=train_cost_bounds[str(Path(path).resolve())],
                                progress_callback=report_training_progress,
                            )

                        if not is_warmup:
                            hl_agent.epsilon = max(cfg.qnet.eps_end, hl_agent.epsilon * eps_decay_per_ep)
                            if not ll_frozen:
                                ll_agent.epsilon = max(cfg.qnet.eps_end, ll_agent.epsilon * eps_decay_per_ep)

                        stats["epsilon_hl"], stats["epsilon_ll"] = hl_agent.epsilon, ll_agent.epsilon
                        m = tracker.flush_episode(global_ep, env, stats)
                        logger.log(m)

                        episode_duration = time.perf_counter() - ep_start
                        training_duration += episode_duration
                        completed_training_episodes += 1
                        completed_scenarios.add(scenario_name)
                        successful_requests += m.accepted
                        failed_requests += m.rejected
                        total_deploy_cost += m.total_deploy_cost
                        last_train_ar = m.acceptance_ratio
                        last_train_cost = m.total_deploy_cost
                        log_event(
                            phase,
                            f"Episode {global_ep}/{total_train_episodes} | Scenario: {scenario_name} | "
                            f"Accepted: {m.accepted} | Rejected: {m.rejected} | "
                            f"AR: {m.acceptance_ratio:.3f} | Cost: {m.total_deploy_cost:.2f} | "
                            f"HV: N/A (not computed per episode) | Elapsed: {format_elapsed(episode_duration)} | "
                            f"HL updates: {stats['hl_updates']} | LL updates: {stats['ll_updates']} | "
                            f"VGAE loss: {m.vgae_loss:.4f}",
                        )
                        pref = stats["preference_update"]
                        pref_cost = pref["cost_per_accepted"]
                        pref_cost_text = "N/A" if pref_cost is None else f"{pref_cost:.3f}"
                        norm_cost = pref.get("normalized_cost")
                        norm_cost_text = "N/A" if norm_cost is None else f"{norm_cost:.4f}"
                        log_event(
                            "PREFERENCE",
                            f"Episode {global_ep} | "
                            f"status={pref['status']} | reason={pref['reason']} | "
                            f"called={pref['called']} | AR={pref['ar']:.3f} | "
                            f"cost_per_accepted={pref_cost_text} | normalized_cost={norm_cost_text} "
                            f"[{pref.get('cost_reference_min')},{pref.get('cost_reference_max')}] | "
                            f"history={pref['ar_history_size']}/{pref['cost_history_size']} "
                            f"(required={pref['required_history_size']}) | "
                            f"theta={pref['theta_before']:.4f}->{pref['theta_after']:.4f} | "
                            f"episode_w=({stats['w_accept']:.4f},{stats['w_cost']:.4f})->"
                            f"({stats['post_w_accept']:.4f},{stats['post_w_cost']:.4f}) | "
                            f"update_w=({pref['w_before'][0]:.4f},{pref['w_before'][1]:.4f})->"
                            f"({pref['w_after'][0]:.4f},{pref['w_after'][1]:.4f}) | "
                            f"delta_w_acc={pref['delta_w_acc']:+.5f} | "
                            f"next_decision={pref['propagated_to_next_policy_decision']}",
                        )

                if val_paths and (not is_warmup or epoch == args.epochs):
                    prev_hl_eps, prev_ll_eps = hl_agent.epsilon, ll_agent.epsilon
                    hl_agent.epsilon, ll_agent.epsilon = 0.0, 0.0
                    val_ars, val_costs = [], []
                    try:
                        with torch.no_grad():
                            for vp in val_paths:
                                vG, vreqs, _, vtopo = val_cache[vp]
                                env.reset(vG, vreqs, topology_id=vtopo)
                                val_scenario = _scenario_label(vp)
                                eval_start = time.perf_counter()
                                with ProgressMonitor(
                                    "EVAL",
                                    f"Validation scenario: {val_scenario} | Seed: {DEFAULT_SEED}",
                                    log_interval_steps=args.log_interval_steps,
                                    log_interval_seconds=args.log_interval_seconds,
                                ) as eval_monitor:
                                    def report_validation_progress(progress):
                                        detail = (
                                            f"Scenario: {val_scenario} | Seed: {DEFAULT_SEED} | "
                                            f"Accepted: {progress['accepted']} | "
                                            f"Rejected: {progress['rejected']} | "
                                            f"AR: {progress['acceptance_ratio']:.3f} | "
                                            f"Cost: {progress['total_deploy_cost']:.2f}"
                                        )
                                        eval_monitor.report(
                                            detail,
                                            current=progress["requests_processed"],
                                            total=progress["total_requests"],
                                            unit="requests",
                                        )

                                    vstats = run_episode(
                                        env, vgae, hl_agent, ll_agent, None, scalarizer, cfg, device,
                                        train=False,
                                        cost_reference_bounds=val_cost_bounds[str(Path(vp).resolve())],
                                        progress_callback=report_validation_progress,
                                    )
                                evaluation_duration += time.perf_counter() - eval_start
                                completed_scenarios.add(val_scenario)
                                last_eval_ar = float(vstats["acceptance_ratio"])
                                last_eval_cost = float(vstats["total_deploy_cost"])
                                evaluation_successful_requests += int(vstats["accepted"])
                                evaluation_failed_requests += int(vstats["rejected"])
                                val_ars.append(float(vstats["acceptance_ratio"]))
                                val_costs.append(
                                    float(vstats["normalized_cost"])
                                    if vstats["normalized_cost"] is not None
                                    else 1.0
                                )
                    finally:
                        hl_agent.epsilon, ll_agent.epsilon = prev_hl_eps, prev_ll_eps
                    v_ar, v_cost = float(np.mean(val_ars)), float(np.mean(val_costs))
                    log_event("VAL", f"Epoch {epoch} | val_AR={v_ar:.4f} | val_cost={v_cost:.2f}")
                    if v_ar > best_val_ar or (abs(v_ar - best_val_ar) < 1e-12 and v_cost < best_val_cost):
                        best_val_ar, best_val_cost = v_ar, v_cost
                        with ProgressMonitor("CHECKPOINT", f"Saving best checkpoint: {best_ckpt_path}"):
                            _atomic_torch_save(_build_ckpt_payload(epoch), best_ckpt_path)
                with ProgressMonitor(
                    "CHECKPOINT",
                    f"Saving checkpoint | Epoch: {epoch}/{args.epochs} | Path: {args.checkpoint}",
                ):
                    _atomic_torch_save(_build_ckpt_payload(epoch), args.checkpoint)
        except RuntimeError as e:
            if "out of memory" in str(e).lower() and torch.cuda.is_available():
                torch.cuda.empty_cache()
                log_event(
                    "OOM",
                    f"CUDA out of memory at global_ep={global_ep}; "
                    f"latest checkpoint preserved at {args.checkpoint}",
                )
            raise

    if start_epoch > args.epochs:
        log_event("TRAIN", f"Checkpoint already at epoch >= {args.epochs}: {args.checkpoint}")

    if args.csv and scalarizer.controller.history:
        wh_path = os.path.join(os.path.dirname(os.path.abspath(args.csv)), "weight_history.csv")
        os.makedirs(os.path.dirname(os.path.abspath(wh_path)), exist_ok=True)
        fieldnames = list(scalarizer.controller.history[0].to_dict().keys())
        with open(wh_path, "w", newline="") as f:
            w = _csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for rec in scalarizer.controller.history:
                w.writerow(rec.to_dict())

    if warmup_episodes:
        log_event(
            "WARMUP",
            f"COMPLETE | Episodes observed: {min(warmup_episodes, completed_training_episodes)}",
        )
    log_event(
        "TRAIN",
        f"COMPLETE | Episodes: {completed_training_episodes} | "
        f"Duration: {format_elapsed(training_duration)}",
    )
    aggregate_train_ar = (
        successful_requests / (successful_requests + failed_requests)
        if successful_requests + failed_requests
        else None
    )
    final_ar = last_train_ar if last_train_ar is not None else last_eval_ar
    final_cost = last_train_cost if last_train_cost is not None else last_eval_cost
    final_ar_text = "N/A" if final_ar is None else f"{final_ar:.4f}"
    final_cost_text = "N/A" if final_cost is None else f"{final_cost:.2f}"
    aggregate_ar_text = "N/A" if aggregate_train_ar is None else f"{aggregate_train_ar:.4f}"
    log_event(
        "EXPERIMENT",
        f"SUMMARY | Total elapsed: {format_elapsed(time.perf_counter() - experiment_started)} | "
        f"Training duration: {format_elapsed(training_duration)} | "
        f"Evaluation duration: {format_elapsed(evaluation_duration)} | "
        f"Completed episodes: {completed_training_episodes} | "
        f"Completed scenarios: {len(completed_scenarios)} | "
        f"Training successful/failed requests: {successful_requests}/{failed_requests} | "
        f"Validation successful/failed requests: "
        f"{evaluation_successful_requests}/{evaluation_failed_requests} | "
        f"Final AR: {final_ar_text} | Final episode deployment cost: {final_cost_text} | "
        f"Aggregate training AR: {aggregate_ar_text} | "
        f"Aggregate training deployment cost: {total_deploy_cost:.2f} | "
        f"Pareto archive points: {len(pareto_archive)} "
        f"(front metrics not computed) | Checkpoint: {args.checkpoint} | Results: {args.csv}",
    )
    log_event(
        "CHECKPOINT",
        f"Final policy weights=({scalarizer.w_accept:.4f}, {scalarizer.w_cost:.4f}) | "
        f"Checkpoint: {args.checkpoint} | Training log: {args.csv}",
    )


if __name__ == "__main__":
    main()