import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import networkx as nx
import numpy as np
import torch

from config import Config
from agents import HLAgent, LLAgent
from data import parse_episode
from data.generate_episodes import _serialize_request
from env import NFVEnvironment
from models import MNVGAE
from scripts.train import (
    ReplayObservationHistory,
    refresh_replay_embeddings,
    refresh_online_temporal_history,
    run_episode,
)
from utils import ParetoScalarizer
from utils.experiment_metadata import (
    build_checkpoint_metadata,
    validate_checkpoint_compatibility,
    validate_disjoint_splits,
    validate_evaluation_split,
)
from utils.graph_generator import SFCRequest, VNF
from utils.dijkstra import compute_path_cost_delay, custom_dijkstra
from utils.pareto_metrics import compute_hv


def _small_graph():
    graph = nx.Graph()
    graph.add_node(
        0,
        cpu_total=100.0,
        ram_total=50.0,
        hdd_total=20.0,
        is_function_node=True,
        proc_delay=0.0,
        cost_cpu=1.0,
        cost_ram=1.0,
        cost_stor=1.0,
    )
    graph.add_node(
        1,
        cpu_total=100.0,
        ram_total=50.0,
        hdd_total=20.0,
        is_function_node=True,
        proc_delay=0.0,
        cost_cpu=1.0,
        cost_ram=1.0,
        cost_stor=1.0,
    )
    graph.add_edge(0, 1, bw_total=10.0, delay=1.0)
    return graph


def _request(*, arrival=0, deadline=10, cpu=5.0, bandwidth=2.0):
    return SFCRequest(
        sfc_id=0,
        source=0,
        dest=1,
        bandwidth=bandwidth,
        vnf_sequence=[VNF(vnf_id=0, cpu_req=cpu)],
        deadline=deadline,
        arrival_time=arrival,
    )


class TestDeadlineAndRevenue(unittest.TestCase):
    def test_generated_deadline_roundtrips_as_relative_duration(self):
        serialized = _serialize_request(
            {
                "arrival": 3.0,
                "start": 5,
                "st": 0,
                "dest": 1,
                "Fr": [0],
                "br": 2.0,
                "dr": (5 - 3) + 2.0 * 1.5,
            }
        )
        self.assertEqual(serialized["T"], 3.0)
        self.assertEqual(serialized["d_max"], 5.0)
        self.assertNotIn("start", serialized)
        episode = {
            "V": {
                "v0": {"server": False},
                "v1": {
                    "server": True,
                    "c_v": 100.0,
                    "r_v": 50.0,
                    "h_v": 20.0,
                },
            },
            "E": [{"u": "v0", "v": "v1", "b_l": 10.0, "d_l": 1.0}],
            "F": [{"c_f": 5.0}],
            "R": [serialized],
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "episode.json"
            path.write_text(json.dumps(episode), encoding="utf-8")
            _, requests, _, _ = parse_episode(str(path))
        request = requests[0]
        self.assertEqual(request.arrival_time, 3)
        self.assertEqual(request.deadline, 8)
        self.assertFalse(request.is_expired(7))
        self.assertTrue(request.is_expired(8))

    def test_loader_rejects_negative_relative_deadline(self):
        episode = {
            "V": {"v0": {"server": False}},
            "E": [],
            "F": [],
            "R": [{
                "T": 0,
                "d_max": -1,
                "st_r": "v0",
                "d_r": "v0",
                "b_r": 1,
                "F_r": [],
            }],
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "invalid.json"
            path.write_text(json.dumps(episode), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "negative relative deadline"):
                parse_episode(str(path))

    def test_revenue_scale_is_identical_in_dataset_and_synthetic_modes(self):
        cfg = Config()
        cfg.sfc.vnf_len_min = 1
        cfg.sfc.vnf_len_max = 4
        dataset_env = NFVEnvironment(cfg)
        dataset_env.reset(_small_graph(), [_request(cpu=500.0, bandwidth=100.0)])
        expected = 0.001 * 500.0 + 0.001 * 100.0 * 2.0
        self.assertAlmostEqual(dataset_env._max_norm_revenue, expected)
        self.assertAlmostEqual(
            dataset_env.norm_revenue(_request(cpu=500.0, bandwidth=100.0))
            / dataset_env._max_norm_revenue,
            1.0,
        )

        cfg.network.num_nodes = 4
        cfg.network.function_node_ratio = 0.5
        synthetic_env = NFVEnvironment(cfg, seed=7)
        synthetic_env.reset()
        self.assertAlmostEqual(synthetic_env._max_norm_revenue, expected)


class TestReplayAndTemporalState(unittest.TestCase):
    def test_non_temporal_replay_refresh_only_encodes_requested_observations(self):
        cfg = Config()
        cfg.vgae.encoder_type = "mlp"
        cfg.vgae.temporal = False
        vgae = MNVGAE(cfg)
        history = ReplayObservationHistory("small")
        edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
        for index in range(32):
            history.add(
                (index, float(index)),
                torch.full((2, cfg.vgae.d_in), float(index)),
                edge_index,
            )

        with patch.object(vgae, "forward", wraps=vgae.forward) as forward:
            refreshed = refresh_replay_embeddings(
                [(history, 7), (history, 31)],
                vgae,
                torch.device("cpu"),
                cfg,
            )

        self.assertEqual(forward.call_count, 2)
        self.assertEqual(set(refreshed), {(history.cache_id, 7), (history.cache_id, 31)})

    def test_replay_embeddings_are_recomputed_from_raw_observation_history(self):
        cfg = Config()
        cfg.vgae.encoder_type = "mlp"
        cfg.vgae.temporal = True
        vgae = MNVGAE(cfg)
        history = ReplayObservationHistory("small")
        edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
        x0 = torch.randn(2, cfg.vgae.d_in)
        x1 = torch.randn(2, cfg.vgae.d_in)
        history.add((0, 0.0), x0, edge_index)
        history.add((1, 1.0), x1, edge_index)
        live_state = torch.ones(2 * cfg.vgae.d_latent)
        vgae._graph_states["live"] = live_state

        contexts = [(history, 0), (history, 1)]
        before = refresh_replay_embeddings(contexts, vgae, torch.device("cpu"), cfg)
        with torch.no_grad():
            vgae.mlp_out.weight.add_(1.0)
        vgae.mark_encoder_updated()
        after = refresh_replay_embeddings(contexts, vgae, torch.device("cpu"), cfg)
        online = refresh_online_temporal_history(history, vgae, torch.device("cpu"))

        self.assertFalse(torch.allclose(before[(history.cache_id, 1)][0], after[(history.cache_id, 1)][0]))
        torch.testing.assert_close(online[1], after[(history.cache_id, 1)][1])
        torch.testing.assert_close(vgae._graph_states["live"], live_state)

    def test_temporal_state_advances_once_per_observation_and_resets(self):
        cfg = Config()
        cfg.vgae.temporal = True
        vgae = MNVGAE(cfg).eval()
        x = torch.randn(3, cfg.vgae.d_in)
        edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]], dtype=torch.long)

        _, first, _, _ = vgae(
            x, edge_index, graph_id="topology", observation_id=(1, 0.0)
        )
        stored_first = vgae._graph_states["topology"].clone()
        _, repeated, _, _ = vgae(
            x, edge_index, graph_id="topology", observation_id=(1, 0.0)
        )
        torch.testing.assert_close(first, repeated)
        torch.testing.assert_close(stored_first, vgae._graph_states["topology"])
        vgae(
            x + 1.0, edge_index, graph_id="topology", observation_id=(2, 1.0)
        )
        self.assertFalse(torch.equal(stored_first, vgae._graph_states["topology"]))

        vgae.reset_temporal_state()
        self.assertEqual(vgae._graph_states, {})
        self.assertEqual(vgae._graph_observation_keys, {})
        self.assertEqual(vgae._graph_previous_states, {})

    def test_hl_and_ll_replay_samples_refresh_latents_before_q_updates(self):
        cfg = Config()
        cfg.qnet.batch_size = 2
        cfg.qnet.hl_buffer_size = 20
        cfg.qnet.ll_buffer_size = 20
        cfg.train.seed = 13
        device = torch.device("cpu")
        history = ReplayObservationHistory("small")
        history.add(
            (0, 0.0),
            torch.zeros(2, cfg.vgae.d_in),
            torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
        )
        context = (history, 0)
        node_embeddings = torch.arange(
            2 * cfg.d_node_repr, dtype=torch.float32
        ).reshape(2, cfg.d_node_repr)
        global_embedding = torch.ones(cfg.d_global)
        scalars = torch.zeros(cfg.qnet.d_sfc)
        refreshed_inputs = []

        def refresh_fn(contexts):
            refreshed_inputs.extend(contexts)
            return {
                (history.cache_id, 0): (node_embeddings, global_embedding)
            }

        hl = HLAgent(cfg, device)
        state_ref = {
            "graph": context, "source": 0, "dest": 1, "scalars": scalars
        }
        next_ref = {"graph": context, "candidates": []}
        for _ in range(2):
            hl.store_transition(
                torch.zeros(cfg.d_global),
                torch.zeros(cfg.d_sfc_full),
                torch.tensor([0.5, 0.5]),
                0,
                np.zeros(2, dtype=np.float32),
                torch.zeros(cfg.d_global),
                None,
                torch.tensor([0.5, 0.5]),
                1.0,
                state_ref=state_ref,
                next_state_ref=next_ref,
            )
        observed_hl = {}
        original_hl_forward = hl.q_net.forward

        def capture_hl(z_global, sfc_features, preference):
            observed_hl["sfc"] = sfc_features.detach().clone()
            return original_hl_forward(z_global, sfc_features, preference)

        with patch.object(hl.q_net, "forward", side_effect=capture_hl):
            self.assertIsNotNone(hl.train_step(refresh_fn=refresh_fn))
        torch.testing.assert_close(
            observed_hl["sfc"][0],
            torch.cat((node_embeddings[0], node_embeddings[1], scalars)),
        )

        ll = LLAgent(cfg, device)
        ll_state = (
            torch.zeros(cfg.d_global),
            torch.zeros(cfg.d_node_repr),
            torch.zeros(cfg.d_node_repr),
            torch.zeros(cfg.qnet.d_vnf),
            torch.zeros(cfg.d_sfc_full),
            torch.tensor([0.5, 0.5]),
        )
        ll_ref = {
            "graph": context,
            "source": 0,
            "candidate": 1,
            "sfc_source": 0,
            "sfc_dest": 1,
            "scalars": scalars,
        }
        for _ in range(2):
            ll.store_transition(
                ll_state, None, np.zeros(2, dtype=np.float32), 1.0,
                state_ref=ll_ref,
            )
        observed_ll = {}
        original_ll_forward = ll.q_net.forward

        def capture_ll(z_global, z_prev, z_candidate, vnf, sfc, preference):
            observed_ll["nodes"] = (z_prev.detach().clone(), z_candidate.detach().clone())
            observed_ll["sfc"] = sfc.detach().clone()
            return original_ll_forward(
                z_global, z_prev, z_candidate, vnf, sfc, preference
            )

        with patch.object(ll.q_net, "forward", side_effect=capture_ll):
            self.assertIsNotNone(ll.train_step(refresh_fn=refresh_fn))
        torch.testing.assert_close(observed_ll["nodes"][0][0], node_embeddings[0])
        torch.testing.assert_close(observed_ll["nodes"][1][0], node_embeddings[1])
        torch.testing.assert_close(
            observed_ll["sfc"][0],
            torch.cat((node_embeddings[0], node_embeddings[1], scalars)),
        )
        self.assertTrue(refreshed_inputs)


class TestTemporalPathLoadAndRelease(unittest.TestCase):
    def test_path_load_uses_each_hops_traversal_interval(self):
        graph = nx.Graph()
        graph.add_edge(
            0, 1, bw_total=10.0, delay=1.0,
            _bw_times=[0.0, 0.5], _bw_values=[10.0, 4.0],
        )
        graph.add_edge(
            1, 2, bw_total=10.0, delay=1.0,
            _bw_times=[0.0, 1.0], _bw_values=[10.0, 2.0],
        )
        cost, delay = compute_path_cost_delay(graph, [0, 1, 2], t=0.0)
        self.assertAlmostEqual(cost, 1.4)
        self.assertAlmostEqual(delay, 2.0)
        self.assertIsNone(custom_dijkstra(graph, 0, 2, req_bw=3.0, lambda_penalty=0.0))
        self.assertEqual(
            custom_dijkstra(graph, 0, 2, req_bw=2.0, lambda_penalty=0.0),
            [0, 1, 2],
        )

    def test_episode_drain_finishes_release_events_without_new_arrivals(self):
        cfg = Config()
        env = NFVEnvironment(cfg)
        env.reset(_small_graph(), [])
        request = _request(deadline=10)
        env.allocate(1, [0, 1], 5.0, 2.0, t_start=0.0, t_end=3.0)
        env.commit_sfc(
            request,
            [(1, [0, 1], 5.0, 2.0, 0.0, 0.0, 0.0, 3.0)],
        )
        self.assertEqual(env.get_edge_bw_free(0, 1, 0.5), 8.0)
        self.assertTrue(env._op_heap)
        arrival = Mock()
        env._arrive_sfcs_random = arrival

        env.drain_pending_operations()

        self.assertEqual(env.t, 3.0)
        self.assertEqual(env._op_heap, [])
        self.assertEqual(env.active_embeddings, [])
        self.assertEqual(env.get_edge_bw_free(0, 1, env.t), 10.0)
        self.assertEqual(env.get_node_cpu_free(1, env.t), 100.0)
        arrival.assert_not_called()

    def test_run_episode_drains_release_events_before_return(self):
        cfg = Config()
        env = NFVEnvironment(cfg)
        env.reset(_small_graph(), [])
        request = _request(deadline=10)
        env.allocate(1, [0, 1], 5.0, 2.0, t_start=0.0, t_end=5.0)
        env.commit_sfc(
            request,
            [(1, [0, 1], 5.0, 2.0, 0.0, 0.0, 0.0, 5.0)],
        )
        vgae = MNVGAE(cfg)
        hl = HLAgent(cfg, torch.device("cpu"))
        ll = LLAgent(cfg, torch.device("cpu"))
        progress_events = []
        stats = run_episode(
            env,
            vgae,
            hl,
            ll,
            None,
            ParetoScalarizer(cfg),
            cfg,
            torch.device("cpu"),
            train=False,
            cost_reference_bounds=(0.0, 1.0),
            progress_callback=progress_events.append,
        )

        self.assertEqual(stats["accepted"], 1)
        self.assertTrue(progress_events)
        self.assertEqual(progress_events[-1]["accepted"], 1)
        self.assertEqual(progress_events[-1]["rejected"], 0)
        self.assertEqual(env.t, 5.0)
        self.assertEqual(env._op_heap, [])
        self.assertEqual(env.active_embeddings, [])
        self.assertEqual(env.get_node_cpu_free(1, env.t), 100.0)

    def test_random_admission_stops_at_episode_horizon(self):
        cfg = Config()
        cfg.network.num_nodes = 4
        cfg.network.function_node_ratio = 0.5
        cfg.sfc.arrival_interval = 1
        cfg.train.episode_horizon = 1
        env = NFVEnvironment(cfg, seed=4)
        env.reset()
        arrival = Mock()
        env._arrive_sfcs_random = arrival
        self.assertTrue(env.step_time())
        arrival.assert_not_called()


class TestHypervolumeAndSplitMetadata(unittest.TestCase):
    @staticmethod
    def _row(episode, weight, *, status="completed", acc=0.5):
        row = {
            "scenario_id": "scenario",
            "episode_id": episode,
            "w_accept": weight,
            "expected_scan_points": 2,
            "scan_status": status,
        }
        if status == "completed":
            row.update({
                "acc_ratio": acc,
                "normalized_cost": 0.5,
                "cost_reference_min": 0.0,
                "cost_reference_max": 10.0,
            })
        return row

    def test_hv_reports_partial_failed_and_paired_complete_episodes(self):
        current = [
            self._row("complete", 0.0, acc=0.8),
            self._row("complete", 1.0, acc=0.5),
            self._row("empty", 0.0, status="empty"),
            self._row("empty", 1.0, status="empty"),
            self._row("partial", 0.0, acc=0.4),
            self._row("partial", 1.0, status="failed"),
            self._row("failed", 0.0, status="failed"),
            self._row("failed", 1.0, status="failed"),
        ]
        baseline = [
            self._row("complete", 0.0, acc=0.7),
            self._row("complete", 1.0, acc=0.6),
            self._row("empty", 0.0, status="empty"),
            self._row("empty", 1.0, status="empty"),
            self._row("partial", 0.0, status="failed"),
            self._row("partial", 1.0, status="failed"),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            current_path = Path(tmpdir) / "current.json"
            baseline_path = Path(tmpdir) / "baseline.json"
            out_path = Path(tmpdir) / "metrics.json"
            current_path.write_text(json.dumps(current), encoding="utf-8")
            baseline_path.write_text(json.dumps(baseline), encoding="utf-8")
            metrics = compute_hv(
                str(current_path), str(out_path), baseline_json=str(baseline_path)
            )

        self.assertEqual(metrics["valid_episode_count"], 1)
        self.assertEqual(metrics["empty_episode_count"], 1)
        self.assertEqual(metrics["partial_episode_count"], 1)
        self.assertEqual(metrics["failed_episode_count"], 1)
        self.assertEqual(metrics["included_episode_count"], 2)
        self.assertEqual(metrics["excluded_episode_count"], 2)
        self.assertEqual(metrics["paired_episode_count"], 2)
        self.assertTrue(metrics["paired_completeness_verified"])
        per_episode = {item["episode_id"]: item for item in metrics["per_episode"]}
        self.assertEqual(per_episode["partial"]["completion_status"], "partial")
        self.assertEqual(per_episode["failed"]["completion_status"], "failed")

    def test_unverified_legacy_scan_is_excluded_from_hv_and_front(self):
        import json

        with tempfile.TemporaryDirectory() as tmpdir:
            scan_path = Path(tmpdir) / "legacy.json"
            out_path = Path(tmpdir) / "metrics.json"
            rows = [self._row("legacy", 0.0, acc=0.8)]
            rows[0].pop("expected_scan_points")
            scan_path.write_text(json.dumps(rows), encoding="utf-8")

            metrics = compute_hv(str(scan_path), str(out_path))

        episode = metrics["per_episode"][0]
        self.assertEqual(episode["completion_status"], "unverified")
        self.assertFalse(episode["completeness_verified"])
        self.assertIsNone(episode["hypervolume"])
        self.assertEqual(metrics["hypervolume"], 0.0)
        self.assertEqual(metrics["valid_episode_count"], 1)
        self.assertEqual(metrics["included_episode_count"], 0)
        self.assertEqual(metrics["excluded_episode_count"], 1)
        self.assertEqual(metrics["unverified_legacy_episode_count"], 1)
        self.assertEqual(metrics["aggregation_coverage"], 0.0)
        self.assertTrue(metrics["empty_front"])
        self.assertEqual(metrics["pareto_front"], [])

    def test_split_manifest_detects_episode_id_alias_and_enforces_test_root(self):
        cfg = Config()
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            train = root / "train" / "nsf" / "uniform" / "easy" / "episode_0001.json"
            val = root / "validation" / "nsf" / "uniform" / "easy" / "episode_0002.json"
            test = root / "test" / "nsf" / "uniform" / "easy" / "episode_0003.json"
            for path in (train, val, test):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(path.name, encoding="utf-8")

            manifests = validate_disjoint_splits(
                [str(train)], [str(val)], [str(test)]
            )
            metadata = build_checkpoint_metadata(cfg, manifests, str(test.parents[3]))
            validate_checkpoint_compatibility(metadata, cfg)
            validate_evaluation_split([str(test)], metadata)
            with self.assertRaisesRegex(ValueError, "overlap"):
                validate_disjoint_splits(
                    [str(train)],
                    [],
                    [str(root / "copied" / "nsf" / "uniform" / "easy" / train.name)],
                )
            outside = root / "external" / "episode.json"
            outside.parent.mkdir()
            outside.write_text("external", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "outside"):
                validate_evaluation_split([str(outside)], metadata)
            duplicate = (
                root / "test" / "conus" / "uniform" / "easy" / "episode_0004.json"
            )
            duplicate.parent.mkdir(parents=True)
            duplicate.write_text(train.read_text(encoding="utf-8"), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "overlap training or validation"):
                validate_evaluation_split([str(duplicate)], metadata)
            cfg.reward.theta += 0.1
            with self.assertRaisesRegex(ValueError, "reward"):
                validate_checkpoint_compatibility(metadata, cfg)
            with self.assertRaisesRegex(ValueError, "legacy"):
                validate_checkpoint_compatibility(None, Config())

