import copy
import csv
import inspect
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from agents import HLAgent, LLAgent
from config import Config, ParetoConfig
from data import parse_episode
from data.generate_episodes import _GenManager
from env import NFVEnvironment
from models import MNVGAE
from scripts.evaluate import _load_checkpoint, _restore_preference_for_test_run
from scripts.run_experiments import (
    enumerate_36_scenarios,
    resolve_scenario_path,
    run_full_36_evaluation,
    run_single_scenario_study,
)
from scripts.train import run_episode, set_seeds
from scripts.train import _validate_disjoint_episode_paths
from utils import AdaptivePreferenceController, ParetoScalarizer, normalize_cost
from utils.deploy_cost import cost_reference_bounds_for_paths
from utils.experiment_metadata import build_checkpoint_metadata, validate_disjoint_splits


SAMPLE_EPISODE = os.path.join(_ROOT, "data", "testcase", "nsf_centers_easy.json")


class TestCostNormalization(unittest.TestCase):
    def test_normalization_boundaries_monotonicity_and_clipping(self):
        bounds = (10.0, 30.0)
        self.assertEqual(normalize_cost(10.0, *bounds), 0.0)
        self.assertEqual(normalize_cost(30.0, *bounds), 1.0)
        self.assertEqual(normalize_cost(0.0, *bounds), 0.0)
        self.assertEqual(normalize_cost(40.0, *bounds), 1.0)
        values = [normalize_cost(cost, *bounds) for cost in (10.0, 15.0, 20.0, 30.0)]
        self.assertEqual(values, sorted(values))
        self.assertEqual(normalize_cost(12.0, 4.0, 4.0), 0.0)

    def test_scenario_references_are_shared_across_test_files_and_methods(self):
        class FakeEnv:
            def __init__(self, _cfg):
                pass

            def reset(self, *_args, **_kwargs):
                pass

            def estimate_sfc_max_cost(self, request):
                return request["max_cost"]

        with tempfile.TemporaryDirectory() as tmpdir:
            scenario = Path(tmpdir) / "data" / "test" / "topology" / "distribution" / "difficulty"
            scenario.mkdir(parents=True)
            paths = [scenario / "episode_0000.json", scenario / "episode_0001.json"]
            for path in paths:
                path.touch()

            def parse(path):
                request = {"max_cost": 10.0 if path.endswith("0000.json") else 20.0}
                return None, [request], None, "topology"

            with patch("data.parse_episode", side_effect=parse), patch("env.NFVEnvironment", FakeEnv):
                references = cost_reference_bounds_for_paths([str(paths[0])], Config())

            expected = (0.0, 20.0)
            self.assertEqual(references[str(paths[0].resolve())], expected)
            references_for_methods = {
                method: references[str(paths[0].resolve())]
                for method in ("method_a", "method_b")
            }
            self.assertEqual(references_for_methods["method_a"], references_for_methods["method_b"])
            self.assertEqual(normalize_cost(15.0, *references_for_methods["method_a"]), 0.75)


class TestAdaptivePreferenceController(unittest.TestCase):
    def test_adaptive_relative_regret_direction_and_warmup(self):
        cfg = ParetoConfig(
            controller_mode="adaptive",
            adaptive_window_n=3,
            adaptive_warmup=1,
            ema_alpha=1.0,
            kappa=0.0,
            eta=1.0,
        )
        ctrl = AdaptivePreferenceController(cfg)
        ctrl.set_cost_reference_bounds(0.0, 500.0)
        ctrl.set_cost_reference_bounds(0.0, 500.0)
        ctrl.update(ar=0.8, accepted=8, total_cost=800.0, cost_per_accepted=100.0)
        self.assertEqual(ctrl.history[-1].reason, "adaptive_warmup")

        cost_poor = AdaptivePreferenceController(cfg)
        cost_poor.set_cost_reference_bounds(0.0, 500.0)
        for ar, cpa in [(0.9, 100.0), (0.9, 500.0), (0.9, 300.0)]:
            cost_poor.update(ar=ar, accepted=8, total_cost=8 * cpa, cost_per_accepted=cpa)
        self.assertLess(cost_poor.w_acc, 0.5)
        self.assertEqual(cost_poor.history[-1].status, "updated")
        self.assertNotEqual(cost_poor.history[-1].delta_w_acc, 0.0)

        acc_poor = AdaptivePreferenceController(cfg)
        acc_poor.set_cost_reference_bounds(0.0, 500.0)
        for ar, cpa in [(0.2, 50.0), (0.9, 100.0), (0.7, 100.0)]:
            acc_poor.update(ar=ar, accepted=8, total_cost=8 * cpa, cost_per_accepted=cpa)
        self.assertGreater(acc_poor.w_acc, 0.5)

    def test_adaptive_nan_zero_accepted_and_reset(self):
        ctrl = AdaptivePreferenceController(ParetoConfig(
            controller_mode="adaptive",
            adaptive_window_n=2,
            adaptive_warmup=0,
        ))
        for ar, accepted, cost in [(float("nan"), 0, float("inf")), (0.5, 0, 0.0)]:
            previous_weights = ctrl.weights
            w = ctrl.update(ar=ar, accepted=accepted, total_cost=cost, cost_per_accepted=None)
            self.assertTrue(all(np.isfinite(v) for v in w))
            self.assertAlmostEqual(w[0] + w[1], 1.0, places=12)
            self.assertEqual(w, previous_weights)
        self.assertEqual(ctrl.history[-1].status, "skipped")
        self.assertEqual(ctrl.history[-1].reason, "insufficient_cost_history")
        self.assertEqual(len(ctrl.cost_history), 0)
        ctrl.reset_state(trace_id="evaluation-file")
        self.assertEqual(ctrl.weights, (0.5, 0.5))
        self.assertEqual(ctrl.step_count, 0)
        self.assertEqual(len(ctrl.ar_history), 0)

    def test_adaptive_checkpoint_roundtrip_keeps_history(self):
        cfg = ParetoConfig(
            controller_mode="adaptive",
            adaptive_window_n=2,
            adaptive_warmup=0,
            ema_alpha=1.0,
            kappa=0.0,
            eta=1.0,
        )
        ctrl = AdaptivePreferenceController(cfg)
        ctrl.set_cost_reference_bounds(0.0, 500.0)
        for ar, cpa in [(0.9, 100.0), (0.9, 500.0)]:
            ctrl.update(ar=ar, accepted=4, total_cost=4 * cpa, cost_per_accepted=cpa)

        resumed = AdaptivePreferenceController(cfg)
        resumed.load_state_dict(ctrl.state_dict())
        self.assertEqual(resumed.weights, ctrl.weights)
        self.assertEqual(resumed.theta, ctrl.theta)
        self.assertEqual(list(resumed.ar_history), list(ctrl.ar_history))
        self.assertEqual(list(resumed.cost_history), list(ctrl.cost_history))
        self.assertEqual(resumed.cost_reference_min, 0.0)
        self.assertEqual(resumed.cost_reference_max, 500.0)
        self.assertEqual(resumed.step_count, ctrl.step_count)

    def test_scalarizer_legacy_flat_controller_state_roundtrip(self):
        cfg = Config()
        cfg.pareto.controller_mode = "adaptive"
        ctrl = AdaptivePreferenceController(cfg.pareto)
        ctrl.set_weight(0.73)
        ctrl.theta = 0.42

        scalarizer = ParetoScalarizer(cfg, controller=ctrl)
        legacy_state = scalarizer.state_dict()
        legacy_state.pop("controller")
        legacy_state.update({
            "w_acc": 0.73,
            "w_cost": 0.27,
            "theta": 0.42,
            "step_count": 7,
        })

        resumed = ParetoScalarizer(cfg)
        resumed.load_state_dict(legacy_state)
        self.assertAlmostEqual(resumed.w_accept, 0.73)
        self.assertAlmostEqual(resumed.w_cost, 0.27)
        self.assertAlmostEqual(resumed.controller.theta, 0.42)
        self.assertEqual(resumed.controller.step_count, 7)

    def test_legacy_checkpoint_cost_history_migrates_to_fixed_scale(self):
        cfg = ParetoConfig(controller_mode="adaptive", adaptive_window_n=2)
        ctrl = AdaptivePreferenceController(cfg)
        state = ctrl.state_dict()
        state.pop("cost_reference_min")
        state.pop("cost_reference_max")
        state.pop("cost_normalization_version")
        state["cost_history"] = [10.0, 20.0]

        resumed = AdaptivePreferenceController(cfg)
        resumed.load_state_dict(state)
        resumed.set_cost_reference_bounds(0.0, 20.0)

        self.assertEqual(list(resumed.cost_history), [0.5, 1.0])
        self.assertEqual(resumed.cost_normalization_version, 1)

    def test_initial_weight_and_missing_targets_validation(self):
        with self.assertRaises(ValueError):
            AdaptivePreferenceController(ParetoConfig(controller_mode="operational_feedback"))

        cfg = ParetoConfig(
            controller_mode="operational_feedback",
            target_ar=0.85,
            cost_budget=500.0,
            alpha_w=0.1,
            lambda_cost=1.0,
            deadband=0.0,
            s_ar=0.1,
            s_c=100.0,
        )
        ctrl = AdaptivePreferenceController(cfg)
        ctrl.set_cost_reference_bounds(0.0, 500.0)
        self.assertEqual(ctrl.weights, (0.5, 0.5))
        self.assertAlmostEqual(ctrl.w_acc + ctrl.w_cost, 1.0, places=12)

    def test_continuous_bounds_sum_to_one_and_deadband(self):
        cfg = ParetoConfig(
            controller_mode="operational_feedback",
            target_ar=0.85,
            cost_budget=500.0,
            alpha_w=0.073,
            lambda_cost=0.8,
            deadband=0.05,
            s_ar=0.1,
            s_c=100.0,
        )
        ctrl = AdaptivePreferenceController(cfg)
        # Deadband hold when errors are tiny
        w_hold = ctrl.update(ar=0.851, accepted=10, total_cost=5000.0, cost_per_accepted=500.0)
        self.assertEqual(w_hold, (0.5, 0.5))
        self.assertEqual(ctrl.history[-1].direction, "deadband_hold")

        # Continuous non-discrete updates
        for ar, cpa in [(0.40, 200.0), (0.99, 900.0), (0.60, 450.0), (0.10, 100.0), (0.99, 1500.0)]:
            w_acc, w_cost = ctrl.update(ar=ar, accepted=5, total_cost=5 * cpa, cost_per_accepted=cpa)
            self.assertGreaterEqual(w_acc, 0.05)
            self.assertLessEqual(w_acc, 0.95)
            self.assertAlmostEqual(w_acc + w_cost, 1.0, places=12)

        # Ensure weights are not restricted to 11 discrete 0.1 bins
        ctrl2 = AdaptivePreferenceController(cfg)
        w_acc2, _ = ctrl2.update(ar=0.63, accepted=5, total_cost=2000.0, cost_per_accepted=400.0)
        self.assertNotAlmostEqual(round(w_acc2 * 10) / 10, w_acc2, places=6)

    def test_zero_accepted_safe_handling(self):
        cfg = ParetoConfig(
            controller_mode="operational_feedback",
            target_ar=0.85,
            cost_budget=500.0,
            alpha_w=0.05,
            deadband=0.0,
            s_ar=0.1,
            s_c=100.0,
        )
        ctrl = AdaptivePreferenceController(cfg)
        w_acc, w_cost = ctrl.update(ar=0.0, accepted=0, total_cost=0.0, cost_per_accepted=None)
        self.assertGreater(w_acc, 0.5)
        self.assertAlmostEqual(w_acc + w_cost, 1.0, places=12)
        self.assertIsNone(ctrl.history[-1].cost_per_accepted)


class TestChebyshevAndPolicyConditioning(unittest.TestCase):
    def test_chebyshev_scalarization_and_2d_q_outputs(self):
        cfg = Config()
        device = torch.device("cpu")
        hl = HLAgent(cfg, device)
        ll = LLAgent(cfg, device)

        zg = torch.randn(cfg.d_global)
        sf = torch.randn(cfg.d_sfc_full)
        w1 = torch.tensor([0.9, 0.1], dtype=torch.float32)
        w2 = torch.tensor([0.1, 0.9], dtype=torch.float32)

        q_hl_1 = hl.q_net(zg.unsqueeze(0), sf.unsqueeze(0), w1.unsqueeze(0))
        q_hl_2 = hl.q_net(zg.unsqueeze(0), sf.unsqueeze(0), w2.unsqueeze(0))
        self.assertEqual(q_hl_1.shape, (1, 2))
        self.assertFalse(torch.allclose(q_hl_1, q_hl_2))

        zp = torch.randn(cfg.d_node_repr)
        zc = torch.randn(cfg.d_node_repr)
        vf = torch.randn(cfg.qnet.d_vnf)
        q_ll_1 = ll.q_net(zg.unsqueeze(0), zp.unsqueeze(0), zc.unsqueeze(0), vf.unsqueeze(0), sf.unsqueeze(0), w1.unsqueeze(0))
        q_ll_2 = ll.q_net(zg.unsqueeze(0), zp.unsqueeze(0), zc.unsqueeze(0), vf.unsqueeze(0), sf.unsqueeze(0), w2.unsqueeze(0))
        self.assertEqual(q_ll_1.shape, (1, 2))
        self.assertFalse(torch.allclose(q_ll_1, q_ll_2))

        # Changing preference changes Chebyshev action scores
        q_cands = np.array([[0.9, 0.1], [0.2, 0.85]], dtype=np.float64)
        s1 = ParetoScalarizer.scalarize_q(q_cands, np.array([0.9, 0.1]))
        s2 = ParetoScalarizer.scalarize_q(q_cands, np.array([0.1, 0.9]))
        self.assertEqual(int(np.argmax(s1)), 0)
        self.assertEqual(int(np.argmax(s2)), 1)

    def test_chebyshev_normalizes_discounted_q_with_reference_points(self):
        q_cands = np.array([[5.0, 1.0], [1.0, 5.0]], dtype=np.float64)
        accept_scores = ParetoScalarizer.scalarize_q(
            q_cands,
            np.array([0.9, 0.1]),
            utopia=np.array([1.0, 1.0]),
            nadir=np.array([-1.0, -1.0]),
        )
        cost_scores = ParetoScalarizer.scalarize_q(
            q_cands,
            np.array([0.1, 0.9]),
            utopia=np.array([1.0, 1.0]),
            nadir=np.array([-1.0, -1.0]),
        )
        self.assertEqual(int(np.argmax(accept_scores)), 0)
        self.assertEqual(int(np.argmax(cost_scores)), 1)

    def test_no_hypervolume_in_policy_action_selection(self):
        hl_src = inspect.getsource(HLAgent)
        ll_src = inspect.getsource(LLAgent)
        self.assertNotIn("select_by_hypervolume", hl_src)
        self.assertNotIn("select_by_hypervolume", ll_src)
        self.assertNotIn("hv_score_for_action", hl_src)
        self.assertNotIn("hv_score_for_action", ll_src)

    def test_no_pref_ablation_zeros_preference_in_state(self):
        cfg = Config()
        cfg.train.ablation_mode = "HRL-noPref"
        cfg.train.use_preference_in_state = False
        hl = HLAgent(cfg, torch.device("cpu"))
        ll = LLAgent(cfg, torch.device("cpu"))
        w = torch.tensor([0.8, 0.2])
        self.assertTrue(torch.allclose(hl._mask_pref_for_state(w), torch.zeros(2)))
        self.assertTrue(torch.allclose(ll._mask_pref_for_state(w), torch.zeros(2)))

    def test_replay_buffers_keep_each_transition_preference(self):
        cfg = Config()
        hl = HLAgent(cfg, torch.device("cpu"))
        ll = LLAgent(cfg, torch.device("cpu"))
        w1 = torch.tensor([0.5, 0.5])
        w2 = torch.tensor([0.8, 0.2])
        zg = torch.zeros(cfg.d_global)
        sf = torch.zeros(cfg.d_sfc_full)
        hl.buffer.push(zg, sf, w1, 0, np.zeros(2, dtype=np.float32), zg, [sf], w1, 0.0)
        hl.buffer.push(zg, sf, w2, 0, np.zeros(2, dtype=np.float32), zg, [sf], w2, 0.0)
        self.assertTrue(torch.equal(hl.buffer.buf[0][2], w1))
        self.assertTrue(torch.equal(hl.buffer.buf[1][2], w2))
        self.assertTrue(torch.equal(hl.buffer.buf[0][7], w1))
        self.assertTrue(torch.equal(hl.buffer.buf[1][7], w2))

        ll_state_1 = (zg, zg, zg, torch.zeros(cfg.qnet.d_vnf), sf, w1)
        ll_state_2 = (zg, zg, zg, torch.zeros(cfg.qnet.d_vnf), sf, w2)
        ll.buffer.push(ll_state_1, (*ll_state_1[:5], w1), np.zeros(2, dtype=np.float32), 0.0)
        ll.buffer.push(ll_state_2, (*ll_state_2[:5], w2), np.zeros(2, dtype=np.float32), 0.0)
        self.assertTrue(torch.equal(ll.buffer.buf[0][0][5], w1))
        self.assertTrue(torch.equal(ll.buffer.buf[1][0][5], w2))
        self.assertTrue(torch.equal(ll.buffer.buf[0][1][5], w1))
        self.assertTrue(torch.equal(ll.buffer.buf[1][1][5], w2))


class TestEpisodeParetoMetrics(unittest.TestCase):
    def test_hypervolume_is_macro_averaged_per_episode_and_scenario(self):
        import json

        from utils.pareto_metrics import compute_hv

        records = [
            {
                "scenario_id": "scenario-a",
                "episode_id": "episode-1",
                "expected_scan_points": 2,
                "acc_ratio": 0.8,
                "normalized_cost": 0.2,
                "cost_reference_min": 0.0,
                "cost_reference_max": 100.0,
            },
            {
                "scenario_id": "scenario-a",
                "episode_id": "episode-1",
                "expected_scan_points": 2,
                "acc_ratio": 0.2,
                "normalized_cost": 0.8,
                "cost_reference_min": 0.0,
                "cost_reference_max": 100.0,
            },
            {
                "scenario_id": "scenario-a",
                "episode_id": "episode-2",
                "expected_scan_points": 1,
                "acc_ratio": 0.5,
                "normalized_cost": 0.5,
                "cost_reference_min": 0.0,
                "cost_reference_max": 100.0,
            },
            {
                "scenario_id": "scenario-b",
                "episode_id": "episode-1",
                "expected_scan_points": 1,
                "acc_ratio": 0.5,
                "normalized_cost": 0.5,
                "cost_reference_min": 0.0,
                "cost_reference_max": 200.0,
            },
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            scan = Path(tmpdir) / "scan.json"
            out = Path(tmpdir) / "metrics.json"
            scan.write_text(json.dumps(records), encoding="utf-8")

            metrics = compute_hv(str(scan), str(out))
            self.assertAlmostEqual(metrics["hypervolume"], (0.6561 + 0.2601 + 0.2601) / 3.0)
            self.assertEqual(metrics["aggregation"], "macro_average_by_episode")
            self.assertEqual(metrics["episode_count"], 3)
            self.assertEqual(metrics["valid_episode_count"], 3)
            self.assertIsNone(metrics["c_min"])
            self.assertEqual(len(metrics["scenario_summaries"]), 2)
            scenario_a = next(
                item for item in metrics["scenario_summaries"]
                if item["scenario_id"] == "scenario-a"
            )
            self.assertAlmostEqual(scenario_a["hypervolume_macro_average"], (0.6561 + 0.2601) / 2.0)
            self.assertEqual(json.loads(out.read_text(encoding="utf-8"))["episode_count"], 3)

    def test_empty_and_failed_episodes_are_reported_separately(self):
        import json

        from utils.pareto_metrics import compute_hv

        records = [
            {"scenario_id": "scenario", "episode_id": "empty", "scan_status": "empty"},
            {"scenario_id": "scenario", "episode_id": "failed", "scan_status": "failed"},
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            scan = Path(tmpdir) / "scan.json"
            out = Path(tmpdir) / "metrics.json"
            scan.write_text(json.dumps(records), encoding="utf-8")

            metrics = compute_hv(str(scan), str(out))
            self.assertEqual(metrics["empty_episode_count"], 1)
            self.assertEqual(metrics["failed_episode_count"], 1)
            self.assertEqual(metrics["hypervolume"], 0.0)
            self.assertTrue(metrics["empty_front"])

    def test_hypervolume_requires_fixed_cost_normalization_bounds(self):
        import json

        from utils.pareto_metrics import compute_hv

        record = {
            "scenario_id": "scenario",
            "episode_id": "episode",
            "acc_ratio": 0.5,
            "normalized_cost": 0.5,
            "accepted": 1,
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            scan = Path(tmpdir) / "scan.json"
            out = Path(tmpdir) / "metrics.json"
            scan.write_text(json.dumps([record]), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "fixed cost reference bounds"):
                compute_hv(str(scan), str(out))


class TestResourceAndVGAERegressions(unittest.TestCase):
    def test_environment_assigns_topology_id_for_temporal_state(self):
        import networkx as nx

        cfg = Config()
        cfg.vgae.temporal = True
        graph = nx.Graph()
        for node in range(2):
            graph.add_node(
                node,
                cpu_total=100.0,
                cpu_free=100.0,
                ram_total=50.0,
                hdd_total=20.0,
                is_function_node=True,
                proc_delay=1.0,
                cost_cpu=1.0,
                cost_ram=1.0,
                cost_stor=1.0,
            )
        graph.add_edge(0, 1, bw_total=100.0, bw_free=100.0, delay=1.0)
        env = NFVEnvironment(cfg)
        env.reset(graph, [], topology_id=None)
        self.assertIsNotNone(env.topology_id)

        model = MNVGAE(cfg)
        x = torch.zeros((2, cfg.vgae.d_in))
        edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
        with torch.no_grad():
            model(x, edge_index, graph_id=env.topology_id, update_temporal=True)
        self.assertIn(env.topology_id, model._graph_states)

    def test_isolated_node_bandwidth_feature_avoids_division_warning(self):
        import warnings
        import networkx as nx
        from data.loader import get_node_features_from_graph

        graph = nx.Graph()
        for node in range(2):
            graph.add_node(
                node,
                cpu_total=1.0,
                cpu_free=1.0,
                is_function_node=False,
                proc_delay=0.0,
                cost_cpu=0.0,
            )

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            features = get_node_features_from_graph(graph)

        np.testing.assert_array_equal(features[:, 4], np.zeros(2, dtype=np.float32))

    def test_invalid_k_hop_source_is_not_silently_ignored(self):
        import networkx as nx

        cfg = Config()
        agent = LLAgent(cfg, torch.device("cpu"))
        agent.epsilon = 1.0
        graph = nx.Graph()
        with patch("agents.ll_agent.random.random", return_value=0.0):
            with self.assertRaises(nx.NodeNotFound):
                agent.select_node(
                    torch.zeros(cfg.d_global),
                    torch.zeros(cfg.d_node_repr),
                    torch.zeros((1, cfg.d_node_repr)),
                    torch.zeros(cfg.qnet.d_vnf),
                    torch.zeros(cfg.d_sfc_full),
                    np.array([True]),
                    torch.tensor([0.5, 0.5]),
                    current_source=99,
                    G=graph,
                    k_hop=1,
                )

    def test_expired_queue_item_is_counted_once(self):
        for arrival_hook in ("_purge_expired_queue", "_flush_arrivals", "_flush_arrivals_initial"):
            with self.subTest(arrival_hook=arrival_hook):
                env = NFVEnvironment(Config())
                env.t = 5.0
                expired = type("ExpiredRequest", (), {
                    "deadline": 5.0,
                    "arrival_time": 0.0,
                })()
                if arrival_hook == "_purge_expired_queue":
                    env.queue = [expired]
                else:
                    env._all_requests = [expired]
                    env._req_cursor = 0
                getattr(env, arrival_hook)()
                getattr(env, arrival_hook)()

                self.assertEqual(env.expired, 1)
                self.assertEqual(env.rejected, 1)
                self.assertEqual(env.total_attempted, 1)
                self.assertEqual(env.queue, [])

    def test_ll_mask_tracks_allocation_end_and_release(self):
        cfg = Config()
        G = __import__("networkx").Graph()
        G.add_node(
            0,
            cpu_total=100.0,
            ram_total=50.0,
            hdd_total=20.0,
            is_function_node=True,
            cost_cpu=1.0,
            cost_ram=1.0,
            cost_stor=1.0,
        )
        env = NFVEnvironment(cfg)
        env.reset(G, [])

        env.allocate(0, [0], 50.0, 0.0, t_start=0.0, t_end=5.0)
        self.assertFalse(env.build_ll_mask(60.0, t=0.0)[0])
        self.assertTrue(env.build_ll_mask(60.0, t=5.0)[0])

        env._rollback_resources([(0, [0], 50.0, 0.0, 0.0, 0.0, 0.0, 5.0)])
        self.assertTrue(env.build_ll_mask(60.0, t=0.0)[0])
        env.allocate(0, [0], 50.0, 0.0, t_start=5.0, t_end=10.0)
        self.assertTrue(env.build_ll_mask(60.0, t=0.0)[0])
        self.assertFalse(env.build_ll_mask(60.0, t=5.0)[0])

    def test_resource_timeline_reserves_and_rolls_back_atomically(self):
        cfg = Config()
        G = __import__("networkx").Graph()
        G.add_node(
            0,
            cpu_total=100.0,
            ram_total=50.0,
            hdd_total=20.0,
            is_function_node=True,
            proc_delay=1.0,
            cost_cpu=1.0,
            cost_ram=1.0,
            cost_stor=1.0,
        )
        G.add_node(
            1,
            cpu_total=100.0,
            ram_total=50.0,
            hdd_total=20.0,
            is_function_node=True,
            proc_delay=1.0,
            cost_cpu=1.0,
            cost_ram=1.0,
            cost_stor=1.0,
        )
        G.add_edge(0, 1, bw_total=100.0, delay=1.0)

        env = NFVEnvironment(cfg)
        env.reset(G, [])
        env.allocate(0, [0, 1], 10.0, 20.0, ram_req=5.0, hdd_req=2.0, t_start=0.0, t_end=10.0)
        self.assertAlmostEqual(env.get_node_cpu_free(0, 5.0), 90.0)
        self.assertAlmostEqual(env.get_node_ram_free(0, 5.0), 45.0)
        self.assertAlmostEqual(env.get_node_hdd_free(0, 5.0), 18.0)
        self.assertAlmostEqual(env.get_edge_bw_free(0, 1, 0.5), 80.0)
        self.assertAlmostEqual(env.get_edge_bw_free(0, 1, 1.0), 100.0)
        self.assertAlmostEqual(env.get_node_cpu_free(0, 10.0), 100.0)

        env._rollback_resources([(0, [0, 1], 10.0, 20.0, 5.0, 2.0, 0.0, 10.0)])
        self.assertAlmostEqual(env.get_node_cpu_free(0, 5.0), 100.0)
        self.assertAlmostEqual(env.get_node_ram_free(0, 5.0), 50.0)
        self.assertAlmostEqual(env.get_node_hdd_free(0, 5.0), 20.0)
        self.assertAlmostEqual(env.get_edge_bw_free(0, 1, 5.0), 100.0)

    def test_resource_timeline_coalesces_released_reservations(self):
        cfg = Config()
        G = __import__("networkx").Graph()
        G.add_node(
            0,
            cpu_total=100.0,
            ram_total=50.0,
            hdd_total=20.0,
            is_function_node=True,
            cost_cpu=1.0,
            cost_ram=1.0,
            cost_stor=1.0,
        )
        env = NFVEnvironment(cfg)
        env.reset(G, [])

        for index in range(100):
            start = float(index * 2)
            end = start + 1.0
            allocation = (0, [0], 10.0, 0.0, 0.0, 0.0, start, end)
            env.allocate(0, [0], 10.0, 0.0, t_start=start, t_end=end)
            env._rollback_resources([allocation])

        self.assertEqual(env.G.nodes[0]["_cpu_times"], [0.0])
        self.assertEqual(env.G.nodes[0]["_cpu_values"], [100.0])

    def test_reservations_follow_each_link_and_host_occupation_interval(self):
        G = __import__("networkx").Graph()
        for node in range(3):
            G.add_node(
                node,
                cpu_total=100.0,
                ram_total=50.0,
                hdd_total=20.0,
                is_function_node=True,
                proc_delay=1.0,
                cost_cpu=1.0,
                cost_ram=1.0,
                cost_stor=1.0,
            )
        G.add_edge(0, 1, bw_total=100.0, delay=2.0)
        G.add_edge(1, 2, bw_total=100.0, delay=3.0)
        env = NFVEnvironment(Config())
        env.reset(G, [])

        allocation = (2, [0, 1, 2], 40.0, 30.0, 5.0, 2.0, 10.0, 20.0)
        env.allocate(2, [0, 1, 2], 40.0, 30.0, 5.0, 2.0, t_start=10.0, t_end=20.0)
        self.assertAlmostEqual(env.get_edge_bw_free(0, 1, 11.0), 70.0)
        self.assertAlmostEqual(env.get_edge_bw_free(0, 1, 12.0), 100.0)
        self.assertAlmostEqual(env.get_edge_bw_free(1, 2, 12.0), 70.0)
        self.assertAlmostEqual(env.get_edge_bw_free(1, 2, 15.0), 100.0)
        self.assertAlmostEqual(env.get_node_cpu_free(2, 14.0), 100.0)
        self.assertAlmostEqual(env.get_node_cpu_free(2, 15.0), 60.0)
        self.assertAlmostEqual(env.get_node_cpu_free(2, 20.0), 100.0)

        env._rollback_resources([allocation])
        self.assertAlmostEqual(env.get_edge_bw_free(0, 1, 11.0), 100.0)
        self.assertAlmostEqual(env.get_edge_bw_free(1, 2, 12.0), 100.0)
        self.assertAlmostEqual(env.get_node_cpu_free(2, 15.0), 100.0)

    def test_route_arrival_uses_the_same_float_accumulation_as_allocation(self):
        delays = [
            5.598136794550866,
            3.537913301654494,
            3.1619670020539674,
            6.404234019016667,
            2.0447775031163955,
        ]
        start = 683.9839319154413
        path = list(range(len(delays) + 1))
        graph = __import__("networkx").Graph()
        for node in path:
            graph.add_node(
                node,
                cpu_total=100.0,
                ram_total=50.0,
                hdd_total=20.0,
                is_function_node=True,
                cost_cpu=1.0,
                cost_ram=1.0,
                cost_stor=1.0,
            )
        for u, v, delay in zip(path, path[1:], delays):
            graph.add_edge(u, v, bw_total=10.0, delay=delay)

        env = NFVEnvironment(Config())
        env.reset(graph, [])
        arrival = env.route_arrival_time(path, start)
        end_from_sum = start + sum(delays)

        self.assertLess(end_from_sum, arrival)
        env.allocate(path[-1], path, 0.0, 1.0, t_start=start, t_end=arrival)

    def test_zero_duration_local_route_is_a_valid_empty_reservation(self):
        G = __import__("networkx").Graph()
        G.add_node(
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
        env = NFVEnvironment(Config())
        env.reset(G, [])

        env.allocate(0, [0], 0.0, 0.0, t_start=2.0, t_end=2.0)
        self.assertAlmostEqual(env.get_node_cpu_free(0, 2.0), 100.0)

    def test_dijkstra_avoids_link_busy_during_its_traversal_window(self):
        from utils.dijkstra import custom_dijkstra

        G = __import__("networkx").Graph()
        for node in range(4):
            G.add_node(
                node,
                cpu_total=100.0,
                ram_total=50.0,
                hdd_total=20.0,
                is_function_node=True,
                proc_delay=1.0,
                cost_cpu=1.0,
                cost_ram=1.0,
                cost_stor=1.0,
            )
        G.add_edge(0, 1, bw_total=100.0, delay=1.0)
        G.add_edge(1, 2, bw_total=100.0, delay=2.0)
        G.add_edge(0, 3, bw_total=100.0, delay=2.0)
        G.add_edge(3, 2, bw_total=100.0, delay=2.0)
        env = NFVEnvironment(Config())
        env.reset(G, [])
        env.allocate(1, [1, 2], 0.0, 60.0, t_start=1.0, t_end=3.0)

        self.assertEqual(
            custom_dijkstra(env.G, 0, 2, 50.0, lambda_penalty=0.0, t=0.0),
            [0, 3, 2],
        )

    def test_generator_reserves_links_and_hosts_at_their_arrival_times(self):
        from collections import defaultdict

        G = __import__("networkx").Graph()
        G.add_node(0, bw_free=100.0)
        G.add_node(
            1,
            bw_free=100.0,
            cpu_free=100.0,
            cpu_total=100.0,
            ram_free=50.0,
            ram_total=50.0,
            hdd_free=20.0,
            hdd_total=20.0,
            proc_delay=3.0,
        )
        G.add_node(2, bw_free=100.0)
        G.add_edge(0, 1, bw_total=100.0, delay=2.0)
        G.add_edge(1, 2, bw_total=100.0, delay=3.0)
        manager = _GenManager(G)
        ftype = {"c_f": 30.0, "r_f": 0.0, "h_f": 0.0}
        manager.deploy({
            "start": 0,
            "br": 20.0,
            "placements": [(1, [0, 1], ftype)],
            "dest_path": [1, 2],
        })

        self.assertAlmostEqual(manager.remaining_bw(0, 1, 0.0, 2.0), 80.0)
        self.assertAlmostEqual(manager.remaining_bw(0, 1, 2.0, 2.0), 100.0)
        self.assertAlmostEqual(manager.remaining_bw(1, 2, 5.0, 8.0), 80.0)
        self.assertFalse(manager.check_deploy_vnf(
            1, {"c_f": 80.0}, defaultdict(list), 2.0, 5.0
        ))
        self.assertTrue(manager.check_deploy_vnf(
            1, {"c_f": 80.0}, defaultdict(list), 5.0, 6.0
        ))

    def test_allocate_rejects_host_and_link_overcommit(self):
        cfg = Config()
        G = __import__("networkx").Graph()
        G.add_node(
            0,
            cpu_total=100.0,
            ram_total=50.0,
            hdd_total=20.0,
            is_function_node=True,
            proc_delay=1.0,
            cost_cpu=1.0,
            cost_ram=1.0,
            cost_stor=1.0,
        )
        G.add_node(
            1,
            cpu_total=100.0,
            ram_total=50.0,
            hdd_total=20.0,
            is_function_node=True,
            proc_delay=1.0,
            cost_cpu=1.0,
            cost_ram=1.0,
            cost_stor=1.0,
        )
        G.add_edge(0, 1, bw_total=100.0, delay=1.0)
        env = NFVEnvironment(cfg)
        env.reset(G, [])

        with self.assertRaises(ValueError):
            env.allocate(0, [0], 101.0, 0.0, t_start=0.0, t_end=1.0)
        with self.assertRaises(ValueError):
            env.allocate(0, [0, 1], 0.0, 101.0, t_start=0.0, t_end=1.0)

    def test_allocate_rejects_overcommit_during_future_reservation(self):
        cfg = Config()
        nx = __import__("networkx")
        G = nx.Graph()
        G.add_node(
            0,
            cpu_total=100.0,
            ram_total=50.0,
            hdd_total=20.0,
            is_function_node=True,
            proc_delay=1.0,
            cost_cpu=1.0,
            cost_ram=1.0,
            cost_stor=1.0,
        )
        G.add_node(
            1,
            cpu_total=100.0,
            ram_total=50.0,
            hdd_total=20.0,
            is_function_node=True,
            proc_delay=1.0,
            cost_cpu=1.0,
            cost_ram=1.0,
            cost_stor=1.0,
        )
        G.add_edge(0, 1, bw_total=100.0, delay=1.0)
        env = NFVEnvironment(cfg)
        env.reset(G, [])

        env.allocate(0, [0, 1], 50.0, 50.0, ram_req=20.0, hdd_req=5.0, t_start=5.0, t_end=10.0)
        with self.assertRaises(ValueError):
            env.allocate(0, [0, 1], 60.0, 0.0, ram_req=30.0, hdd_req=10.0, t_start=4.5, t_end=6.5)

    def test_vgae_reconstruction_samples_true_negative_edges_and_gradients(self):
        from scripts.train import _compute_recon_loss_sampled

        cfg = Config()
        cfg.vgae.d_in = 4
        cfg.vgae.d_hidden = 8
        cfg.vgae.d_latent = 3
        vgae = MNVGAE(cfg)
        vgae.train()
        x = torch.randn(4, cfg.vgae.d_in)
        edge_index = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)
        z, _, mu, logvar = vgae(x, edge_index)
        loss = _compute_recon_loss_sampled(z, edge_index, 4, 2.0, torch.device("cpu"))
        loss = loss + vgae.kl_loss(mu, logvar)
        loss.backward()

        self.assertEqual(z.shape, (4, cfg.vgae.d_latent))
        self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all() for p in vgae.parameters()))

    def test_double_dqn_source_uses_online_action_selection(self):
        hl_src = inspect.getsource(HLAgent)
        ll_src = inspect.getsource(LLAgent)
        self.assertIn("online_cand_np", hl_src)
        self.assertIn("target_net", hl_src)
        self.assertIn("online_cand_np", ll_src)
        self.assertIn("target_net", ll_src)


class TestTrainingWarmStartAndInference(unittest.TestCase):
    def test_ll_transition_uses_mask_before_next_action_allocation(self):
        class VNF:
            ram_req = 0.0
            hdd_req = 0.0

            def __init__(self, cpu_req):
                self.cpu_req = cpu_req

            def delay_at(self, _node):
                return 0.0

        class Request:
            sfc_id = 1
            arrival_time = 0.0
            deadline = 100.0
            source = 0
            dest = 2
            bandwidth = 10.0
            F_k = 2
            vnf_sequence = [VNF(40.0), VNF(70.0)]

            def total_cpu_req(self):
                return sum(v.cpu_req for v in self.vnf_sequence)

            def urgency(self, _t):
                return 0.5

            def to_feature_vector(self, *_args, **_kwargs):
                return np.zeros(6, dtype=np.float32)

        cfg = Config()
        cfg.train.train_interval_sfc = 1000
        graph = __import__("networkx").Graph()
        graph.add_node(0, cpu_total=100.0, ram_total=50.0, hdd_total=20.0)
        graph.add_node(
            1,
            cpu_total=100.0,
            ram_total=50.0,
            hdd_total=20.0,
            is_function_node=True,
            proc_delay=1.0,
            cost_cpu=1.0,
            cost_ram=1.0,
            cost_stor=1.0,
        )
        graph.add_node(2, cpu_total=100.0, ram_total=50.0, hdd_total=20.0)
        graph.add_edge(0, 1, bw_total=100.0, delay=1.0)
        graph.add_edge(1, 2, bw_total=100.0, delay=1.0)
        request = Request()
        env = NFVEnvironment(cfg)
        env._get_obs = lambda: {}
        env.reset(graph, [request], topology_id="test")
        env.compute_embedding_delay = Mock(return_value=4.0)

        z_nodes = torch.zeros((3, cfg.vgae.d_latent))
        z_global = torch.zeros(cfg.d_global)
        enc = (z_nodes, z_global, torch.zeros((3, cfg.vgae.d_in)),
               torch.empty((2, 0), dtype=torch.long),
               torch.zeros_like(z_nodes), torch.zeros_like(z_nodes))
        vgae = Mock()
        hl = Mock()
        ll = Mock()
        hl.select_sfc.side_effect = lambda *args, **kwargs: (0, request) if args[1] else None
        hl_transitions = []
        ll_transitions = []
        hl.store_transition.side_effect = lambda *args, **kwargs: hl_transitions.append(args)
        ll.store_transition.side_effect = lambda *args, **kwargs: ll_transitions.append(args)
        ll.select_node.return_value = 1
        scalarizer = ParetoScalarizer(cfg)
        with patch("scripts.train.encode_graph", return_value=enc), \
             patch("scripts.train.build_sfc_feature", return_value=torch.zeros(2)), \
             patch("scripts.train.build_sfc_feature_cpu", return_value=torch.zeros(2)), \
             patch("scripts.train.build_vnf_feature", return_value=torch.zeros(1)), \
             patch("scripts.train.build_vnf_feature_cpu", return_value=torch.zeros(1)), \
             patch("scripts.train.custom_dijkstra", side_effect=lambda _g, src, dst, *_a, **_kw: [src] if src == dst else [src, dst]), \
             patch("scripts.train.compute_path_cost_delay", return_value=(0.0, 1.0)), \
             patch("scripts.train.total_deploy_cost", return_value=1.0):
            run_episode(
                env, vgae, hl, ll, None, scalarizer, cfg, torch.device("cpu"),
                train=True, cost_reference_bounds=(0.0, 1.0),
            )

        self.assertEqual(len(ll_transitions), 2)
        next_mask = ll_transitions[0][1][5]
        self.assertTrue(next_mask[1])
        self.assertFalse(ll_transitions[0][3])

    def test_hl_transition_distinguishes_temporary_empty_queue_from_terminal(self):
        class Request:
            def __init__(self, request_id, arrival_time):
                self.sfc_id = request_id
                self.arrival_time = arrival_time
                self.deadline = 10.0
                self.source = 0
                self.dest = 0
                self.bandwidth = 0.0
                self.F_k = 1
                self.vnf_sequence = [type("VNF", (), {
                    "cpu_req": 1.0,
                    "ram_req": 0.0,
                    "hdd_req": 0.0,
                })()]

            def total_cpu_req(self):
                return 1.0

            def is_expired(self, t):
                return self.deadline <= t

            def to_feature_vector(self, *_args, **_kwargs):
                return np.zeros(6, dtype=np.float32)

        for request_count, expected_terminal in ((2, 0.0), (1, 1.0)):
            with self.subTest(request_count=request_count):
                cfg = Config()
                cfg.train.train_interval_sfc = 1000
                graph = __import__("networkx").Graph()
                graph.add_node(
                    0,
                    cpu_total=100.0,
                    ram_total=50.0,
                    hdd_total=20.0,
                    is_function_node=True,
                    cost_cpu=1.0,
                    cost_ram=1.0,
                    cost_stor=1.0,
                )
                requests = [Request(i, float(i)) for i in range(request_count)]
                env = NFVEnvironment(cfg)
                env._get_obs = lambda: {}
                env.reset(graph, requests, topology_id="test")
                z_nodes = torch.zeros((1, cfg.vgae.d_latent))
                z_global = torch.zeros(cfg.d_global)
                enc = (z_nodes, z_global, torch.zeros((1, cfg.vgae.d_in)),
                       torch.empty((2, 0), dtype=torch.long),
                       torch.zeros_like(z_nodes), torch.zeros_like(z_nodes))
                vgae = Mock()
                hl = Mock()
                ll = Mock()
                transitions = []

                def select_sfc(*args, **kwargs):
                    return 0, args[1][0]

                hl.select_sfc.side_effect = select_sfc
                hl.store_transition.side_effect = lambda *args, **kwargs: transitions.append(args)
                ll.select_node.return_value = None
                scalarizer = ParetoScalarizer(cfg)
                with patch("scripts.train.encode_graph", return_value=enc), \
                     patch("scripts.train.build_sfc_feature", return_value=torch.zeros(2)), \
                     patch("scripts.train.build_sfc_feature_cpu", return_value=torch.zeros(2)), \
                     patch("scripts.train.build_vnf_feature", return_value=torch.zeros(1)):
                    run_episode(
                        env, vgae, hl, ll, None, scalarizer, cfg, torch.device("cpu"),
                        train=True, cost_reference_bounds=(0.0, 1.0),
                    )

                self.assertEqual(len(transitions), request_count)
                self.assertEqual(transitions[0][8], expected_terminal)
                if request_count == 2:
                    self.assertEqual(len(transitions[0][6]), 1)
                    self.assertEqual(transitions[1][8], 1.0)
                    self.assertEqual(transitions[1][6], [])

    def test_each_evaluation_test_file_restores_checkpoint_preference_state(self):
        cfg = Config()
        scalarizer = ParetoScalarizer(cfg)
        scalarizer.w_accept = 0.8
        scalarizer.controller.set_cost_reference_bounds(0.0, 1000.0)
        scalarizer.controller.update(
            ar=0.2,
            accepted=1,
            total_cost=100.0,
            cost_per_accepted=100.0,
        )
        checkpoint_state = copy.deepcopy(scalarizer.state_dict())
        expected_weights = (scalarizer.w_accept, scalarizer.w_cost)

        self.assertEqual(
            _restore_preference_for_test_run(
                scalarizer, checkpoint_state, "episode_0000.json"
            ),
            expected_weights,
        )
        scalarizer.controller.update(
            ar=0.9, accepted=1, total_cost=900.0, cost_per_accepted=900.0
        )
        self.assertEqual(
            _restore_preference_for_test_run(
                scalarizer, checkpoint_state, "episode_0001.json"
            ),
            expected_weights,
        )
        self.assertEqual(scalarizer.state_dict(), checkpoint_state)

    def test_warm_start_episodes_and_checkpoint_roundtrip(self):
        if not os.path.isfile(SAMPLE_EPISODE):
            self.skipTest(f"Missing sample episode: {SAMPLE_EPISODE}")

        cfg = Config()
        cfg.pareto.controller_mode = "adaptive"
        cfg.pareto.adaptive_window_n = 2
        cfg.pareto.adaptive_warmup = 0

        device = torch.device("cpu")
        set_seeds(42)
        ctrl = AdaptivePreferenceController(cfg.pareto, seed=42)
        scalarizer = ParetoScalarizer(cfg, controller=ctrl)
        env = NFVEnvironment(cfg)
        vgae = MNVGAE(cfg).to(device)
        hl_agent = HLAgent(cfg, device, scalarizer=scalarizer)
        ll_agent = LLAgent(cfg, device, scalarizer=scalarizer)
        vgae_opt = torch.optim.Adam(vgae.parameters(), lr=cfg.vgae.lr)

        G, reqs, _, topo_id = parse_episode(SAMPLE_EPISODE)
        short_reqs = reqs[:25]

        env.reset(G, short_reqs, topology_id=topo_id)
        warmup_stats = run_episode(
            env, vgae, hl_agent, ll_agent, vgae_opt, scalarizer, cfg, device,
            train=True, preference_updates_enabled=False,
        )
        self.assertFalse(warmup_stats["preference_update"]["called"])
        self.assertEqual(warmup_stats["preference_update"]["reason"], "training_warmup")
        self.assertEqual(ctrl.step_count, 0)

        # Episode 1 starts at (0.5, 0.5)
        env.reset(G, short_reqs, topology_id=topo_id)
        st1 = run_episode(env, vgae, hl_agent, ll_agent, vgae_opt, scalarizer, cfg, device, train=True)
        self.assertEqual((st1["w_accept"], st1["w_cost"]), (0.5, 0.5))
        self.assertTrue(st1["preference_update"]["called"])
        self.assertEqual(st1["preference_update"]["reason"], "insufficient_ar_history")
        hl_ep1_size = len(hl_agent.buffer)
        ll_ep1_size = len(ll_agent.buffer)
        self.assertTrue(all(torch.equal(t[2], torch.tensor([0.5, 0.5])) for t in hl_agent.buffer.buf))
        self.assertTrue(all(torch.equal(t[0][5], torch.tensor([0.5, 0.5])) for t in ll_agent.buffer.buf))

        # Episode 2 warm-starts from Episode 1's post-update weight
        env.reset(G, short_reqs, topology_id=topo_id)
        st2 = run_episode(env, vgae, hl_agent, ll_agent, vgae_opt, scalarizer, cfg, device, train=True)
        self.assertTrue(st2["preference_update"]["called"])
        self.assertNotEqual(st2["preference_update"]["reason"], "insufficient_ar_history")
        self.assertIsNotNone(st2["normalized_cost"])
        self.assertGreater(st2["cost_reference_max"], st2["cost_reference_min"])
        self.assertGreaterEqual(
            st2["preference_update"]["ar_history_size"],
            st2["preference_update"]["required_history_size"],
        )
        self.assertGreaterEqual(
            st2["preference_update"]["cost_history_size"],
            st2["preference_update"]["required_history_size"],
        )
        self.assertAlmostEqual(st2["w_accept"], st1["post_w_accept"], places=12)
        self.assertAlmostEqual(st2["w_cost"], st1["post_w_cost"], places=12)
        self.assertTrue(all(
            torch.equal(t[2], torch.tensor([st2["w_accept"], st2["w_cost"]]))
            and torch.equal(t[7], torch.tensor([st2["w_accept"], st2["w_cost"]]))
            for t in list(hl_agent.buffer.buf)[hl_ep1_size:]
        ))
        self.assertTrue(all(
            torch.equal(t[0][5], torch.tensor([st2["w_accept"], st2["w_cost"]]))
            for t in list(ll_agent.buffer.buf)[ll_ep1_size:]
        ))

        # Episode 3 warm-starts from Episode 2's post-update weight
        env.reset(G, short_reqs, topology_id=topo_id)
        st3 = run_episode(env, vgae, hl_agent, ll_agent, vgae_opt, scalarizer, cfg, device, train=True)
        self.assertAlmostEqual(st3["w_accept"], st2["post_w_accept"], places=12)
        self.assertAlmostEqual(st3["w_cost"], st2["post_w_cost"], places=12)

        # Save final checkpoint with post-update weight
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = os.path.join(tmpdir, "final.pt")
            torch.save(
                {
                    "vgae": vgae.state_dict(),
                    "hl_q": hl_agent.q_net.state_dict(),
                    "ll_q": ll_agent.q_net.state_dict(),
                    "hl_target_q": hl_agent.target_net.state_dict(),
                    "ll_target_q": ll_agent.target_net.state_dict(),
                    "w_accept": float(scalarizer.w_accept),
                    "w_cost": float(scalarizer.w_cost),
                    "scalarizer_state": scalarizer.state_dict(),
                    "experiment_metadata": build_checkpoint_metadata(
                        cfg, validate_disjoint_splits([], [], []), tmpdir
                    ),
                },
                ckpt_path,
            )

            # Normal run mode loads final checkpoint weight and does NOT reset
            _, hl_inf, ll_inf, sc_inf = _load_checkpoint(ckpt_path, cfg, device, reset_weight=False)
            self.assertAlmostEqual(sc_inf.w_accept, st3["post_w_accept"], places=12)
            self.assertAlmostEqual(sc_inf.w_cost, st3["post_w_cost"], places=12)
            self.assertEqual(hl_inf.epsilon, 0.0)
            self.assertEqual(ll_inf.epsilon, 0.0)
            self.assertFalse(any(p.requires_grad for p in hl_inf.q_net.parameters()))
            self.assertFalse(any(p.requires_grad for p in ll_inf.q_net.parameters()))

            eval_state = copy.deepcopy(sc_inf.state_dict())
            env.reset(G, short_reqs, topology_id=topo_id)
            eval_stats = run_episode(
                env, vgae, hl_inf, ll_inf, None, sc_inf, cfg, device,
                train=False,
                fixed_weight=None,
                online_adaptation=True,
                adaptation_window_size=5,
            )
            self.assertEqual(sc_inf.state_dict(), eval_state)
            self.assertEqual(
                eval_stats["post_preference_theta"],
                eval_stats["preference_update"]["theta_after"],
            )

            # Explicit reset_weight=True resets to (0.5, 0.5)
            _, _, _, sc_reset = _load_checkpoint(ckpt_path, cfg, device, reset_weight=True)
            self.assertEqual((sc_reset.w_accept, sc_reset.w_cost), (0.5, 0.5))


class TestExperimentRunner(unittest.TestCase):
    def test_train_and_validation_paths_must_be_disjoint(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            train_path = Path(tmpdir) / "episode.json"
            val_path = Path(tmpdir) / "episode.json"
            with self.assertRaisesRegex(ValueError, "overlap"):
                _validate_disjoint_episode_paths(
                    [str(train_path)], [str(val_path)]
                )
            _validate_disjoint_episode_paths(
                [str(train_path)], [str(Path(tmpdir) / "other.json")]
            )

    def test_environment_seed_argument_is_independent_and_repeatable(self):
        cfg = Config()
        cfg.train.seed = 7
        first = NFVEnvironment(cfg, seed=123)
        repeat = NFVEnvironment(cfg, seed=123)
        other = NFVEnvironment(cfg, seed=456)

        self.assertEqual(first.rng.random(), repeat.rng.random())
        self.assertNotEqual(first.rng.random(), other.rng.random())

    def test_baseline_and_ablation_modes_load_matching_checkpoint_config(self):
        import scripts.run_experiments as experiments

        cfg = Config()
        original_encoder = cfg.vgae.encoder_type
        seen_configs = []
        stats = {
            "accepted": 1,
            "rejected": 0,
            "generated_requests": 1,
            "total_deploy_cost": 2.0,
            "acceptance_ratio": 1.0,
            "normalized_cost": 0.5,
            "cost_reference_min": 0.0,
            "cost_reference_max": 4.0,
            "expired": 0,
            "post_w_accept": 0.5,
            "post_w_cost": 0.5,
            "w_accept": 0.5,
            "w_cost": 0.5,
            "window_logs": [],
        }

        class FakeEnv:
            def __init__(self, _cfg):
                pass

            def reset(self, *_args, **_kwargs):
                pass

        def fake_load(_checkpoint, run_cfg, _device, **_kwargs):
            seen_configs.append((run_cfg.train.ablation_mode, run_cfg.vgae.encoder_type))
            scalarizer = ParetoScalarizer(run_cfg)
            hl, ll = Mock(epsilon=0.0), Mock(epsilon=0.0)
            return Mock(), hl, ll, scalarizer

        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint = Path(tmpdir) / "model.pt"
            checkpoint.touch()
            scenario = Path(tmpdir) / "episode.json"
            scenario.touch()
            bounds = {str(scenario.resolve()): (0.0, 4.0)}
            with patch.object(experiments, "_load_checkpoint", side_effect=fake_load) as loader, \
                 patch.object(experiments, "parse_episode", return_value=(None, [], None, "")), \
                 patch.object(experiments, "cost_reference_bounds_for_paths", return_value=bounds), \
                 patch.object(experiments, "NFVEnvironment", FakeEnv), \
                 patch.object(experiments, "run_episode", return_value=stats):
                for mode in ("Random-Fit", "GreedyFIFO", "HRL-MLP", "HRL-VGAE"):
                    experiments._run_single_method_eval(
                        method_name=mode,
                        ablation_mode=mode,
                        scenario_path=str(scenario),
                        checkpoint=str(checkpoint),
                        cfg=cfg,
                        device=torch.device("cpu"),
                    )

            self.assertEqual(loader.call_count, 4)
            self.assertEqual(
                seen_configs,
                [
                    ("Random-Fit", original_encoder),
                    ("GreedyFIFO", original_encoder),
                    ("HRL-MLP", "mlp"),
                    ("HRL-VGAE", original_encoder),
                ],
            )
            self.assertEqual(cfg.vgae.encoder_type, original_encoder)

    def test_missing_and_incompatible_checkpoints_fail_without_random_fallback(self):
        import scripts.run_experiments as experiments
        from scripts.evaluate import _load_checkpoint

        cfg = Config()
        with tempfile.TemporaryDirectory() as tmpdir:
            scenario = Path(tmpdir) / "episode.json"
            with patch.object(experiments, "_load_checkpoint") as loader:
                with self.assertRaises(FileNotFoundError):
                    experiments._run_single_method_eval(
                        method_name="Fixed-HRL",
                        ablation_mode="HRL-VGAE",
                        scenario_path=str(scenario),
                        checkpoint=str(Path(tmpdir) / "missing.pt"),
                        cfg=cfg,
                        device=torch.device("cpu"),
                    )
                loader.assert_not_called()

            checkpoint = Path(tmpdir) / "incompatible.pt"
            checkpoint.touch()
            with patch.object(experiments, "_load_checkpoint", side_effect=ValueError("incompatible")):
                with patch.object(experiments, "parse_episode") as parse_episode:
                    with self.assertRaisesRegex(ValueError, "incompatible"):
                        experiments._run_single_method_eval(
                            method_name="No-GRU",
                            ablation_mode="HRL-noGRU",
                            scenario_path=str(scenario),
                            checkpoint=str(checkpoint),
                            cfg=cfg,
                            device=torch.device("cpu"),
                        )
                    parse_episode.assert_not_called()

        bad_arch = {"arch_cfg": {"d_in": cfg.vgae.d_in + 1}}
        with patch("scripts.evaluate.torch.load", return_value=bad_arch):
            with self.assertRaisesRegex(ValueError, "Incompatible checkpoint"):
                _load_checkpoint("bad.pt", cfg, torch.device("cpu"))

        temporal_arch = {"arch_cfg": {"temporal": True}}
        with patch("scripts.evaluate.torch.load", return_value=temporal_arch):
            with self.assertRaisesRegex(ValueError, "temporal"):
                _load_checkpoint("temporal.pt", cfg, torch.device("cpu"))

    def test_checkpoint_mapping_separates_and_prefers_ablation_checkpoints(self):
        from experiment_config import resolve_checkpoint, resolve_checkpoint_output

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            with patch("experiment_config.ROOT", root):
                shared = root / "checkpoints" / "nsf_uniform_easy.pt"
                shared.parent.mkdir(parents=True)
                shared.touch()
                checkpoint = root / "checkpoints" / "HRL-MLP" / "nsf_uniform_easy.pt"
                checkpoint.parent.mkdir(parents=True)
                checkpoint.touch()
                config = {"paths": {"checkpoint_dir": "checkpoints"}}
                resolved_variant = resolve_checkpoint(
                    config, "NSF", "Uniform", "Easy", "HRL-MLP"
                )
                resolved_legacy = resolve_checkpoint(
                    config, "NSF", "Uniform", "Easy", "HRL-noGRU"
                )
                output_mlp = resolve_checkpoint_output(
                    config, "NSF", "Uniform", "Easy", "HRL-MLP"
                )
                output_no_gru = resolve_checkpoint_output(
                    config, "NSF", "Uniform", "Easy", "HRL-noGRU"
                )
            self.assertEqual(resolved_variant, str(checkpoint))
            self.assertEqual(resolved_legacy, str(shared))
            self.assertNotEqual(output_mlp, output_no_gru)
            self.assertIn("/HRL-MLP/", output_mlp)
            self.assertIn("/HRL-noGRU/", output_no_gru)

    def test_checkpoint_loading_rejects_ablation_mismatch(self):
        cfg = Config()
        with patch(
            "scripts.evaluate.torch.load",
            return_value={"ablation_mode": "HRL-MLP"},
        ):
            with self.assertRaisesRegex(ValueError, "ablation_mode"):
                _load_checkpoint("mismatched.pt", cfg, torch.device("cpu"))

        from scripts.train import _validate_ckpt_arch

        with self.assertRaisesRegex(ValueError, "ablation_mode"):
            _validate_ckpt_arch(
                {"ablation_mode": "HRL-MLP"},
                cfg,
                require_ablation_match=True,
            )

    def test_checkpoint_roundtrip_preserves_matching_baseline_and_mlp_weights(self):
        device = torch.device("cpu")
        for ablation, encoder_type in (("HRL-VGAE", "vgae"), ("HRL-MLP", "mlp")):
            with self.subTest(ablation=ablation), tempfile.TemporaryDirectory() as tmpdir:
                cfg = Config()
                cfg.train.ablation_mode = ablation
                cfg.vgae.encoder_type = encoder_type
                scalarizer = ParetoScalarizer(cfg)
                vgae = MNVGAE(cfg)
                hl = HLAgent(cfg, device, scalarizer=scalarizer)
                ll = LLAgent(cfg, device, scalarizer=scalarizer)
                checkpoint = Path(tmpdir) / "checkpoint.pt"
                torch.save(
                    {
                        "ablation_mode": ablation,
                        "arch_cfg": {
                            "d_in": cfg.vgae.d_in,
                            "d_latent": cfg.vgae.d_latent,
                            "d_sfc": cfg.qnet.d_sfc,
                            "d_vnf": cfg.qnet.d_vnf,
                            "d_hl_input": cfg.d_hl_input,
                            "d_ll_input": cfg.d_ll_input,
                        },
                        "vgae": vgae.state_dict(),
                        "hl_q": hl.q_net.state_dict(),
                        "ll_q": ll.q_net.state_dict(),
                        "scalarizer_state": scalarizer.state_dict(),
                        "experiment_metadata": build_checkpoint_metadata(
                            cfg, validate_disjoint_splits([], [], []), tmpdir
                        ),
                    },
                    checkpoint,
                )

                loaded_vgae, loaded_hl, loaded_ll, _ = _load_checkpoint(
                    str(checkpoint), cfg, device
                )
                for expected, actual in (
                    (vgae.state_dict(), loaded_vgae.state_dict()),
                    (hl.q_net.state_dict(), loaded_hl.q_net.state_dict()),
                    (ll.q_net.state_dict(), loaded_ll.q_net.state_dict()),
                ):
                    self.assertEqual(expected.keys(), actual.keys())
                    for key in expected:
                        torch.testing.assert_close(expected[key], actual[key])

    def test_multiseed_runner_uses_each_seed_in_model_configuration(self):
        import scripts.run_training_effectiveness as effectiveness

        observed_seeds = []

        class FakeEnv:
            def __init__(self, _cfg, seed):
                self.seed = seed

            def reset(self):
                pass

        def fake_models(run_cfg, _device):
            observed_seeds.append(run_cfg.train.seed)
            return None, None, None, None

        with tempfile.TemporaryDirectory() as tmpdir, \
             patch.object(effectiveness, "set_seeds"), \
             patch.object(effectiveness, "_make_models", side_effect=fake_models), \
             patch.object(effectiveness, "ParetoScalarizer", return_value=object()), \
             patch.object(effectiveness, "NFVEnvironment", FakeEnv), \
             patch.object(effectiveness, "run_episode"), \
             patch.object(
                 effectiveness,
                 "_eval_once",
                 return_value={"acc_ratio": 0.5, "deploy_cost": 1.0},
             ), \
             patch.object(effectiveness, "_write_csv"), \
             patch.object(effectiveness, "descriptive_stats", return_value={}), \
             patch.object(effectiveness, "bootstrap_ci", return_value=(0.0, 0.0, 0.0)):
            cfg = Config()
            effectiveness.run_exp5_multiseed(
                cfg, torch.device("cpu"), Path(tmpdir), [11, 22], epochs=1
            )

        self.assertEqual(observed_seeds, [11, 22])
        self.assertEqual(cfg.train.seed, 42)

    def test_scenario_path_uses_lowercase_evaluation_directories(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            scenario = Path(tmpdir) / "nsf" / "uniform" / "easy"
            scenario.mkdir(parents=True)
            episode = scenario / "episode_0000.json"
            episode.touch()
            resolved = resolve_scenario_path(
                "NSF",
                "Uniform",
                "Easy",
                testcase_dir=tmpdir,
            )
            self.assertEqual(resolved, str(episode))

    def test_36_scenario_enumeration(self):
        scenarios = enumerate_36_scenarios()
        self.assertEqual(len(scenarios), 36)
        self.assertEqual(len(set(s[3] for s in scenarios)), 36)

    def test_single_scenario_isolation_and_paired_traces(self):
        if not os.path.isfile(SAMPLE_EPISODE):
            self.skipTest(f"Missing sample episode: {SAMPLE_EPISODE}")

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = Config()
            cfg.pareto.target_ar = 0.85
            cfg.pareto.cost_budget = 200.0
            cfg.pareto.s_ar = 0.1
            cfg.pareto.s_c = 100.0

            class Args:
                mode = "single_scenario"
                study = "baseline_comparison"
                topology = "NSF"
                distribution = "Centers"
                workload = "Easy"
                scenario_file = SAMPLE_EPISODE
                val_file = ""
                checkpoint = ""
                checkpoint_template = ""
                results_dir = tmpdir
                ablation = "HRL-VGAE"
                seeds = [42]
                online_adaptation = False
                window_size = 50

            out_dir = run_single_scenario_study(Args(), cfg, torch.device("cpu"))
            metrics_csv = os.path.join(out_dir, "metrics.csv")
            self.assertTrue(os.path.isfile(metrics_csv))
            with open(metrics_csv) as f:
                rows = list(csv.DictReader(f))
            # Executed only the selected single scenario
            # All methods used the identical scenario_path and generated_requests
            self.assertEqual(len(set(r["scenario_path"] for r in rows)), 1)
            self.assertEqual(len(set(r["generated_requests"] for r in rows)), 1)

            # Separate experiment group (full_36_scenarios) writes to a different directory
            class FullArgs:
                mode = "full_36_scenarios"
                results_dir = tmpdir
                checkpoint = ""
                checkpoint_template = ""
                ablation = "HRL-VGAE"
                seeds = [42]
                online_adaptation = False
                window_size = 50
                strict = False

            full_dir = run_full_36_evaluation(FullArgs(), cfg, torch.device("cpu"))
            self.assertNotEqual(os.path.abspath(out_dir), os.path.abspath(full_dir))
            self.assertTrue(os.path.isfile(os.path.join(full_dir, "summary_36_scenarios.csv")))
            with open(os.path.join(full_dir, "summary_36_scenarios.csv")) as f:
                full_rows = list(csv.DictReader(f))
            self.assertEqual(len(full_rows), 36)
            # Single-scenario output was untouched
            self.assertTrue(os.path.isfile(metrics_csv))


if __name__ == "__main__":
    unittest.main()
