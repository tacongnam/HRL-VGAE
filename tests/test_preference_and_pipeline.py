import csv
import inspect
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from agents import HLAgent, LLAgent
from config import Config, ParetoConfig
from data import parse_episode
from env import NFVEnvironment
from models import MNVGAE
from scripts.evaluate import _load_checkpoint
from scripts.run_experiments import (
    enumerate_36_scenarios,
    run_full_36_evaluation,
    run_single_scenario_study,
)
from scripts.train import run_episode, set_seeds
from utils import AdaptivePreferenceController, ParetoScalarizer


SAMPLE_EPISODE = os.path.join(_ROOT, "data", "testcase", "nsf_centers_easy.json")


class TestAdaptivePreferenceController(unittest.TestCase):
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


class TestTrainingWarmStartAndInference(unittest.TestCase):
    def test_warm_start_episodes_and_checkpoint_roundtrip(self):
        if not os.path.isfile(SAMPLE_EPISODE):
            self.skipTest(f"Missing sample episode: {SAMPLE_EPISODE}")

        cfg = Config()
        cfg.pareto.controller_mode = "operational_feedback"
        cfg.pareto.target_ar = 0.85
        cfg.pareto.cost_budget = 200.0
        cfg.pareto.alpha_w = 0.08
        cfg.pareto.deadband = 0.0
        cfg.pareto.s_ar = 0.1
        cfg.pareto.s_c = 100.0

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

        # Episode 1 starts at (0.5, 0.5)
        env.reset(G, short_reqs, topology_id=topo_id)
        st1 = run_episode(env, vgae, hl_agent, ll_agent, vgae_opt, scalarizer, cfg, device, train=True)
        self.assertEqual((st1["w_accept"], st1["w_cost"]), (0.5, 0.5))

        # Episode 2 warm-starts from Episode 1's post-update weight
        env.reset(G, short_reqs, topology_id=topo_id)
        st2 = run_episode(env, vgae, hl_agent, ll_agent, vgae_opt, scalarizer, cfg, device, train=True)
        self.assertAlmostEqual(st2["w_accept"], st1["post_w_accept"], places=12)
        self.assertAlmostEqual(st2["w_cost"], st1["post_w_cost"], places=12)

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

            # Explicit reset_weight=True resets to (0.5, 0.5)
            _, _, _, sc_reset = _load_checkpoint(ckpt_path, cfg, device, reset_weight=True)
            self.assertEqual((sc_reset.w_accept, sc_reset.w_cost), (0.5, 0.5))


class TestExperimentRunner(unittest.TestCase):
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
                scenario_id = 0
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
            self.assertEqual(set(r["scenario_id"] for r in rows), {"nsf_centers_easy_s0"})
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
