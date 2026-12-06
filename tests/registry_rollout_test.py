"""Unit tests for Pareto Archive, specialist branches, rollback, and CanaryRolloutController."""

import tempfile
import unittest
from pathlib import Path

from harness_tune.core.manifest import HarnessManifest, ModelProfile
from harness_tune.core.registry import HarnessRegistry
from harness_tune.core.regression_gate import EvaluationMetrics
from harness_tune.core.rollout import CanaryRolloutController, RolloutSLO


def _manifest(tmp: Path, version: str) -> HarnessManifest:
    return HarnessManifest(
        harness_id="pareto-agent",
        version=version,
        model_profile=ModelProfile("local", "arex-2"),
        surfaces={},
        base_dir=tmp / version,
    )


class TestRegistryAndCanaryRollout(unittest.TestCase):
    def test_pareto_front_specialists_promote_and_rollback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reg = HarnessRegistry(root / "reg")

            reg.record_run(
                _manifest(root, "1.0.0"), None, 0.5, 0.5, 0.0, "baseline", True,
                avg_latency_ms=800.0, total_cost_usd=0.20, avg_tool_calls=2.0,
            )
            # Dominated by 1.2.0 (worse pass, higher cost, higher latency)
            reg.record_run(
                _manifest(root, "1.1.0"), "1.0.0", 0.5, 0.5, 1.0, "dominated", False,
                avg_latency_ms=1000.0, total_cost_usd=0.30, avg_tool_calls=9.0,
            )
            # Coding specialist: highest pass rate, higher cost
            reg.record_run(
                _manifest(root, "1.2.0"), "1.0.0", 0.9, 0.9, 40.0, "best accuracy", False,
                avg_latency_ms=700.0, total_cost_usd=0.25, avg_tool_calls=6.0,
            )
            # Speed & low-cost specialist: lower pass than 1.2.0, much faster & cheaper
            reg.record_run(
                _manifest(root, "1.3.0"), "1.0.0", 0.7, 0.7, 25.0, "fast & cheap", False,
                avg_latency_ms=250.0, total_cost_usd=0.05, avg_tool_calls=4.0,
            )

            front_versions = {n.version for n in reg.pareto_front()}
            self.assertEqual(front_versions, {"1.0.0", "1.2.0", "1.3.0"})
            self.assertNotIn("1.1.0", front_versions)

            specs = reg.specialists()
            self.assertEqual(specs["coding-specialist"].version, "1.2.0")
            self.assertEqual(specs["speed-specialist"].version, "1.3.0")
            self.assertEqual(specs["low-cost-specialist"].version, "1.3.0")

            reg.promote_version("1.2.0", branch="main")
            self.assertEqual(reg.get_latest_promoted("main").version, "1.2.0")
            restored, rolled_back = reg.rollback(branch="main")
            self.assertEqual(restored.version, "1.0.0")
            self.assertEqual(rolled_back.version, "1.2.0")
            self.assertTrue(rolled_back.rolled_back)

            tree = reg.lineage_tree("pareto-agent")
            self.assertEqual(tree["active_promoted"]["version"], "1.0.0")
            self.assertNotIn("1.2.0", {n["version"] for n in tree["pareto_front"]})

    def test_canary_rollout_stages_routing_and_auto_rollback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reg = HarnessRegistry(root / "reg")
            reg.record_run(_manifest(root, "1.0.0"), None, 0.6, 0.6, 0.0, "stable", True)
            reg.record_run(_manifest(root, "1.1.0"), "1.0.0", 0.8, 0.8, 20.0, "canary", False)

            ctrl = CanaryRolloutController(root / "rollout")
            slo = RolloutSLO(min_pass_rate=0.75, max_latency_ms=1000.0, max_cost_usd=0.50, max_safety_violations=0)
            state = ctrl.start_canary("pareto-agent", "1.0.0", "1.1.0", slo)
            self.assertEqual(state.traffic_pct, 1)

            routed = {ctrl.route_traffic(f"req_{i}") for i in range(500)}
            self.assertEqual(routed, {"1.0.0", "1.1.0"})

            healthy = EvaluationMetrics(0.8, 10, 8, 500, 400.0, 0.10, 0, 3.0)
            step1 = ctrl.evaluate_and_advance(healthy, registry=reg)
            self.assertEqual(step1, {"action": "advanced", "canary_version": "1.1.0", "traffic_pct": 5})
            step2 = ctrl.evaluate_and_advance(healthy, registry=reg)
            self.assertEqual(step2, {"action": "promoted", "active_version": "1.1.0", "traffic_pct": 100})
            self.assertEqual(reg.get_latest_promoted("main").version, "1.1.0")

            # New canary breaches SLO -> auto-rollback restores 1.1.0
            reg.record_run(_manifest(root, "1.2.0"), "1.1.0", 0.8, 0.8, 25.0, "bad canary", False)
            reg.promote_version("1.2.0", branch="main")
            ctrl.start_canary("pareto-agent", "1.1.0", "1.2.0", slo)
            breach = EvaluationMetrics(0.5, 10, 5, 500, 1500.0, 0.10, 1, 3.0)
            rb = ctrl.evaluate_and_advance(breach, registry=reg)
            self.assertEqual(rb["action"], "auto_rollback")
            self.assertEqual(rb["active_version"], "1.1.0")
            self.assertGreaterEqual(len(rb["violations"]), 3)
            self.assertEqual(reg.get_latest_promoted("main").version, "1.1.0")


if __name__ == "__main__":
    unittest.main()
