"""Unit tests for RegressionGate."""

import unittest
from harness_tune.core.regression_gate import RegressionGate, EvaluationMetrics


class TestRegressionGate(unittest.TestCase):
    def setUp(self):
        self.gate = RegressionGate(non_regression_margin=0.0)

    def test_accept_improved_candidate(self):
        base_in = EvaluationMetrics(pass_rate=0.40, total_runs=10, passed_runs=4, avg_tokens=1000, avg_latency_ms=500, total_cost_usd=0.01)
        base_ho = EvaluationMetrics(pass_rate=0.40, total_runs=10, passed_runs=4, avg_tokens=1000, avg_latency_ms=500, total_cost_usd=0.01)

        cand_in = EvaluationMetrics(pass_rate=0.60, total_runs=10, passed_runs=6, avg_tokens=1000, avg_latency_ms=500, total_cost_usd=0.01)
        cand_ho = EvaluationMetrics(pass_rate=0.50, total_runs=10, passed_runs=5, avg_tokens=1000, avg_latency_ms=500, total_cost_usd=0.01)

        res = self.gate.evaluate(base_in, cand_in, base_ho, cand_ho)
        self.assertTrue(res.accepted)
        self.assertAlmostEqual(res.delta_held_in, 0.20)
        self.assertAlmostEqual(res.delta_held_out, 0.10)

    def test_reject_held_out_regression(self):
        base_in = EvaluationMetrics(pass_rate=0.50, total_runs=10, passed_runs=5, avg_tokens=1000, avg_latency_ms=500, total_cost_usd=0.01)
        base_ho = EvaluationMetrics(pass_rate=0.50, total_runs=10, passed_runs=5, avg_tokens=1000, avg_latency_ms=500, total_cost_usd=0.01)

        cand_in = EvaluationMetrics(pass_rate=0.80, total_runs=10, passed_runs=8, avg_tokens=1000, avg_latency_ms=500, total_cost_usd=0.01)
        cand_ho = EvaluationMetrics(pass_rate=0.40, total_runs=10, passed_runs=4, avg_tokens=1000, avg_latency_ms=500, total_cost_usd=0.01)

        res = RegressionGate(non_regression_margin=0.20).evaluate(base_in, cand_in, base_ho, cand_ho)
        self.assertFalse(res.accepted)
        self.assertIn("Held-out regression detected", res.reason)


    def test_reject_empty_or_partial_held_out(self):
        failed = EvaluationMetrics(0.0, 1, 0, 0, 0, 0)
        passed = EvaluationMetrics(1.0, 1, 1, 0, 0, 0)
        empty = EvaluationMetrics.from_traces([])
        partial = EvaluationMetrics(1.0, 1, 1, 0, 0, 0)
        full = EvaluationMetrics(0.5, 2, 1, 0, 0, 0)
        for baseline, candidate in ((empty, empty), (full, partial)):
            with self.subTest(baseline=baseline, candidate=candidate):
                self.assertFalse(self.gate.evaluate(failed, passed, baseline, candidate).accepted)

    def test_reject_held_in_regression_safety_regression_and_apply_tool_penalty(self):
        base_in = EvaluationMetrics(pass_rate=0.60, total_runs=10, passed_runs=6, avg_tokens=1000, avg_latency_ms=500, total_cost_usd=0.01, safety_violations=0, avg_tool_calls=4.0)
        base_ho = EvaluationMetrics(pass_rate=0.50, total_runs=10, passed_runs=5, avg_tokens=1000, avg_latency_ms=500, total_cost_usd=0.01, safety_violations=0, avg_tool_calls=4.0)

        cand_in_reg = EvaluationMetrics(pass_rate=0.50, total_runs=10, passed_runs=5, avg_tokens=1000, avg_latency_ms=500, total_cost_usd=0.01)
        cand_ho_ok = EvaluationMetrics(pass_rate=0.60, total_runs=10, passed_runs=6, avg_tokens=1000, avg_latency_ms=500, total_cost_usd=0.01)
        res_in = RegressionGate(non_regression_margin=0.25).evaluate(base_in, cand_in_reg, base_ho, cand_ho_ok)
        self.assertFalse(res_in.accepted)
        self.assertIn("Held-in regression detected", res_in.reason)

        cand_in_ok = EvaluationMetrics(pass_rate=0.70, total_runs=10, passed_runs=7, avg_tokens=1000, avg_latency_ms=500, total_cost_usd=0.01, safety_violations=1, avg_tool_calls=10.0)
        res_safety = self.gate.evaluate(base_in, cand_in_ok, base_ho, cand_ho_ok)
        self.assertFalse(res_safety.accepted)
        self.assertIn("Safety violation regression detected", res_safety.reason)

        cand_in_clean = EvaluationMetrics(pass_rate=0.70, total_runs=10, passed_runs=7, avg_tokens=1000, avg_latency_ms=500, total_cost_usd=0.01, safety_violations=0, avg_tool_calls=8.0)
        cand_ho_tools = EvaluationMetrics(pass_rate=0.60, total_runs=10, passed_runs=6, avg_tokens=1000, avg_latency_ms=500, total_cost_usd=0.01, safety_violations=0, avg_tool_calls=14.0)
        gate_tools = RegressionGate(w_tools=0.5)
        res_tools = gate_tools.evaluate(base_in, cand_in_clean, base_ho, cand_ho_tools)
        self.assertTrue(res_tools.accepted)
        # delta_pass_overall = 0.10 -> 10.0; delta_tools_overall = 10.0 -> -5.0; utility = 5.0
        self.assertAlmostEqual(res_tools.utility_score, 5.0)

        # Positive non_regression_margin rejects insufficient held-out improvement while preserving delta_ho >= 0
        res_margin = RegressionGate(non_regression_margin=0.20).evaluate(
            base_in, cand_in_clean, base_ho, cand_ho_ok
        )
        self.assertFalse(res_margin.accepted)
        self.assertIn("margin", res_margin.reason)

        # Cost cap is enforced on held_in as well as held_out
        expensive_in = EvaluationMetrics(pass_rate=0.70, total_runs=10, passed_runs=7, avg_tokens=1000, avg_latency_ms=500, total_cost_usd=2.0)
        res_cost = RegressionGate(max_cost_usd=1.0).evaluate(base_in, expensive_in, base_ho, cand_ho_ok)
        self.assertFalse(res_cost.accepted)
        self.assertIn("Cost budget exceeded", res_cost.reason)


if __name__ == "__main__":
    unittest.main()
