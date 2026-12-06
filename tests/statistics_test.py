"""Unit tests for paired bootstrap statistical comparison and RegressionGate.compare_traces."""

import unittest

from harness_tune.core.regression_gate import RegressionGate
from harness_tune.core.statistics import paired_bootstrap_compare
from harness_tune.core.trace import ExecutionTrace


def _traces(outcomes):
    return [ExecutionTrace(task_id=f"t_{i}", harness_id="h", model_name="m", passed=ok) for i, ok in enumerate(outcomes)]


class TestStatisticsAndBootstrap(unittest.TestCase):
    def test_paired_bootstrap_detects_significant_improvement_deterministically(self):
        base = _traces([False] * 10)
        cand = _traces([True] * 9 + [False])
        r1 = paired_bootstrap_compare(base, cand, n_resamples=500, confidence_level=0.95, seed=123)
        r2 = paired_bootstrap_compare(base, cand, n_resamples=500, confidence_level=0.95, seed=123)
        self.assertEqual(r1, r2)
        self.assertEqual(r1.n_paired, 10)
        self.assertAlmostEqual(r1.delta_mean, 0.9)
        self.assertGreater(r1.ci_low, 0.0)
        self.assertTrue(r1.significant_improvement)
        self.assertFalse(r1.significant_regression)
        self.assertEqual(r1.p_value_non_regression, 0.0)

    def test_paired_bootstrap_detects_regression_and_validates_inputs(self):
        base = _traces([True] * 10)
        cand = _traces([False] * 9 + [True])
        reg = paired_bootstrap_compare(base, cand, n_resamples=500, seed=7)
        self.assertTrue(reg.significant_regression)
        self.assertLess(reg.ci_high, 0.0)

        with self.assertRaises(ValueError):
            paired_bootstrap_compare(_traces([True]), _traces([True]), confidence_level=1.5)
        with self.assertRaises(ValueError):
            paired_bootstrap_compare(
                [ExecutionTrace("dup", "h", "m", True), ExecutionTrace("dup", "h", "m", False)],
                [ExecutionTrace("dup", "h", "m", True)],
            )
        with self.assertRaises(ValueError):
            paired_bootstrap_compare(
                [ExecutionTrace("a", "h", "m", True)],
                [ExecutionTrace("b", "h", "m", True)],
            )
        with self.assertRaises(ValueError):
            paired_bootstrap_compare(
                [ExecutionTrace("a", "h", "m", True), ExecutionTrace("b", "h", "m", True)],
                [ExecutionTrace("a", "h", "m", True)],
                strict_pairing=True,
            )

    def test_regression_gate_compare_traces_includes_bootstrap(self):
        gate = RegressionGate(bootstrap_resamples=300)
        res = gate.compare_traces(
            _traces([False, False, True, True]),
            _traces([True, True, True, True]),
            _traces([False, True, False, True]),
            _traces([True, True, True, True]),
            seed=9,
        )
        self.assertTrue(res["accepted"])
        self.assertEqual(res["bootstrap_held_in"]["n_paired"], 4)
        self.assertEqual(res["bootstrap_held_out"]["n_paired"], 4)
        self.assertAlmostEqual(res["delta_held_out"], 0.5)


if __name__ == "__main__":
    unittest.main()
