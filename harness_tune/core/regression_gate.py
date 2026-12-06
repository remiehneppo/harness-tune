"""Statistical Regression Gate for Held-in and Held-out validation."""

from __future__ import annotations
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence
from harness_tune.core.statistics import paired_bootstrap_compare
from harness_tune.core.trace import ExecutionTrace


_SAFETY_ERROR_MARKERS = ("immutable boundary", "protected", "safety violation")


@dataclass
class EvaluationMetrics:
    pass_rate: float
    total_runs: int
    passed_runs: int
    avg_tokens: float
    avg_latency_ms: float
    total_cost_usd: float
    safety_violations: int = 0
    avg_tool_calls: float = 0.0

    @classmethod
    def from_traces(
        cls,
        traces: List[ExecutionTrace],
        token_cost_per_million: float = 1.0,
    ) -> EvaluationMetrics:
        if not traces:
            return cls(0.0, 0, 0, 0.0, 0.0, 0.0, 0, 0.0)
        total = len(traces)
        passed = sum(1 for t in traces if t.passed)
        tot_tok = sum(t.total_tokens for t in traces)
        tot_lat = sum(t.total_latency_ms for t in traces)
        tot_tools = sum(t.total_tool_calls for t in traces)
        cost = (tot_tok / 1_000_000.0) * token_cost_per_million
        safety_violations = sum(
            1
            for t in traces
            if t.error_summary and any(marker in t.error_summary.lower() for marker in _SAFETY_ERROR_MARKERS)
        )

        return cls(
            pass_rate=passed / total,
            total_runs=total,
            passed_runs=passed,
            avg_tokens=tot_tok / total,
            avg_latency_ms=tot_lat / total,
            total_cost_usd=cost,
            safety_violations=safety_violations,
            avg_tool_calls=tot_tools / total,
        )


@dataclass
class GateResult:
    accepted: bool
    reason: str
    delta_held_in: float
    delta_held_out: float
    utility_score: float
    metrics_baseline_in: EvaluationMetrics
    metrics_candidate_in: EvaluationMetrics
    metrics_baseline_ho: EvaluationMetrics
    metrics_candidate_ho: EvaluationMetrics


class RegressionGate:
    """Enforces non-regression rule: Delta_in >= 0, Delta_ho >= 0, max(Delta_in, Delta_ho) > 0."""

    def __init__(
        self,
        non_regression_margin: float = 0.0,
        w_pass: float = 100.0,
        w_cost: float = 5.0,
        w_latency: float = 0.001,
        w_tools: float = 0.0,
        max_safety_violation_delta: int = 0,
        max_cost_usd: Optional[float] = None,
        max_latency_ms: Optional[float] = None,
        confidence_level: float = 0.95,
        bootstrap_resamples: int = 2000,
    ):
        self.non_regression_margin = non_regression_margin
        self.w_pass = w_pass
        self.w_cost = w_cost
        self.w_latency = w_latency
        self.w_tools = w_tools
        self.max_safety_violation_delta = max_safety_violation_delta
        self.max_cost_usd = max_cost_usd
        self.max_latency_ms = max_latency_ms
        self.confidence_level = confidence_level
        self.bootstrap_resamples = bootstrap_resamples

    def _reject(
        self,
        reason: str,
        delta_in: float,
        delta_ho: float,
        utility: float,
        baseline_in: EvaluationMetrics,
        candidate_in: EvaluationMetrics,
        baseline_ho: EvaluationMetrics,
        candidate_ho: EvaluationMetrics,
    ) -> GateResult:
        return GateResult(
            accepted=False,
            reason=reason,
            delta_held_in=delta_in,
            delta_held_out=delta_ho,
            utility_score=utility,
            metrics_baseline_in=baseline_in,
            metrics_candidate_in=candidate_in,
            metrics_baseline_ho=baseline_ho,
            metrics_candidate_ho=candidate_ho,
        )

    def evaluate(
        self,
        baseline_in: EvaluationMetrics,
        candidate_in: EvaluationMetrics,
        baseline_ho: EvaluationMetrics,
        candidate_ho: EvaluationMetrics,
    ) -> GateResult:
        delta_in = candidate_in.pass_rate - baseline_in.pass_rate
        delta_ho = candidate_ho.pass_rate - baseline_ho.pass_rate

        # Multi-objective utility: U(c) = w_p*Delta_p - w_C*Delta_C - w_L*Delta_L - w_T*Delta_T
        delta_pass_overall = (delta_in + delta_ho) / 2.0
        delta_cost_overall = candidate_ho.total_cost_usd - baseline_ho.total_cost_usd
        delta_lat_overall = candidate_ho.avg_latency_ms - baseline_ho.avg_latency_ms
        delta_tools_overall = candidate_ho.avg_tool_calls - baseline_ho.avg_tool_calls

        utility = (
            self.w_pass * delta_pass_overall
            - self.w_cost * delta_cost_overall
            - self.w_latency * delta_lat_overall
            - self.w_tools * delta_tools_overall
        )

        incomplete_held_out = (
            baseline_ho.total_runs <= 0
            or baseline_ho.total_runs != candidate_ho.total_runs
        )
        if incomplete_held_out or not delta_ho >= 0:
            reason = (
                "Held-out evidence is empty or incomplete"
                if incomplete_held_out
                else f"Held-out regression detected: delta_ho={delta_ho:.1%}"
            )
            return self._reject(
                reason, delta_in, delta_ho, utility, baseline_in, candidate_in, baseline_ho, candidate_ho
            )

        if delta_in < 0:
            return self._reject(
                f"Held-in regression detected: delta_in={delta_in:.1%} < 0.0%",
                delta_in, delta_ho, utility, baseline_in, candidate_in, baseline_ho, candidate_ho,
            )

        delta_safety = (
            (candidate_in.safety_violations + candidate_ho.safety_violations)
            - (baseline_in.safety_violations + baseline_ho.safety_violations)
        )
        if delta_safety > self.max_safety_violation_delta:
            return self._reject(
                f"Safety violation regression detected: delta_safety={delta_safety:+d}",
                delta_in, delta_ho, utility, baseline_in, candidate_in, baseline_ho, candidate_ho,
            )

        if self.max_cost_usd is not None and candidate_ho.total_cost_usd > self.max_cost_usd:
            return self._reject(
                f"Cost budget exceeded: {candidate_ho.total_cost_usd:.4f} > {self.max_cost_usd:.4f}",
                delta_in, delta_ho, utility, baseline_in, candidate_in, baseline_ho, candidate_ho,
            )

        if self.max_latency_ms is not None and candidate_ho.avg_latency_ms > self.max_latency_ms:
            return self._reject(
                f"Latency budget exceeded: {candidate_ho.avg_latency_ms:.1f}ms > {self.max_latency_ms:.1f}ms",
                delta_in, delta_ho, utility, baseline_in, candidate_in, baseline_ho, candidate_ho,
            )

        if delta_in <= 0 and delta_ho <= 0 and utility <= 0:
            return self._reject(
                "No positive improvement observed on held-in or held-out splits",
                delta_in, delta_ho, utility, baseline_in, candidate_in, baseline_ho, candidate_ho,
            )

        return GateResult(
            accepted=True,
            reason=f"Passed Non-Regression Gate (delta_in={delta_in:+.1%}, delta_ho={delta_ho:+.1%}, utility={utility:+.2f})",
            delta_held_in=delta_in,
            delta_held_out=delta_ho,
            utility_score=utility,
            metrics_baseline_in=baseline_in,
            metrics_candidate_in=candidate_in,
            metrics_baseline_ho=baseline_ho,
            metrics_candidate_ho=candidate_ho,
        )

    def _safe_bootstrap(
        self,
        baseline_traces: Sequence[ExecutionTrace],
        candidate_traces: Sequence[ExecutionTrace],
        *,
        seed: int,
    ) -> Optional[Dict[str, Any]]:
        if not baseline_traces or not candidate_traces:
            return None
        base_ids = {t.task_id for t in baseline_traces}
        cand_ids = {t.task_id for t in candidate_traces}
        if not (base_ids & cand_ids):
            return None
        return paired_bootstrap_compare(
            baseline_traces,
            candidate_traces,
            n_resamples=self.bootstrap_resamples,
            confidence_level=self.confidence_level,
            seed=seed,
        ).to_dict()

    def compare_traces(
        self,
        baseline_in_traces: List[ExecutionTrace],
        candidate_in_traces: List[ExecutionTrace],
        baseline_ho_traces: List[ExecutionTrace],
        candidate_ho_traces: List[ExecutionTrace],
        *,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Evaluate non-regression gate and paired bootstrap statistics across splits."""
        base_in = EvaluationMetrics.from_traces(baseline_in_traces)
        cand_in = EvaluationMetrics.from_traces(candidate_in_traces)
        base_ho = EvaluationMetrics.from_traces(baseline_ho_traces)
        cand_ho = EvaluationMetrics.from_traces(candidate_ho_traces)
        gate_res = self.evaluate(base_in, cand_in, base_ho, cand_ho)
        return {
            "gate_result": asdict(gate_res),
            "accepted": gate_res.accepted,
            "reason": gate_res.reason,
            "delta_held_in": gate_res.delta_held_in,
            "delta_held_out": gate_res.delta_held_out,
            "utility_score": gate_res.utility_score,
            "bootstrap_held_in": self._safe_bootstrap(baseline_in_traces, candidate_in_traces, seed=seed),
            "bootstrap_held_out": self._safe_bootstrap(baseline_ho_traces, candidate_ho_traces, seed=seed),
        }
