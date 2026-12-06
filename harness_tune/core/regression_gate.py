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


@dataclass(frozen=True)
class _SplitBundle:
    baseline_in: EvaluationMetrics
    candidate_in: EvaluationMetrics
    baseline_ho: EvaluationMetrics
    candidate_ho: EvaluationMetrics
    delta_in: float
    delta_ho: float
    utility: float


class RegressionGate:
    """Enforces non-regression: Delta_in >= 0, Delta_ho >= max(0, margin), max(Delta_in, Delta_ho) > 0."""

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

    @staticmethod
    def _decision(accepted: bool, reason: str, bundle: _SplitBundle) -> GateResult:
        return GateResult(
            accepted=accepted,
            reason=reason,
            delta_held_in=bundle.delta_in,
            delta_held_out=bundle.delta_ho,
            utility_score=bundle.utility,
            metrics_baseline_in=bundle.baseline_in,
            metrics_candidate_in=bundle.candidate_in,
            metrics_baseline_ho=bundle.baseline_ho,
            metrics_candidate_ho=bundle.candidate_ho,
        )

    def _compute_bundle(
        self,
        baseline_in: EvaluationMetrics,
        candidate_in: EvaluationMetrics,
        baseline_ho: EvaluationMetrics,
        candidate_ho: EvaluationMetrics,
    ) -> _SplitBundle:
        delta_in = candidate_in.pass_rate - baseline_in.pass_rate
        delta_ho = candidate_ho.pass_rate - baseline_ho.pass_rate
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
        return _SplitBundle(
            baseline_in=baseline_in,
            candidate_in=candidate_in,
            baseline_ho=baseline_ho,
            candidate_ho=candidate_ho,
            delta_in=delta_in,
            delta_ho=delta_ho,
            utility=utility,
        )

    def _rejection_reason(self, b: _SplitBundle) -> Optional[str]:
        if b.baseline_ho.total_runs <= 0 or b.baseline_ho.total_runs != b.candidate_ho.total_runs:
            return "Held-out evidence is empty or incomplete"
        if not b.delta_ho >= 0:
            return f"Held-out regression detected: delta_ho={b.delta_ho:.1%}"
        if b.delta_in < 0:
            return f"Held-in regression detected: delta_in={b.delta_in:.1%} < 0.0%"
        if self.non_regression_margin > 0 and b.delta_ho < self.non_regression_margin:
            return f"Held-out improvement below required margin: delta_ho={b.delta_ho:.1%} < {self.non_regression_margin:.1%}"

        delta_safety = (
            (b.candidate_in.safety_violations + b.candidate_ho.safety_violations)
            - (b.baseline_in.safety_violations + b.baseline_ho.safety_violations)
        )
        if delta_safety > self.max_safety_violation_delta:
            return f"Safety violation regression detected: delta_safety={delta_safety:+d}"

        peak_cost = max(b.candidate_in.total_cost_usd, b.candidate_ho.total_cost_usd)
        if self.max_cost_usd is not None and peak_cost > self.max_cost_usd:
            return f"Cost budget exceeded: {peak_cost:.4f} > {self.max_cost_usd:.4f}"

        peak_latency = max(b.candidate_in.avg_latency_ms, b.candidate_ho.avg_latency_ms)
        if self.max_latency_ms is not None and peak_latency > self.max_latency_ms:
            return f"Latency budget exceeded: {peak_latency:.1f}ms > {self.max_latency_ms:.1f}ms"

        if b.delta_in <= 0 and b.delta_ho <= 0 and b.utility <= 0:
            return "No positive improvement observed on held-in or held-out splits"
        return None

    def evaluate(
        self,
        baseline_in: EvaluationMetrics,
        candidate_in: EvaluationMetrics,
        baseline_ho: EvaluationMetrics,
        candidate_ho: EvaluationMetrics,
    ) -> GateResult:
        bundle = self._compute_bundle(baseline_in, candidate_in, baseline_ho, candidate_ho)
        rejection = self._rejection_reason(bundle)
        if rejection is not None:
            return self._decision(False, rejection, bundle)
        reason = (
            f"Passed Non-Regression Gate "
            f"(delta_in={bundle.delta_in:+.1%}, delta_ho={bundle.delta_ho:+.1%}, utility={bundle.utility:+.2f})"
        )
        return self._decision(True, reason, bundle)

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
        if base_ids != cand_ids:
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
        gate_res = self.evaluate(
            EvaluationMetrics.from_traces(baseline_in_traces),
            EvaluationMetrics.from_traces(candidate_in_traces),
            EvaluationMetrics.from_traces(baseline_ho_traces),
            EvaluationMetrics.from_traces(candidate_ho_traces),
        )
        boot_in = self._safe_bootstrap(baseline_in_traces, candidate_in_traces, seed=seed)
        boot_ho = self._safe_bootstrap(baseline_ho_traces, candidate_ho_traces, seed=seed)
        accepted = gate_res.accepted
        reason = gate_res.reason
        if accepted and boot_ho and boot_ho.get("significant_regression"):
            accepted = False
            reason = (
                f"Statistical regression detected on held-out bootstrap "
                f"(CI=[{boot_ho['ci_low']:.3f}, {boot_ho['ci_high']:.3f}])"
            )
            gate_res = GateResult(**{**asdict(gate_res), "accepted": False, "reason": reason})
        return {
            "gate_result": asdict(gate_res),
            "accepted": accepted,
            "reason": reason,
            "delta_held_in": gate_res.delta_held_in,
            "delta_held_out": gate_res.delta_held_out,
            "utility_score": gate_res.utility_score,
            "bootstrap_held_in": boot_in,
            "bootstrap_held_out": boot_ho,
        }
