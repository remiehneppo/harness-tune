"""Statistical comparison helpers (paired bootstrap test) for candidate evaluation."""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from typing import Any, Dict, Sequence

from harness_tune.core.trace import ExecutionTrace


@dataclass(frozen=True)
class PairedBootstrapResult:
    """Summary of a paired bootstrap comparison between baseline and candidate traces."""

    n_paired: int
    baseline_pass_rate: float
    candidate_pass_rate: float
    delta_mean: float
    ci_low: float
    ci_high: float
    confidence_level: float
    p_value_non_regression: float
    p_value_improvement: float
    significant_improvement: bool
    significant_regression: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _index_by_task(traces: Sequence[ExecutionTrace], label: str) -> Dict[str, ExecutionTrace]:
    indexed: Dict[str, ExecutionTrace] = {}
    for trace in traces:
        if trace.task_id in indexed:
            raise ValueError(f"Duplicate task_id {trace.task_id!r} in {label} traces.")
        indexed[trace.task_id] = trace
    return indexed


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def paired_bootstrap_compare(
    baseline_traces: Sequence[ExecutionTrace],
    candidate_traces: Sequence[ExecutionTrace],
    *,
    n_resamples: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 42,
    strict_pairing: bool = True,
) -> PairedBootstrapResult:
    """Run a deterministic paired bootstrap test on per-task binary pass outcomes.

    ``p_value_non_regression`` is the bootstrap tail probability ``P(delta* < 0)``
    (fraction of resampled mean deltas strictly below zero).
    ``p_value_improvement`` is the one-sided bootstrap tail probability ``P(delta* <= 0)``
    against the null hypothesis of no positive improvement.
    """
    if not 0.0 < confidence_level < 1.0:
        raise ValueError(f"confidence_level must be in (0, 1), got {confidence_level}")
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}")

    base_map = _index_by_task(baseline_traces, "baseline")
    cand_map = _index_by_task(candidate_traces, "candidate")
    if strict_pairing and base_map.keys() != cand_map.keys():
        raise ValueError(
            "Paired bootstrap requires identical task_id sets between baseline and candidate."
        )
    shared_ids = sorted(base_map.keys() & cand_map.keys())
    if not shared_ids:
        raise ValueError("Paired bootstrap requires at least one overlapping task_id.")

    base_scores = [int(bool(base_map[tid].passed)) for tid in shared_ids]
    cand_scores = [int(bool(cand_map[tid].passed)) for tid in shared_ids]
    deltas = [c - b for b, c in zip(base_scores, cand_scores)]

    n = len(deltas)
    baseline_rate = sum(base_scores) / n
    candidate_rate = sum(cand_scores) / n
    delta_mean = sum(deltas) / n

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(n_resamples):
        total = 0
        for _ in range(n):
            total += deltas[rng.randrange(n)]
        boot_means.append(total / n)
    boot_means.sort()

    alpha = 1.0 - confidence_level
    ci_low = _percentile(boot_means, alpha / 2.0)
    ci_high = _percentile(boot_means, 1.0 - alpha / 2.0)
    p_non_regression = sum(1 for m in boot_means if m < 0.0) / n_resamples
    p_improvement = sum(1 for m in boot_means if m <= 0.0) / n_resamples

    return PairedBootstrapResult(
        n_paired=n,
        baseline_pass_rate=baseline_rate,
        candidate_pass_rate=candidate_rate,
        delta_mean=delta_mean,
        ci_low=ci_low,
        ci_high=ci_high,
        confidence_level=confidence_level,
        p_value_non_regression=p_non_regression,
        p_value_improvement=p_improvement,
        significant_improvement=ci_low > 0.0,
        significant_regression=ci_high < 0.0,
    )
