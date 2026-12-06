"""Harness Evolution Engine coordinating the end-to-end optimization loop."""

from __future__ import annotations

import json
import logging
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

import yaml

from harness_tune.agents.base import AbstractCodingAgent, CandidateEvaluationError
from harness_tune.benchmarks.base import AbstractBenchmark, BenchmarkSplit, BenchmarkTask
from harness_tune.core.failure_miner import EvidenceBundle, FailureMiner
from harness_tune.core.io_utils import supports_checkpoint_file
from harness_tune.core.manifest import HarnessManifest
from harness_tune.core.patcher import IsolatedPatcher
from harness_tune.core.proposer import DedicatedProposer, HarnessCandidate
from harness_tune.core.registry import HarnessRegistry, LineageNode
from harness_tune.core.regression_gate import EvaluationMetrics, GateResult, RegressionGate
from harness_tune.core.trace import ExecutionTrace

logger = logging.getLogger(__name__)


@dataclass
class _CycleState:
    current_manifest: HarnessManifest
    current_traces_in: List[ExecutionTrace]
    current_metrics_in: EvaluationMetrics
    current_metrics_ho: EvaluationMetrics
    round_history: List[Dict[str, Any]]
    any_promoted: bool = False
    best_cand: Optional[HarnessCandidate] = None
    best_gate: Optional[GateResult] = None


@dataclass(frozen=True)
class _RoundContext:
    round_idx: int
    split: BenchmarkSplit
    held_in_by_id: Dict[str, BenchmarkTask]
    candidates_dir: Path
    scratch_dir: Path
    fast_screen_failed_only: bool
    approved_candidates: Optional[List[HarnessCandidate]]


class HarnessEvolutionEngine:
    """End-to-end engine optimizing a coding agent's harness for a specific model."""

    def __init__(
        self,
        agent: AbstractCodingAgent,
        benchmark: AbstractBenchmark,
        proposer: DedicatedProposer,
        output_dir: Path | str,
        regression_gate: Optional[RegressionGate] = None,
        patcher: Optional[IsolatedPatcher] = None,
    ):
        self.agent = agent
        self.benchmark = benchmark
        self.proposer = proposer
        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._explicit_gate = regression_gate
        self.gate = regression_gate or RegressionGate()
        self.patcher = patcher or IsolatedPatcher(excluded_root=self.output_dir)
        self.miner = FailureMiner()
        self.registry = HarnessRegistry(self.output_dir / ".registry")

    @staticmethod
    def _load_gate_from_manifest(manifest: HarnessManifest) -> Optional[RegressionGate]:
        rel_path = manifest.surface_path("verification_policy")
        if not rel_path or not manifest.base_dir:
            return None
        vp_path = manifest.base_dir / rel_path
        if not vp_path.exists():
            return None
        try:
            cfg = yaml.safe_load(vp_path.read_text(encoding="utf-8"))
            if cfg is None:
                cfg = {}
            if not isinstance(cfg, dict):
                raise TypeError("verification_policy must be a YAML mapping")
            margin = float(cfg.get("non_regression_margin", 0.0))
            w_tools = float(cfg.get("w_tools", 0.0))
            max_cost = float(cfg["max_cost_usd"]) if cfg.get("max_cost_usd") is not None else None
            max_lat = float(cfg["max_latency_ms"]) if cfg.get("max_latency_ms") is not None else None
            return RegressionGate(
                non_regression_margin=margin,
                w_tools=w_tools,
                max_cost_usd=max_cost,
                max_latency_ms=max_lat,
            )
        except (OSError, yaml.YAMLError, ValueError, TypeError) as exc:
            raise ValueError(f"Invalid verification_policy at {vp_path}: {exc}") from exc

    @staticmethod
    def _serialize_traces(traces: List[ExecutionTrace]) -> List[Dict[str, Any]]:
        return [asdict(t) for t in traces]

    @staticmethod
    def _serialize_metrics(m: EvaluationMetrics) -> Dict[str, Any]:
        return asdict(m)

    @staticmethod
    def _validate_traces(
        harness: HarnessManifest, tasks: List[BenchmarkTask], traces: List[ExecutionTrace]
    ) -> None:
        expected = sorted(task.task_id for task in tasks)
        actual = sorted(trace.task_id for trace in traces)
        if actual != expected or any(
            trace.harness_id != harness.harness_id
            or trace.model_name != harness.model_profile.model_name
            or (trace.error_summary and trace.error_summary.startswith("Docker task execution error:"))
            for trace in traces
        ):
            raise ValueError("Benchmark evidence does not match the expected harness, model, and tasks.")

    def _run_benchmark_eval(
        self,
        harness: HarnessManifest,
        tasks: List[BenchmarkTask],
        work_base_dir: Path,
        checkpoint_file: Optional[Path] = None,
    ) -> List[ExecutionTrace]:
        if not tasks:
            return []
        if supports_checkpoint_file(self.benchmark):
            return self.benchmark.run_evaluation(
                agent=self.agent,
                harness=harness,
                tasks=tasks,
                work_base_dir=str(work_base_dir),
                checkpoint_file=checkpoint_file,
            )
        return self.benchmark.run_evaluation(
            agent=self.agent,
            harness=harness,
            tasks=tasks,
            work_base_dir=str(work_base_dir),
        )

    def _resolve_baseline(
        self,
        baseline_manifest: HarnessManifest,
        split: BenchmarkSplit,
        scratch_dir: Path,
        reports_dir: Path,
        precomputed_baseline: Optional[Dict[str, List[ExecutionTrace]]],
        precomputed_identity: Optional[str],
    ) -> Tuple[List[ExecutionTrace], List[ExecutionTrace], EvaluationMetrics, EvaluationMetrics]:
        baseline_identity = self.benchmark.evaluation_identity(
            self.agent, baseline_manifest, split.held_in + split.held_out
        )
        logger.info("📊 [Phase 1/5] Evaluating Baseline Harness...")
        if precomputed_baseline is not None and precomputed_identity != baseline_identity:
            if getattr(self.benchmark, "refresh_stale_baseline", False):
                logger.info("   Baseline provenance changed. Re-running held-in and held-out.")
                precomputed_baseline = None
            else:
                raise ValueError("Baseline evidence has missing or incompatible provenance. Run benchmark again.")
        if precomputed_baseline is not None:
            logger.info("   ♻️  Reusing precomputed baseline traces.")
            traces_in = list(precomputed_baseline.get("held_in", []))
            traces_ho = list(precomputed_baseline.get("held_out", []))
        else:
            traces_in = self._run_benchmark_eval(
                harness=baseline_manifest,
                tasks=split.held_in,
                work_base_dir=scratch_dir / "baseline_held_in",
                checkpoint_file=scratch_dir / "baseline_held_in" / "checkpoint.jsonl",
            )
            traces_ho = self._run_benchmark_eval(
                harness=baseline_manifest,
                tasks=split.held_out,
                work_base_dir=scratch_dir / "baseline_held_out",
                checkpoint_file=scratch_dir / "baseline_held_out" / "checkpoint.jsonl",
            )

        self._validate_traces(baseline_manifest, split.held_in, traces_in)
        self._validate_traces(baseline_manifest, split.held_out, traces_ho)
        metrics_in = EvaluationMetrics.from_traces(traces_in)
        metrics_ho = EvaluationMetrics.from_traces(traces_ho)
        logger.info(
            "   Baseline Held-in Pass:  %.1f%% (%d/%d)",
            metrics_in.pass_rate * 100,
            metrics_in.passed_runs,
            metrics_in.total_runs,
        )
        logger.info(
            "   Baseline Held-out Pass: %.1f%% (%d/%d)",
            metrics_ho.pass_rate * 100,
            metrics_ho.passed_runs,
            metrics_ho.total_runs,
        )
        (reports_dir / "baseline_traces.json").write_text(
            json.dumps(
                {
                    "evaluation_identity": baseline_identity,
                    "held_in": self._serialize_traces(traces_in),
                    "held_out": self._serialize_traces(traces_ho),
                    "metrics_in": self._serialize_metrics(metrics_in),
                    "metrics_ho": self._serialize_metrics(metrics_ho),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return traces_in, traces_ho, metrics_in, metrics_ho

    def _generate_round_candidates(
        self,
        round_idx: int,
        round_label: str,
        state: _CycleState,
        evidence: EvidenceBundle,
        max_proposals: int,
        reports_dir: Path,
        approved_candidates: Optional[List[HarnessCandidate]],
    ) -> List[HarnessCandidate]:
        source = "Loading approved candidates" if approved_candidates is not None else "Generating candidates"
        logger.info("\n💡 [Phase 3/5] %s%s...", round_label, source)
        candidates = (
            approved_candidates
            if approved_candidates is not None
            else self.proposer.propose(
                manifest=state.current_manifest,
                evidence=evidence,
                max_proposals=max_proposals,
                traces=state.current_traces_in,
                history=[
                    {key: entry[key] for key in ("round", "candidate_id", "hypothesis", "patches") if key in entry}
                    for entry in state.round_history
                ],
            )
        )
        logger.info("   Generated %d candidate patches.", len(candidates))
        loc_meta = getattr(self.proposer, "last_localization", None)
        if loc_meta:
            logger.info(
                "   Fault Localization: suspect_surfaces=%s, suspect_sections=%s, context_reduction=%s%%",
                loc_meta.get("suspect_surfaces"),
                loc_meta.get("suspect_sections"),
                loc_meta.get("reduction_pct"),
            )
        if self.proposer.last_diagnosis:
            logger.info("   Orchestrator Diagnosis: %s", self.proposer.last_diagnosis)

        (reports_dir / f"round_{round_idx}_proposer.json").write_text(
            json.dumps(
                {
                    "round": round_idx,
                    "proposer_model": self.proposer.proposer_model_name,
                    "localization": loc_meta,
                    "diagnosis": self.proposer.last_diagnosis,
                    "candidates": [asdict(c) for c in candidates],
                    "raw_response": self.proposer.last_raw_response,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return candidates

    def _materialize_candidate(
        self,
        cand: HarnessCandidate,
        current_manifest: HarnessManifest,
        candidates_dir: Path,
    ) -> HarnessManifest:
        validate_patches = getattr(self.agent, "validate_patches", None)
        if validate_patches is not None:
            validate_patches(cand)
        cand_manifest = self.patcher.materialize(
            baseline_manifest=current_manifest,
            candidate=cand,
            output_base_dir=candidates_dir,
        )
        validate_candidate = getattr(self.agent, "validate_candidate", None)
        if validate_candidate is not None:
            validate_candidate(cand_manifest)
        return cand_manifest

    def _fast_screen_candidate(
        self,
        cand: HarnessCandidate,
        cand_manifest: HarnessManifest,
        state: _CycleState,
        split: BenchmarkSplit,
        held_in_by_id: Dict[str, BenchmarkTask],
        cand_runs_dir: Path,
    ) -> Optional[Dict[str, Any]]:
        failed_in_tasks = [
            held_in_by_id[tr.task_id]
            for tr in state.current_traces_in
            if not tr.passed and tr.task_id in held_in_by_id
        ]
        if not failed_in_tasks or len(failed_in_tasks) >= len(split.held_in):
            return None
        logger.info("      ⚡ Stage A Fast Screen on %d failed held-in tasks...", len(failed_in_tasks))
        screen_traces = self._run_benchmark_eval(
            harness=cand_manifest,
            tasks=failed_in_tasks,
            work_base_dir=cand_runs_dir / "held_in",
            checkpoint_file=cand_runs_dir / "held_in" / "checkpoint.jsonl",
        )
        self._validate_traces(cand_manifest, failed_in_tasks, screen_traces)
        fixed_count = sum(1 for tr in screen_traces if tr.passed)
        if fixed_count > 0:
            logger.info(
                "      ✅ Stage A fixed %d/%d failed tasks! "
                "Proceeding to full held-in & held-out verification (reusing Stage A checkpoint).",
                fixed_count,
                len(failed_in_tasks),
            )
            return None
        reason = f"Fast-screen rejected: fixed 0/{len(failed_in_tasks)} failed held-in tasks"
        logger.info("      Gate Decision: REJECTED (%s)", reason)
        self.registry.record_run(
            manifest=cand_manifest,
            parent_version=state.current_manifest.version,
            in_pass=state.current_metrics_in.pass_rate,
            ho_pass=state.current_metrics_ho.pass_rate,
            utility=-1.0,
            hypothesis=cand.hypothesis,
            promoted=False,
        )
        return {"reason": reason, "screen_traces": screen_traces}

    def _evaluate_candidate(
        self,
        cand: HarnessCandidate,
        state: _CycleState,
        ctx: _RoundContext,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]], Optional[Tuple[HarnessCandidate, HarnessManifest, GateResult, List[ExecutionTrace], LineageNode]]]:
        def _reject(reason: str) -> Tuple[Dict[str, Any], Dict[str, Any], None]:
            logger.info("      Gate Decision: REJECTED (%s)", reason)
            entry = {
                "round": ctx.round_idx,
                "candidate_id": cand.candidate_id,
                "hypothesis": cand.hypothesis,
                "patches": [asdict(patch) for patch in cand.patches],
                "accepted": False,
                "reason": reason,
            }
            return entry, dict(entry), None

        try:
            cand_manifest = self._materialize_candidate(cand, state.current_manifest, ctx.candidates_dir)
        except CandidateEvaluationError as exc:
            return _reject(str(exc))
        except (OSError, ValueError, PermissionError, KeyError, TypeError, yaml.YAMLError) as ex:
            logger.warning("      ❌ Failed to materialize patch: %s", ex)
            entry = {
                "round": ctx.round_idx,
                "candidate_id": cand.candidate_id,
                "hypothesis": cand.hypothesis,
                "patches": [asdict(p) for p in cand.patches],
                "status": "materialize_error",
                "error": str(ex),
            }
            return entry, dict(entry), None

        cand_runs_dir = ctx.scratch_dir / f"round_{ctx.round_idx}_cand_{cand.candidate_id}"
        try:
            if ctx.fast_screen_failed_only:
                fast_reject = self._fast_screen_candidate(
                    cand, cand_manifest, state, ctx.split, ctx.held_in_by_id, cand_runs_dir
                )
                if fast_reject is not None:
                    base_hist = {
                        "round": ctx.round_idx,
                        "candidate_id": cand.candidate_id,
                        "hypothesis": cand.hypothesis,
                        "patches": [asdict(p) for p in cand.patches],
                        "accepted": False,
                        "reason": fast_reject["reason"],
                        "delta_held_in": 0.0,
                        "delta_held_out": 0.0,
                    }
                    result_entry = {
                        **base_hist,
                        "utility_score": -1.0,
                        "fast_screen_traces": self._serialize_traces(fast_reject["screen_traces"]),
                    }
                    return result_entry, base_hist, None

            cand_traces_in = self._run_benchmark_eval(
                harness=cand_manifest,
                tasks=ctx.split.held_in,
                work_base_dir=cand_runs_dir / "held_in",
                checkpoint_file=cand_runs_dir / "held_in" / "checkpoint.jsonl",
            )
            cand_traces_ho = self._run_benchmark_eval(
                harness=cand_manifest,
                tasks=ctx.split.held_out,
                work_base_dir=cand_runs_dir / "held_out",
                checkpoint_file=cand_runs_dir / "held_out" / "checkpoint.jsonl",
            )
        except CandidateEvaluationError as exc:
            return _reject(str(exc))

        try:
            self._validate_traces(cand_manifest, ctx.split.held_in, cand_traces_in)
            self._validate_traces(cand_manifest, ctx.split.held_out, cand_traces_ho)
        except ValueError as exc:
            if ctx.approved_candidates is None:
                raise
            return _reject(str(exc))

        return self._score_and_record_candidate(
            cand, cand_manifest, state, ctx, cand_traces_in, cand_traces_ho
        )

    def _score_and_record_candidate(
        self,
        cand: HarnessCandidate,
        cand_manifest: HarnessManifest,
        state: _CycleState,
        ctx: _RoundContext,
        cand_traces_in: List[ExecutionTrace],
        cand_traces_ho: List[ExecutionTrace],
    ) -> Tuple[Dict[str, Any], Dict[str, Any], Optional[Tuple[HarnessCandidate, HarnessManifest, GateResult, List[ExecutionTrace], LineageNode]]]:
        metrics_cand_in = EvaluationMetrics.from_traces(cand_traces_in)
        metrics_cand_ho = EvaluationMetrics.from_traces(cand_traces_ho)
        gate_res = self.gate.evaluate(
            baseline_in=state.current_metrics_in,
            candidate_in=metrics_cand_in,
            baseline_ho=state.current_metrics_ho,
            candidate_ho=metrics_cand_ho,
        )
        logger.info("      Held-in:  %.1f%% (Δ %+.1f%%)", metrics_cand_in.pass_rate * 100, gate_res.delta_held_in * 100)
        logger.info("      Held-out: %.1f%% (Δ %+.1f%%)", metrics_cand_ho.pass_rate * 100, gate_res.delta_held_out * 100)
        logger.info("      Gate Decision: %s (%s)", "ACCEPTED" if gate_res.accepted else "REJECTED", gate_res.reason)

        registry_entry = self.registry.record_run(
            manifest=cand_manifest,
            parent_version=state.current_manifest.version,
            in_pass=metrics_cand_in.pass_rate,
            ho_pass=metrics_cand_ho.pass_rate,
            utility=gate_res.utility_score,
            hypothesis=cand.hypothesis,
            promoted=False,
            metrics=metrics_cand_ho,
            safety_violations=metrics_cand_in.safety_violations + metrics_cand_ho.safety_violations,
            lineage_id=state.current_manifest.harness_id,
        )
        history_entry = {
            "round": ctx.round_idx,
            "candidate_id": cand.candidate_id,
            "hypothesis": cand.hypothesis,
            "patches": [asdict(p) for p in cand.patches],
            "accepted": gate_res.accepted,
            "reason": gate_res.reason,
            "delta_held_in": gate_res.delta_held_in,
            "delta_held_out": gate_res.delta_held_out,
        }
        result_entry = {
            **history_entry,
            "utility_score": gate_res.utility_score,
            "metrics_in": self._serialize_metrics(metrics_cand_in),
            "metrics_ho": self._serialize_metrics(metrics_cand_ho),
            "evaluation_identity": self.benchmark.evaluation_identity(
                self.agent, cand_manifest, ctx.split.held_in + ctx.split.held_out
            ),
            "traces_in": self._serialize_traces(cand_traces_in),
            "traces_ho": self._serialize_traces(cand_traces_ho),
        }
        accepted_tuple = (
            (cand, cand_manifest, gate_res, cand_traces_in, registry_entry)
            if gate_res.accepted
            else None
        )
        return result_entry, history_entry, accepted_tuple

    def _promote_round_winner(
        self,
        accepted_in_round: List[Tuple[HarnessCandidate, HarnessManifest, GateResult, List[ExecutionTrace], LineageNode]],
        state: _CycleState,
        promoted_dir: Path,
    ) -> None:
        accepted_in_round.sort(key=lambda x: x[2].utility_score, reverse=True)
        best_cand, best_manifest, best_gate, best_traces_in, best_entry = accepted_in_round[0]
        state.any_promoted = True
        state.best_cand = best_cand
        state.best_gate = best_gate

        if promoted_dir.exists():
            shutil.rmtree(promoted_dir)
        if best_manifest.base_dir is None:
            raise ValueError(f"Promoted manifest {best_manifest.harness_id} has no base_dir.")
        shutil.copytree(best_manifest.base_dir, promoted_dir)

        state.current_manifest = HarnessManifest.load(promoted_dir / best_manifest.manifest_rel_path)
        state.current_manifest.base_dir = promoted_dir
        self.registry.mark_promoted(best_entry)
        state.current_traces_in = best_traces_in
        state.current_metrics_in = best_gate.metrics_candidate_in
        state.current_metrics_ho = best_gate.metrics_candidate_ho

    def _write_cycle_summary(
        self,
        reports_dir: Path,
        promoted_dir: Path,
        baseline_manifest: HarnessManifest,
        metrics_baseline_in: EvaluationMetrics,
        metrics_baseline_ho: EvaluationMetrics,
        state: _CycleState,
        cycle_start: float,
    ) -> Dict[str, Any]:
        logger.info("\n🏆 [Phase 5/5] Promotion & Lineage Update...")
        duration = time.time() - cycle_start
        if not state.any_promoted or state.best_cand is None or state.best_gate is None:
            logger.info("   ⚠️ No candidate passed the non-regression gate. Retaining baseline.")
            summary_payload = {
                "status": "no_promotion",
                "baseline_metrics_in": self._serialize_metrics(metrics_baseline_in),
                "baseline_metrics_ho": self._serialize_metrics(metrics_baseline_ho),
                "rounds": state.round_history,
                "duration_seconds": round(duration, 2),
            }
            (reports_dir / "summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
            return {
                "status": "no_promotion",
                "promoted_manifest": baseline_manifest,
                "metrics_in": metrics_baseline_in,
                "metrics_ho": metrics_baseline_ho,
            }

        overall_delta_in = state.current_metrics_in.pass_rate - metrics_baseline_in.pass_rate
        overall_delta_ho = state.current_metrics_ho.pass_rate - metrics_baseline_ho.pass_rate
        summary_payload = {
            "status": "promoted",
            "candidate_id": state.best_cand.candidate_id,
            "promoted_dir": str(promoted_dir),
            "baseline_metrics_in": self._serialize_metrics(metrics_baseline_in),
            "baseline_metrics_ho": self._serialize_metrics(metrics_baseline_ho),
            "promoted_metrics_in": self._serialize_metrics(state.current_metrics_in),
            "promoted_metrics_ho": self._serialize_metrics(state.current_metrics_ho),
            "delta_held_in": overall_delta_in,
            "delta_held_out": overall_delta_ho,
            "utility_score": state.best_gate.utility_score,
            "rounds": state.round_history,
            "duration_seconds": round(duration, 2),
        }
        (reports_dir / "summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
        logger.info("\n🎉 SUCCESS! Promoted new harness to separate directory:")
        logger.info("   Location: %s", promoted_dir)
        logger.info("   Held-in:  %.1f%% -> %.1f%%", metrics_baseline_in.pass_rate * 100, state.current_metrics_in.pass_rate * 100)
        logger.info("   Held-out: %.1f%% -> %.1f%%", metrics_baseline_ho.pass_rate * 100, state.current_metrics_ho.pass_rate * 100)
        logger.info("   Cycle duration: %.1fs", duration)
        return {
            "status": "promoted",
            "candidate_id": state.best_cand.candidate_id,
            "promoted_manifest": state.current_manifest,
            "promoted_dir": str(promoted_dir),
            "delta_held_in": overall_delta_in,
            "delta_held_out": overall_delta_ho,
            "utility_score": state.best_gate.utility_score,
        }

    def run_optimization_cycle(
        self,
        baseline_manifest: HarnessManifest,
        max_proposals: int = 3,
        max_rounds: int = 1,
        precomputed_baseline: Optional[Dict[str, List[ExecutionTrace]]] = None,
        fast_screen_failed_only: bool = False,
        precomputed_identity: Optional[str] = None,
        approved_candidates: Optional[List[HarnessCandidate]] = None,
    ) -> Dict[str, Any]:
        cycle_start = time.time()
        if approved_candidates is not None:
            max_rounds = 1
            max_proposals = len(approved_candidates)
            fast_screen_failed_only = False
        if self._explicit_gate is None:
            self.gate = self._load_gate_from_manifest(baseline_manifest) or RegressionGate()

        logger.info("\n==================================================")
        logger.info("🚀 Starting Harness Optimization Cycle")
        logger.info("Target Agent: %s", self.agent.__class__.__name__)
        logger.info("Target Model: %s", baseline_manifest.model_profile.model_name)
        logger.info("Baseline Harness: %s (%s)", baseline_manifest.harness_id, baseline_manifest.version)
        logger.info("Proposer Model: %s", self.proposer.proposer_model_name)
        logger.info("Rounds: %d | Max Proposals/Round: %d", max_rounds, max_proposals)
        logger.info("Output Directory (Isolated): %s", self.output_dir)
        logger.info("==================================================\n")

        split: BenchmarkSplit = self.benchmark.get_split()
        task_ids = [task.task_id for task in split.held_in + split.held_out + split.untouched_audit]
        if not split.held_in or not split.held_out or len(task_ids) != len(set(task_ids)):
            raise ValueError("Optimization requires nonempty, disjoint splits with unique task IDs.")

        scratch_dir = self.output_dir / "workspace_runs"
        scratch_dir.mkdir(parents=True, exist_ok=True)
        reports_dir = self.output_dir / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)

        traces_baseline_in, _, metrics_baseline_in, metrics_baseline_ho = self._resolve_baseline(
            baseline_manifest, split, scratch_dir, reports_dir, precomputed_baseline, precomputed_identity
        )
        state = _CycleState(
            current_manifest=baseline_manifest,
            current_traces_in=traces_baseline_in,
            current_metrics_in=metrics_baseline_in,
            current_metrics_ho=metrics_baseline_ho,
            round_history=[],
        )
        candidates_dir = self.output_dir / "candidates" / uuid4().hex
        candidates_dir.mkdir(parents=True, exist_ok=True)
        promoted_dir = self.output_dir / "promoted_harness"
        held_in_by_id = {t.task_id: t for t in split.held_in}

        for round_idx in range(1, max(1, max_rounds) + 1):
            round_label = f"[Round {round_idx}/{max_rounds}] " if max_rounds > 1 else ""
            logger.info("\n🔍 [Phase 2/5] %sMining Failure Patterns from Traces...", round_label)
            evidence: EvidenceBundle = self.miner.analyze(state.current_traces_in)
            logger.info("%s", evidence.summary())

            if not evidence.clusters and approved_candidates is None:
                if round_idx == 1:
                    logger.info("✨ Baseline already achieved 100%% on held-in split! No failures to optimize.")
                    summary_payload = {
                        "status": "perfect_baseline",
                        "baseline_metrics_in": self._serialize_metrics(metrics_baseline_in),
                        "baseline_metrics_ho": self._serialize_metrics(metrics_baseline_ho),
                        "rounds": state.round_history,
                        "duration_seconds": round(time.time() - cycle_start, 2),
                    }
                    (reports_dir / "summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
                    return {
                        "status": "perfect_baseline",
                        "promoted_manifest": baseline_manifest,
                        "metrics_in": metrics_baseline_in,
                        "metrics_ho": metrics_baseline_ho,
                    }
                logger.info("✨ Current promoted harness achieved 100%% on held-in split! Stopping early.")
                break

            candidates = self._generate_round_candidates(
                round_idx, round_label, state, evidence, max_proposals, reports_dir, approved_candidates
            )
            logger.info("\n🧪 [Phase 4/5] %sMaterializing and Screening Candidates...", round_label)
            accepted_in_round: List[Tuple[HarnessCandidate, HarnessManifest, GateResult, List[ExecutionTrace], LineageNode]] = []
            round_results: List[Dict[str, Any]] = []
            seen_ids: set[str] = set()

            ctx = _RoundContext(
                round_idx=round_idx,
                split=split,
                held_in_by_id=held_in_by_id,
                candidates_dir=candidates_dir,
                scratch_dir=scratch_dir,
                fast_screen_failed_only=fast_screen_failed_only,
                approved_candidates=approved_candidates,
            )
            for cand in candidates:
                if not cand.candidate_id or any(
                    not (char.isascii() and (char.isalnum() or char in "_-.")) for char in cand.candidate_id
                ):
                    logger.info("   Skipping invalid candidate ID: %r", cand.candidate_id)
                    continue
                if cand.candidate_id in seen_ids:
                    logger.info("   Skipping duplicate candidate ID: %s", cand.candidate_id)
                    continue
                seen_ids.add(cand.candidate_id)
                logger.info("\n   -> Candidate [%s]: %s", cand.candidate_id, cand.hypothesis)
                res_entry, hist_entry, accepted_item = self._evaluate_candidate(cand, state, ctx)
                if res_entry is not None:
                    round_results.append(res_entry)
                if hist_entry is not None:
                    state.round_history.append(hist_entry)
                if accepted_item is not None:
                    accepted_in_round.append(accepted_item)

            (reports_dir / f"round_{round_idx}_results.json").write_text(
                json.dumps(round_results, indent=2), encoding="utf-8"
            )
            if accepted_in_round:
                self._promote_round_winner(accepted_in_round, state, promoted_dir)

        return self._write_cycle_summary(
            reports_dir, promoted_dir, baseline_manifest, metrics_baseline_in,
            metrics_baseline_ho, state, cycle_start,
        )
