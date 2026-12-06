"""Tool handlers for the Harness Evolution MCP Server."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

from harness_tune.agents.pi_agent import PiCodingAgent
from harness_tune.benchmarks.base import AbstractBenchmark
from harness_tune.benchmarks.swe_bench import SWEBenchAdapter
from harness_tune.benchmarks.terminal_bench import TerminalBenchAdapter
from harness_tune.benchmarks.terminal_bench2_docker import trace_from_dict
from harness_tune.core.agy_client import AgyCliClient, DEFAULT_AGY_MODEL
from harness_tune.core.failure_miner import FailureMiner
from harness_tune.core.io_utils import validate_task_id
from harness_tune.core.manifest import HarnessManifest
from harness_tune.core.patcher import IsolatedPatcher
from harness_tune.core.proposer import DeclarativePatch, DedicatedProposer, HarnessCandidate
from harness_tune.core.regression_gate import EvaluationMetrics, RegressionGate
from harness_tune.core.rollout import RolloutSLO
from harness_tune.core.trace import ExecutionTrace
from harness_tune.mcp.store import ControlPlaneStore


def handle_trace_submit(store: ControlPlaneStore, args: Dict[str, Any]) -> Dict[str, Any]:
    raw_traces = args.get("traces")
    if raw_traces is None and isinstance(args.get("trace"), dict):
        raw_traces = [args["trace"]]
    if not isinstance(raw_traces, list) or not raw_traces:
        raise ValueError("trace.submit requires a non-empty 'traces' list or 'trace' object.")

    run_id = str(args.get("run_id") or f"run_{uuid4().hex[:12]}")
    validate_task_id(run_id)
    traces = [trace_from_dict(item) for item in raw_traces]
    payload = {
        "run_id": run_id,
        "count": len(traces),
        "traces": [asdict(t) for t in traces],
    }
    store.save_traces(run_id, payload)
    return {"run_id": run_id, "count": len(traces), "resource_uri": f"trace://{run_id}"}


def _collect_traces(store: ControlPlaneStore, run_ids: Any) -> List[ExecutionTrace]:
    selected_ids = list(run_ids) if isinstance(run_ids, list) and run_ids else store.list_run_ids()
    if not selected_ids:
        raise ValueError("No traces found in control plane store.")
    traces: List[ExecutionTrace] = []
    for rid in selected_ids:
        doc = store.load_traces(str(rid))
        traces.extend(trace_from_dict(item) for item in doc.get("traces", []))
    return traces


def handle_failures_mine(store: ControlPlaneStore, args: Dict[str, Any]) -> Dict[str, Any]:
    traces = _collect_traces(store, args.get("run_ids"))
    evidence = FailureMiner().analyze(traces)
    uris: List[str] = []
    clusters_out: List[Dict[str, Any]] = []
    for cluster in evidence.clusters:
        cluster_dict = asdict(cluster)
        store.save_failure_cluster(cluster.cluster_id, cluster_dict)
        uris.append(f"failure://{cluster.cluster_id}")
        clusters_out.append(cluster_dict)
    return {
        "total_runs": evidence.total_runs,
        "failed_runs": evidence.failed_runs,
        "clusters": clusters_out,
        "resource_uris": uris,
        "summary": evidence.summary(),
    }


def handle_candidate_propose(store: ControlPlaneStore, args: Dict[str, Any]) -> Dict[str, Any]:
    manifest_path = args.get("manifest_path")
    if not isinstance(manifest_path, str) or not manifest_path:
        raise ValueError("candidate.propose requires 'manifest_path'.")
    manifest = HarnessManifest.load(manifest_path)
    store.register_harness(manifest)
    traces = _collect_traces(store, args.get("run_ids"))
    evidence = FailureMiner().analyze(traces)
    if not evidence.clusters:
        return {"candidates": [], "diagnosis": "No failures to optimize.", "localization": None}

    orchestrator = str(args.get("orchestrator") or "heuristic")
    proposer_model = str(args.get("proposer_model") or DEFAULT_AGY_MODEL)
    llm_caller = AgyCliClient(default_model=proposer_model).as_llm_caller() if orchestrator == "agy" else None
    proposer = DedicatedProposer(
        proposer_model_name=proposer_model if orchestrator == "agy" else "heuristic",
        llm_caller=llm_caller,
        allow_heuristic_fallback=bool(args.get("allow_heuristic_fallback", True)),
    )
    candidates = proposer.propose(
        manifest=manifest,
        evidence=evidence,
        max_proposals=int(args.get("max_proposals", 3)),
        traces=traces,
    )
    return {
        "candidates": [asdict(cand) for cand in candidates],
        "diagnosis": proposer.last_diagnosis,
        "localization": proposer.last_localization,
    }


def _resolve_materialized_output_dir(store: ControlPlaneStore, raw_output_dir: Any) -> Path:
    if raw_output_dir is None:
        base = store.candidates_dir
    else:
        base = Path(str(raw_output_dir)).resolve()
        if not base.is_relative_to(store.state_dir.resolve()):
            raise PermissionError("output_dir must reside inside the MCP control plane state_dir.")
    isolated_dir = base / f"mat_{uuid4().hex[:10]}"
    isolated_dir.mkdir(parents=True, exist_ok=True)
    return isolated_dir


def handle_candidate_materialize(store: ControlPlaneStore, args: Dict[str, Any]) -> Dict[str, Any]:
    manifest_path = args.get("manifest_path")
    if not isinstance(manifest_path, str) or not manifest_path:
        raise ValueError("candidate.materialize requires 'manifest_path'.")
    baseline = HarnessManifest.load(manifest_path)
    store.register_harness(baseline)

    raw_cand = args.get("candidate")
    if not isinstance(raw_cand, dict):
        raise ValueError("candidate.materialize requires a 'candidate' object.")
    raw_patches = raw_cand.get("patches")
    if not isinstance(raw_patches, list) or not raw_patches:
        raise ValueError("candidate.materialize requires at least one patch.")
    patches = [DeclarativePatch(**p) for p in raw_patches]
    candidate = HarnessCandidate(
        candidate_id=str(raw_cand["candidate_id"]),
        target_model=str(raw_cand.get("target_model") or baseline.model_profile.model_name),
        hypothesis=str(raw_cand.get("hypothesis") or "MCP materialized candidate"),
        evidence_cluster=str(raw_cand.get("evidence_cluster") or "FC_GENERAL_LOGIC"),
        patches=patches,
        expected_gain=str(raw_cand.get("expected_gain") or "pass_rate"),
        regression_risk=str(raw_cand.get("regression_risk") or "low"),
    )

    out_base = _resolve_materialized_output_dir(store, args.get("output_dir"))
    materialized = IsolatedPatcher(excluded_root=store.state_dir).materialize(baseline, candidate, out_base)
    if not materialized.base_dir or not materialized.manifest_rel_path:
        raise ValueError("Materialized manifest is missing base_dir or manifest_rel_path.")
    store.register_harness(materialized)
    return {
        "harness_id": materialized.harness_id,
        "version": materialized.version,
        "base_dir": str(materialized.base_dir),
        "manifest_path": str(materialized.base_dir / materialized.manifest_rel_path),
        "resource_uri": f"harness://{materialized.harness_id}/{materialized.version}",
    }


def _build_mcp_adapter(args: Dict[str, Any]) -> Tuple[str, AbstractBenchmark]:
    benchmark_name = str(args.get("benchmark") or "terminal_bench")
    timeout_sec = int(args.get("timeout_sec", 180))
    limit = int(args["limit"]) if args.get("limit") is not None else None
    raw_ids = args.get("task_ids")
    task_ids = [str(x) for x in raw_ids] if isinstance(raw_ids, list) else None
    dataset_path = str(args["dataset_path"]) if args.get("dataset_path") else None
    repos_dir = str(args["repos_dir"]) if args.get("repos_dir") else None

    if benchmark_name == "terminal_bench":
        return benchmark_name, TerminalBenchAdapter(
            tasks_file=dataset_path, timeout_sec=timeout_sec, limit=limit, task_ids=task_ids
        )
    if benchmark_name == "swe_bench":
        return benchmark_name, SWEBenchAdapter(
            dataset_path=dataset_path,
            timeout_sec=timeout_sec,
            limit=limit,
            task_ids=task_ids,
            repos_dir=repos_dir,
        )
    raise ValueError(f"Unsupported benchmark for MCP run: {benchmark_name!r}")


def handle_benchmark_run(store: ControlPlaneStore, args: Dict[str, Any]) -> Dict[str, Any]:
    manifest_path = args.get("manifest_path")
    if not isinstance(manifest_path, str) or not manifest_path:
        raise ValueError("benchmark.run requires 'manifest_path'.")
    manifest = HarnessManifest.load(manifest_path)
    store.register_harness(manifest)

    benchmark_name, adapter = _build_mcp_adapter(args)
    agent_mode = str(args.get("agent_mode") or "simulated")
    split_choice = str(args.get("split") or "both")
    split = adapter.get_split()
    agent = PiCodingAgent(mode=agent_mode, provider=manifest.model_profile.provider)
    exp_id = str(args.get("experiment_id") or f"exp_{uuid4().hex[:12]}")
    validate_task_id(exp_id)
    work_dir = store.work_dir / exp_id

    traces_in = (
        adapter.run_evaluation(agent, manifest, split.held_in, str(work_dir / "held_in"))
        if split_choice in {"held_in", "both"} and split.held_in
        else []
    )
    traces_ho = (
        adapter.run_evaluation(agent, manifest, split.held_out, str(work_dir / "held_out"))
        if split_choice in {"held_out", "both"} and split.held_out
        else []
    )
    all_traces = traces_in + traces_ho
    run_id = f"run_{exp_id}"
    store.save_traces(run_id, {"run_id": run_id, "count": len(all_traces), "traces": [asdict(t) for t in all_traces]})

    metrics_in = asdict(EvaluationMetrics.from_traces(traces_in))
    metrics_ho = asdict(EvaluationMetrics.from_traces(traces_ho))
    resolved_manifest_path = (
        str((manifest.base_dir / manifest.manifest_rel_path).resolve())
        if manifest.base_dir and manifest.manifest_rel_path
        else str(Path(manifest_path).resolve())
    )
    store.save_eval(
        exp_id,
        {
            "experiment_id": exp_id,
            "harness_id": manifest.harness_id,
            "version": manifest.version,
            "manifest_path": resolved_manifest_path,
            "benchmark": benchmark_name,
            "trace_run_id": run_id,
            "metrics_in": metrics_in,
            "metrics_ho": metrics_ho,
            "traces_in": [asdict(t) for t in traces_in],
            "traces_ho": [asdict(t) for t in traces_ho],
        },
    )
    return {
        "experiment_id": exp_id,
        "eval_uri": f"eval://{exp_id}",
        "trace_uri": f"trace://{run_id}",
        "metrics_in": metrics_in,
        "metrics_ho": metrics_ho,
    }


def _gate_from_args(args: Dict[str, Any]) -> RegressionGate:
    return RegressionGate(
        non_regression_margin=float(args.get("non_regression_margin", 0.0)),
        w_tools=float(args.get("w_tools", 0.0)),
        confidence_level=float(args.get("confidence_level", 0.95)),
        bootstrap_resamples=int(args.get("bootstrap_resamples", 2000)),
    )


def handle_candidate_compare(store: ControlPlaneStore, args: Dict[str, Any]) -> Dict[str, Any]:
    base_id = str(args.get("baseline_experiment_id") or "")
    cand_id = str(args.get("candidate_experiment_id") or "")
    if not base_id or not cand_id:
        raise ValueError("candidate.compare requires 'baseline_experiment_id' and 'candidate_experiment_id'.")
    base_eval = store.load_eval(base_id)
    cand_eval = store.load_eval(cand_id)
    return _gate_from_args(args).compare_traces(
        [trace_from_dict(t) for t in base_eval.get("traces_in", [])],
        [trace_from_dict(t) for t in cand_eval.get("traces_in", [])],
        [trace_from_dict(t) for t in base_eval.get("traces_ho", [])],
        [trace_from_dict(t) for t in cand_eval.get("traces_ho", [])],
        seed=int(args.get("seed", 42)),
    )


def _verify_promotion_gate(
    store: ControlPlaneStore,
    args: Dict[str, Any],
    harness_id: str,
    version: str,
    branch: str,
) -> Tuple[str, EvaluationMetrics, EvaluationMetrics, float]:
    base_exp = args.get("baseline_experiment_id")
    cand_exp = args.get("candidate_experiment_id")
    explicit_lineage = str(args["lineage_id"]) if args.get("lineage_id") else None

    if not base_exp or not cand_exp:
        lineage_id = explicit_lineage or harness_id
        if bool(args.get("allow_initial_baseline", False)) and store.registry.get_latest_promoted(
            branch=branch, harness_id=lineage_id
        ) is None:
            empty = EvaluationMetrics(0.0, 0, 0, 0.0, 0.0, 0.0)
            return lineage_id, empty, empty, 0.0
        raise ValueError(
            "candidate.promote requires both 'baseline_experiment_id' and 'candidate_experiment_id' "
            "(or allow_initial_baseline=true when no active baseline exists)."
        )

    base_eval = store.load_eval(str(base_exp))
    cand_eval = store.load_eval(str(cand_exp))
    if cand_eval.get("harness_id") != harness_id or cand_eval.get("version") != version:
        raise ValueError(
            f"Candidate experiment {cand_exp!r} belongs to "
            f"{cand_eval.get('harness_id')}/{cand_eval.get('version')}, expected {harness_id}/{version}."
        )
    comparison = handle_candidate_compare(
        store,
        {**args, "baseline_experiment_id": str(base_exp), "candidate_experiment_id": str(cand_exp)},
    )
    if not comparison["accepted"]:
        raise ValueError(f"Promotion denied by regression gate: {comparison['reason']}")

    lineage_id = explicit_lineage or str(base_eval.get("harness_id") or harness_id)
    metrics_in = EvaluationMetrics(**cand_eval["metrics_in"])
    metrics_ho = EvaluationMetrics(**cand_eval["metrics_ho"])
    return lineage_id, metrics_in, metrics_ho, float(comparison["utility_score"])


def _start_canary_rollout(
    store: ControlPlaneStore,
    args: Dict[str, Any],
    lineage_id: str,
    version: str,
    branch: str,
    metrics_ho: EvaluationMetrics,
) -> Dict[str, Any]:
    current = store.registry.get_latest_promoted(branch=branch, harness_id=lineage_id)
    stable_version = str(args.get("stable_version") or (current.version if current else "baseline"))
    slo_cfg = args.get("slo") if isinstance(args.get("slo"), dict) else {}
    slo = RolloutSLO(
        min_pass_rate=float(slo_cfg.get("min_pass_rate", metrics_ho.pass_rate)),
        max_latency_ms=float(slo_cfg["max_latency_ms"]) if slo_cfg.get("max_latency_ms") is not None else None,
        max_cost_usd=float(slo_cfg["max_cost_usd"]) if slo_cfg.get("max_cost_usd") is not None else None,
        max_safety_violations=int(slo_cfg.get("max_safety_violations", 0)),
    )
    canary_state = store.rollout.start_canary(
        harness_id=lineage_id,
        stable_version=stable_version,
        canary_version=version,
        slo=slo,
        branch=branch,
    )
    return {
        "promoted": False,
        "canary": asdict(canary_state),
        "resource_uri": f"lineage://{lineage_id}",
    }


def _handle_canary_action(store: ControlPlaneStore, args: Dict[str, Any], harness_id: str) -> Optional[Dict[str, Any]]:
    action = args.get("canary_action")
    if action is None or action == "start":
        return None
    if action == "route":
        if store.rollout.state is None:
            raise ValueError("No active rollout state initialized.")
        request_key = str(args.get("request_key") or "default")
        routed = store.rollout.route_traffic(request_key)
        return {
            "action": "routed",
            "version": routed,
            "traffic_pct": store.rollout.state.traffic_pct,
            "status": store.rollout.state.status,
            "resource_uri": f"lineage://{store.rollout.state.harness_id}",
        }
    if action == "advance":
        exp_id = args.get("experiment_id")
        if exp_id:
            eval_doc = store.load_eval(str(exp_id))
            metrics = EvaluationMetrics(**eval_doc["metrics_ho"])
        elif isinstance(args.get("slo"), dict) and "pass_rate" in args["slo"]:
            metrics = EvaluationMetrics(
                pass_rate=float(args["slo"]["pass_rate"]),
                total_runs=int(args["slo"].get("total_runs", 1)),
                passed_runs=int(args["slo"].get("passed_runs", 1)),
                avg_tokens=0.0,
                avg_latency_ms=float(args["slo"].get("avg_latency_ms", 0.0)),
                total_cost_usd=float(args["slo"].get("total_cost_usd", 0.0)),
                safety_violations=int(args["slo"].get("safety_violations", 0)),
            )
        else:
            raise ValueError("canary_action='advance' requires 'experiment_id'.")
        outcome = store.rollout.evaluate_and_advance(metrics, registry=store.registry)
        lineage_target = store.rollout.state.harness_id if store.rollout.state else harness_id
        return {**outcome, "resource_uri": f"lineage://{lineage_target}"}
    raise ValueError(f"Unsupported canary_action: {action!r}")


def handle_candidate_promote(store: ControlPlaneStore, args: Dict[str, Any]) -> Dict[str, Any]:
    harness_id = str(args.get("harness_id") or "")
    version = str(args.get("version") or "")
    if not harness_id or not version:
        raise ValueError("candidate.promote requires 'harness_id' and 'version'.")

    canary_result = _handle_canary_action(store, args, harness_id)
    if canary_result is not None:
        return canary_result

    branch = str(args.get("branch") or "main")
    manifest = store.resolve_harness(harness_id, version)
    lineage_id, metrics_in, metrics_ho, utility = _verify_promotion_gate(
        store, args, harness_id, version, branch
    )
    if store.registry.find_version(version, harness_id=lineage_id) is None:
        store.registry.record_run(
            manifest=manifest,
            parent_version=args.get("parent_version"),
            in_pass=metrics_in.pass_rate,
            ho_pass=metrics_ho.pass_rate,
            utility=utility,
            hypothesis=str(args.get("hypothesis") or "Promoted via MCP control plane"),
            promoted=False,
            metrics=metrics_ho,
            safety_violations=metrics_in.safety_violations + metrics_ho.safety_violations,
            branch=branch,
            lineage_id=lineage_id,
        )

    if bool(args.get("canary", False)):
        return _start_canary_rollout(store, args, lineage_id, version, branch, metrics_ho)

    node = store.registry.promote_version(version, branch=branch, harness_id=lineage_id)
    return {
        "promoted": True,
        "node": asdict(node),
        "resource_uri": f"lineage://{lineage_id}",
    }


def handle_candidate_rollback(store: ControlPlaneStore, args: Dict[str, Any]) -> Dict[str, Any]:
    harness_id = str(args.get("harness_id") or "")
    if not harness_id:
        raise ValueError("candidate.rollback requires 'harness_id'.")
    branch = str(args.get("branch") or "main")
    target_version = str(args["target_version"]) if args.get("target_version") else None
    restored, rolled_back = store.registry.rollback(
        target_version=target_version, branch=branch, harness_id=harness_id
    )
    if store.rollout.state is not None and store.rollout.state.harness_id == harness_id:
        store.rollout.force_rollback(reason=str(args.get("reason") or "mcp_rollback"))
    return {
        "restored_version": restored.version,
        "rolled_back_version": rolled_back.version if rolled_back else None,
        "branch": branch,
        "resource_uri": f"lineage://{harness_id}",
    }
