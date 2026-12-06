"""Tool handlers for the Harness Evolution MCP Server."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List
from uuid import uuid4

from harness_tune.agents.pi_agent import PiCodingAgent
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
    llm_caller = None
    if orchestrator == "agy":
        llm_caller = AgyCliClient(default_model=proposer_model).as_llm_caller()

    proposer = DedicatedProposer(
        proposer_model_name=proposer_model if orchestrator == "agy" else "heuristic",
        llm_caller=llm_caller,
        allow_heuristic_fallback=bool(args.get("allow_heuristic_fallback", True)),
    )
    max_proposals = int(args.get("max_proposals", 3))
    candidates = proposer.propose(
        manifest=manifest,
        evidence=evidence,
        max_proposals=max_proposals,
        traces=traces,
    )
    return {
        "candidates": [asdict(cand) for cand in candidates],
        "diagnosis": proposer.last_diagnosis,
        "localization": proposer.last_localization,
    }


def handle_candidate_materialize(store: ControlPlaneStore, args: Dict[str, Any]) -> Dict[str, Any]:
    manifest_path = args.get("manifest_path")
    if not isinstance(manifest_path, str) or not manifest_path:
        raise ValueError("candidate.materialize requires 'manifest_path'.")
    baseline = HarnessManifest.load(manifest_path)
    store.register_harness(baseline)

    raw_cand = args.get("candidate")
    if not isinstance(raw_cand, dict):
        raise ValueError("candidate.materialize requires a 'candidate' object.")
    patches = [DeclarativePatch(**p) for p in raw_cand.get("patches", [])]
    if not patches:
        raise ValueError("candidate.materialize requires at least one patch.")
    candidate = HarnessCandidate(
        candidate_id=str(raw_cand["candidate_id"]),
        target_model=str(raw_cand.get("target_model") or baseline.model_profile.model_name),
        hypothesis=str(raw_cand.get("hypothesis") or "MCP materialized candidate"),
        evidence_cluster=str(raw_cand.get("evidence_cluster") or "FC_GENERAL_LOGIC"),
        patches=patches,
        expected_gain=str(raw_cand.get("expected_gain") or "pass_rate"),
        regression_risk=str(raw_cand.get("regression_risk") or "low"),
    )

    out_base = Path(str(args["output_dir"])).resolve() if args.get("output_dir") else store.candidates_dir
    patcher = IsolatedPatcher(excluded_root=store.state_dir)
    materialized = patcher.materialize(baseline, candidate, out_base)
    store.register_harness(materialized)
    assert materialized.base_dir is not None and materialized.manifest_rel_path is not None
    return {
        "harness_id": materialized.harness_id,
        "version": materialized.version,
        "base_dir": str(materialized.base_dir),
        "manifest_path": str(materialized.base_dir / materialized.manifest_rel_path),
        "resource_uri": f"harness://{materialized.harness_id}/{materialized.version}",
    }


def handle_benchmark_run(store: ControlPlaneStore, args: Dict[str, Any]) -> Dict[str, Any]:
    manifest_path = args.get("manifest_path")
    if not isinstance(manifest_path, str) or not manifest_path:
        raise ValueError("benchmark.run requires 'manifest_path'.")
    manifest = HarnessManifest.load(manifest_path)
    store.register_harness(manifest)

    benchmark_name = str(args.get("benchmark") or "terminal_bench")
    agent_mode = str(args.get("agent_mode") or "simulated")
    split_choice = str(args.get("split") or "both")
    timeout_sec = int(args.get("timeout_sec", 180))
    limit = int(args["limit"]) if args.get("limit") is not None else None
    raw_ids = args.get("task_ids")
    task_ids = [str(x) for x in raw_ids] if isinstance(raw_ids, list) else None
    dataset_path = str(args["dataset_path"]) if args.get("dataset_path") else None

    if benchmark_name == "terminal_bench":
        adapter = TerminalBenchAdapter(
            tasks_file=dataset_path, timeout_sec=timeout_sec, limit=limit, task_ids=task_ids
        )
    elif benchmark_name == "swe_bench":
        adapter = SWEBenchAdapter(
            dataset_path=dataset_path, timeout_sec=timeout_sec, limit=limit, task_ids=task_ids
        )
    else:
        raise ValueError(f"Unsupported benchmark for MCP run: {benchmark_name!r}")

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
    eval_payload = {
        "experiment_id": exp_id,
        "harness_id": manifest.harness_id,
        "version": manifest.version,
        "manifest_path": str((manifest.base_dir / manifest.manifest_rel_path).resolve())
        if manifest.base_dir and manifest.manifest_rel_path
        else str(Path(manifest_path).resolve()),
        "benchmark": benchmark_name,
        "trace_run_id": run_id,
        "metrics_in": metrics_in,
        "metrics_ho": metrics_ho,
        "traces_in": [asdict(t) for t in traces_in],
        "traces_ho": [asdict(t) for t in traces_ho],
    }
    store.save_eval(exp_id, eval_payload)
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
    gate = _gate_from_args(args)
    return gate.compare_traces(
        [trace_from_dict(t) for t in base_eval.get("traces_in", [])],
        [trace_from_dict(t) for t in cand_eval.get("traces_in", [])],
        [trace_from_dict(t) for t in base_eval.get("traces_ho", [])],
        [trace_from_dict(t) for t in cand_eval.get("traces_ho", [])],
        seed=int(args.get("seed", 42)),
    )


def handle_candidate_promote(store: ControlPlaneStore, args: Dict[str, Any]) -> Dict[str, Any]:
    harness_id = str(args.get("harness_id") or "")
    version = str(args.get("version") or "")
    if not harness_id or not version:
        raise ValueError("candidate.promote requires 'harness_id' and 'version'.")
    branch = str(args.get("branch") or "main")
    manifest = store.resolve_harness(harness_id, version)

    base_exp = args.get("baseline_experiment_id")
    cand_exp = args.get("candidate_experiment_id")
    metrics_in = EvaluationMetrics(0.0, 0, 0, 0.0, 0.0, 0.0)
    metrics_ho = EvaluationMetrics(0.0, 0, 0, 0.0, 0.0, 0.0)
    utility = 0.0
    if base_exp and cand_exp:
        comparison = handle_candidate_compare(
            store,
            {**args, "baseline_experiment_id": str(base_exp), "candidate_experiment_id": str(cand_exp)},
        )
        if not comparison["accepted"]:
            raise ValueError(f"Promotion denied by regression gate: {comparison['reason']}")
        cand_eval = store.load_eval(str(cand_exp))
        metrics_in = EvaluationMetrics(**cand_eval["metrics_in"])
        metrics_ho = EvaluationMetrics(**cand_eval["metrics_ho"])
        utility = float(comparison["utility_score"])

    if store.registry._find_version(version) is None:
        store.registry.record_run(
            manifest=manifest,
            parent_version=args.get("parent_version"),
            in_pass=metrics_in.pass_rate,
            ho_pass=metrics_ho.pass_rate,
            utility=utility,
            hypothesis=str(args.get("hypothesis") or "Promoted via MCP control plane"),
            promoted=False,
            avg_latency_ms=metrics_ho.avg_latency_ms,
            total_cost_usd=metrics_ho.total_cost_usd,
            avg_tool_calls=metrics_ho.avg_tool_calls,
            safety_violations=metrics_in.safety_violations + metrics_ho.safety_violations,
            branch=branch,
        )

    if bool(args.get("canary", False)):
        current = store.registry.get_latest_promoted(branch=branch)
        stable_version = str(args.get("stable_version") or (current.version if current else "baseline"))
        slo_cfg = args.get("slo") if isinstance(args.get("slo"), dict) else {}
        slo = RolloutSLO(
            min_pass_rate=float(slo_cfg.get("min_pass_rate", metrics_ho.pass_rate)),
            max_latency_ms=float(slo_cfg["max_latency_ms"]) if slo_cfg.get("max_latency_ms") is not None else None,
            max_cost_usd=float(slo_cfg["max_cost_usd"]) if slo_cfg.get("max_cost_usd") is not None else None,
            max_safety_violations=int(slo_cfg.get("max_safety_violations", 0)),
        )
        canary_state = store.rollout.start_canary(
            harness_id=harness_id,
            stable_version=stable_version,
            canary_version=version,
            slo=slo,
            branch=branch,
        )
        return {
            "promoted": False,
            "canary": asdict(canary_state),
            "resource_uri": f"lineage://{harness_id}",
        }

    node = store.registry.promote_version(version, branch=branch)
    return {
        "promoted": True,
        "node": asdict(node),
        "resource_uri": f"lineage://{harness_id}",
    }


def handle_candidate_rollback(store: ControlPlaneStore, args: Dict[str, Any]) -> Dict[str, Any]:
    harness_id = str(args.get("harness_id") or "")
    if not harness_id:
        raise ValueError("candidate.rollback requires 'harness_id'.")
    branch = str(args.get("branch") or "main")
    target_version = str(args["target_version"]) if args.get("target_version") else None
    restored, rolled_back = store.registry.rollback(target_version=target_version, branch=branch)
    if store.rollout.state is not None:
        store.rollout.force_rollback(reason=str(args.get("reason") or "mcp_rollback"))
    return {
        "restored_version": restored.version,
        "rolled_back_version": rolled_back.version if rolled_back else None,
        "branch": branch,
        "resource_uri": f"lineage://{harness_id}",
    }
