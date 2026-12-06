"""Command-line interface for Harness Tuning & Optimization Tool."""

from __future__ import annotations
import argparse
import json
import logging
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

import yaml

from harness_tune.core.agy_client import AgyCliClient, DEFAULT_AGY_MODEL
from harness_tune.core.benchmark_review import (
    DEFAULT_SKILL, atomic_write, digest, review_output, target_metadata, write_output_guide,
)
from harness_tune.core.io_utils import supports_checkpoint_file
from harness_tune.core.review_proposals import load_bundle, synthesize
from harness_tune.core.manifest import HarnessManifest
from harness_tune.core.proposer import DedicatedProposer
from harness_tune.core.regression_gate import EvaluationMetrics
from harness_tune.core.trace import ExecutionTrace
from harness_tune.agents.pi_agent import PiCodingAgent
from harness_tune.agents.pi_daily import DailyPiAgent, DailyProfileParityError
from harness_tune.benchmarks import terminal_bench41_native
from harness_tune.benchmarks.pi_daily import DailyPiBenchmark
from harness_tune.benchmarks.terminal_bench import TerminalBenchAdapter
from harness_tune.benchmarks.terminal_bench2_docker import (
    TerminalBench2DockerAdapter,
    trace_from_dict,
)
from harness_tune.benchmarks.swe_bench import SWEBenchAdapter
from harness_tune.engine import HarnessEvolutionEngine
from harness_tune.mcp.server import HarnessEvolutionMcpServer

BENCHMARK_CHOICES = ["terminal_bench", "terminal_bench_2_full", terminal_bench41_native.NAME, "swe_bench"]


def _add_shared_benchmark_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--pi-profile", choices=["daily"], help="Evaluate the active local Pi profile.")
    p.add_argument("--pi-mcp-config", type=Path, help="Daily evaluation MCP allowlist in JSON.")
    p.add_argument(
        "--benchmark",
        type=str,
        default="terminal_bench",
        choices=BENCHMARK_CHOICES,
        help="Benchmark adapter",
    )
    p.add_argument(
        "--dataset-path",
        type=str,
        default=None,
        help="Custom JSON/JSONL task file (terminal_bench, swe_bench) or local dataset directory (terminal_bench_2_full and terminal_bench_4_1_native)",
    )
    p.add_argument(
        "--repos-dir",
        type=Path,
        default=None,
        help="Local git clones directory for swe_bench dataset evaluation",
    )
    p.add_argument(
        "--docker-network",
        type=str,
        default="bridge",
        choices=["bridge", "host"],
        help="Docker network mode for terminal_bench_2_full (default: bridge)",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max number of tasks to evaluate (for smoke testing)",
    )
    p.add_argument(
        "--task-ids",
        type=str,
        default=None,
        help="Optional comma-separated list of task IDs to evaluate",
    )
    p.add_argument(
        "--timeout",
        type=int,
        default=1200,
        help="Per-task execution timeout in seconds (default: 1200)",
    )
    p.add_argument(
        "--user-profile",
        action="store_true",
        default=False,
        help="Mount and load user's personal ~/.agents/skills and ~/.pi/agent packages (ponytail, codegraph, beads)",
    )
    p.add_argument(
        "--skills-dir",
        type=str,
        default=None,
        help="Optional override path for personal skills directory (default: ~/.agents/skills)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="harness-tune",
        description="Optimize AI Coding Agent Harnesses using empirical evolution algorithms.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Subcommand: optimize
    opt_parser = subparsers.add_parser("optimize", help="Run harness optimization cycle.")
    opt_parser.add_argument("--manifest", type=str, required=True, help="Path to initial harness.manifest.json")
    opt_parser.add_argument("--agent", type=str, default="pi", choices=["pi"], help="Target coding agent (default: pi)")
    opt_parser.add_argument(
        "--agent-mode",
        type=str,
        default="real",
        choices=["real", "auto", "simulated"],
        help="Pi agent execution mode (default: real)",
    )
    opt_parser.add_argument("--target-model", type=str, default=None, help="Override target model name (e.g. arex-2)")
    opt_parser.add_argument("--provider", type=str, default=None, help="Override model provider (e.g. local)")
    opt_parser.add_argument("--thinking", type=str, default=None, help="Override Pi thinking level")
    opt_parser.add_argument(
        "--orchestrator",
        type=str,
        default="agy",
        choices=["agy", "heuristic"],
        help="Orchestrator backend for generating harness patches (default: agy)",
    )
    opt_parser.add_argument(
        "--proposer-model",
        type=str,
        default=DEFAULT_AGY_MODEL,
        help=f"Dedicated Proposer model via agy CLI (default: {DEFAULT_AGY_MODEL})",
    )
    opt_parser.add_argument(
        "--allow-heuristic-fallback",
        action="store_true",
        default=False,
        help="Fall back to heuristic proposer if agy orchestrator fails",
    )
    _add_shared_benchmark_args(opt_parser)
    opt_parser.add_argument(
        "--output-dir",
        type=str,
        default="./optimized_harnesses",
        help="Dedicated directory to save optimized harness versions without modifying baseline",
    )
    opt_parser.add_argument("--rounds", type=int, default=1, help="Number of optimization rounds (default: 1)")
    opt_parser.add_argument("--max-proposals", type=int, default=2, help="Max proposals per evolution round (default: 2)")
    opt_parser.add_argument(
        "--baseline-traces",
        type=str,
        default=None,
        help="Optional path to baseline_traces.json produced by `benchmark` to skip re-running baseline",
    )
    opt_parser.add_argument(
        "--fast-screen",
        action="store_true",
        default=False,
        help="Screen candidates on failed held-in tasks first before full held-in/held-out verification",
    )

    opt_parser.add_argument("--proposals", type=Path, help="Score an approved proposals.json in one round.")

    # Subcommand: benchmark
    bench_parser = subparsers.add_parser("benchmark", help="Evaluate harness against benchmark dataset.")
    bench_parser.add_argument("--manifest", type=str, required=True, help="Path to harness.manifest.json")
    bench_parser.add_argument("--agent", type=str, default="pi", choices=["pi"], help="Target coding agent (default: pi)")
    bench_parser.add_argument(
        "--agent-mode",
        type=str,
        default="real",
        choices=["real", "auto", "simulated"],
        help="Pi agent execution mode (default: real)",
    )
    bench_parser.add_argument("--target-model", type=str, default=None, help="Override target model name")
    bench_parser.add_argument("--provider", type=str, default=None, help="Override model provider (e.g. local)")
    bench_parser.add_argument("--thinking", type=str, default=None, help="Override Pi thinking level")
    _add_shared_benchmark_args(bench_parser)
    bench_parser.add_argument("--audit", action="store_true", help="Evaluate only the reserved audit split")
    bench_parser.add_argument(
        "--output-dir",
        type=str,
        default="./benchmark_eval_tmp",
        help="Directory to store workspace logs, checkpoint.jsonl, and baseline_traces.json",
    )

    bench_parser.add_argument("--review", action="store_true", help="Review held-in results with agy.")
    bench_parser.add_argument("--review-skill", type=Path, default=DEFAULT_SKILL)

    review_parser = subparsers.add_parser("review", help="Review existing benchmark output with agy.")
    review_parser.add_argument("--output-dir", type=Path, required=True)
    review_parser.add_argument("--review-skill", type=Path, default=DEFAULT_SKILL)

    proposal_parser = subparsers.add_parser("propose-from-reviews", help="Synthesize a patch bundle with agy.")
    proposal_parser.add_argument("--manifest", type=Path, required=True)
    proposal_parser.add_argument("--review", type=Path, action="append", required=True)
    proposal_parser.add_argument("--output-dir", type=Path, required=True)

    for review_command in (bench_parser, review_parser, proposal_parser):
        review_command.add_argument("--review-model", help="Override the configured agy model.")

    mcp_parser = subparsers.add_parser("mcp-server", help="Run the Harness Evolution MCP stdio server.")
    mcp_parser.add_argument(
        "--state-dir",
        type=Path,
        default=Path("./.harness_mcp_state"),
        help="Directory to store control-plane traces, failures, evals, and lineage state.",
    )

    return parser


def _build_benchmark(args: argparse.Namespace):
    task_ids = [t.strip() for t in args.task_ids.split(",")] if getattr(args, "task_ids", None) else None
    if args.benchmark == "terminal_bench":
        return TerminalBenchAdapter(
            tasks_file=args.dataset_path,
            timeout_sec=args.timeout,
            limit=args.limit,
            task_ids=task_ids,
        )
    if args.benchmark == "terminal_bench_2_full":
        return TerminalBench2DockerAdapter(
            dataset_dir=args.dataset_path,
            timeout_sec=args.timeout,
            docker_network=args.docker_network,
            limit=args.limit,
            task_ids=task_ids,
        )
    return SWEBenchAdapter(
        dataset_path=args.dataset_path,
        timeout_sec=args.timeout,
        limit=args.limit,
        task_ids=task_ids,
        repos_dir=getattr(args, "repos_dir", None),
    )


def _load_precomputed_baseline(path_str: str) -> tuple[dict[str, list[ExecutionTrace]], str]:
    raw = json.loads(Path(path_str).resolve().read_text(encoding="utf-8"))
    return {
        "held_in": [trace_from_dict(item) for item in raw.get("held_in", [])],
        "held_out": [trace_from_dict(item) for item in raw.get("held_out", [])],
    }, raw.get("evaluation_identity", "")


def main() -> int:
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "mcp-server":
        HarnessEvolutionMcpServer(args.state_dir).serve_stdio()
        return 0

    if args.command in {"review", "propose-from-reviews"}:
        try:
            if args.command == "review":
                review_output(args.output_dir, args.review_skill, AgyCliClient(default_model=args.review_model))
            else:
                synthesize(HarnessManifest.load(args.manifest), args.review, args.output_dir, AgyCliClient(default_model=args.review_model))
            return 0
        except (OSError, ValueError, RuntimeError, KeyError, TypeError, subprocess.SubprocessError, yaml.YAMLError) as exc:
            print(f"{args.command} failed: {exc}", file=sys.stderr)
            return 1
    if args.command == "benchmark" and args.audit and args.review:
        parser.error("--review cannot be used with --audit")

    manifest_path = Path(args.manifest).resolve()
    if not manifest_path.exists():
        print(f"Error: Manifest file not found: {manifest_path}", file=sys.stderr)
        return 1

    manifest = HarnessManifest.load(manifest_path)
    if args.pi_mcp_config and not args.pi_profile:
        parser.error("--pi-mcp-config requires --pi-profile daily")
    if args.pi_profile == "daily":
        if args.benchmark != "terminal_bench" or args.agent_mode != "real":
            parser.error("--pi-profile daily requires terminal_bench and --agent-mode real")
        if any((args.target_model, args.provider, args.thinking, args.user_profile, args.skills_dir)):
            parser.error("--pi-profile daily uses the active Pi settings and discovery paths")
        report_dir = Path(args.output_dir).resolve()
        try:
            with tempfile.TemporaryDirectory(prefix="harness-pi-daily-") as temp:
                root = Path(temp)
                try:
                    agent = DailyPiAgent(manifest, root, args.pi_mcp_config)
                except DailyProfileParityError as exc:
                    report_dir.mkdir(parents=True, exist_ok=True)
                    (report_dir / "pi_profile_parity.json").write_text(
                        json.dumps({"equivalent": False, "tasks": {}, "error": str(exc)}, indent=2),
                        encoding="utf-8",
                    )
                    raise
                benchmark = DailyPiBenchmark(
                    tasks_file=args.dataset_path, timeout_sec=args.timeout, root=root,
                    report_dir=report_dir,
                    task_ids=[item.strip() for item in args.task_ids.split(",")] if args.task_ids else None, limit=args.limit,
                )
                _load_approved_candidates(args, manifest)
                split = benchmark.get_split()
                tasks = split.untouched_audit if getattr(args, "audit", False) else split.held_in + split.held_out
                benchmark.prepare(agent, tasks)
                return _execute(args, manifest, agent, benchmark)
        except (RuntimeError, ValueError, OSError, TypeError, KeyError, subprocess.SubprocessError, yaml.YAMLError) as exc:
            if args.command == "benchmark" and (report_dir / "pi_profile_parity.json").is_file():
                write_output_guide(report_dir, audit=args.audit, checkpoint=False)
            print(f"Daily Pi evaluation failed: {exc}", file=sys.stderr)
            return 1
    if getattr(args, "target_model", None):
        manifest.model_profile.model_name = args.target_model
    if getattr(args, "provider", None):
        manifest.model_profile.provider = args.provider
    if getattr(args, "thinking", None):
        manifest.model_profile.thinking_level = args.thinking

    agent = PiCodingAgent(
        mode=args.agent_mode,
        provider=manifest.model_profile.provider,
        thinking_level=args.thinking,
        use_user_profile=args.user_profile,
        user_skills_dir=args.skills_dir,
    )
    try:
        if args.benchmark == terminal_bench41_native.NAME:
            if args.command != "benchmark" or args.audit or args.review:
                parser.error("terminal_bench_4_1_native supports benchmark without --audit or --review")
            if args.agent_mode == "simulated" or args.user_profile or args.skills_dir:
                parser.error("terminal_bench_4_1_native requires isolated real Pi")
            if args.timeout <= 0:
                parser.error("--timeout must be positive")
            return terminal_bench41_native.evaluate(args, manifest, agent)
        _load_approved_candidates(args, manifest)
        return _execute(args, manifest, agent, _build_benchmark(args))
    except (ValueError, OSError, TypeError, KeyError, RuntimeError, subprocess.SubprocessError, yaml.YAMLError) as exc:
        print(f"{args.command} failed: {exc}", file=sys.stderr)
        return 1


def _load_approved_candidates(args, manifest) -> None:
    if getattr(args, "proposals", None) is not None:
        args.approved_candidates = load_bundle(args.proposals, manifest, args.pi_profile)


def _run_optimize_command(args, manifest, agent, benchmark) -> int:
    llm_caller = None
    approved = getattr(args, "approved_candidates", None)
    if args.orchestrator == "agy" and approved is None:
        agy_client = AgyCliClient(
            default_model=args.proposer_model,
            timeout_sec=max(120, args.timeout),
        )
        llm_caller = agy_client.as_llm_caller()

    proposer = DedicatedProposer(
        proposer_model_name=args.proposer_model,
        llm_caller=llm_caller,
        allow_heuristic_fallback=args.allow_heuristic_fallback,
        daily_profile=args.pi_profile == "daily",
    )
    engine = HarnessEvolutionEngine(
        agent=agent,
        benchmark=benchmark,
        proposer=proposer,
        output_dir=args.output_dir,
    )
    precomputed, identity = (
        _load_precomputed_baseline(args.baseline_traces)
        if getattr(args, "baseline_traces", None)
        else (None, None)
    )
    result = engine.run_optimization_cycle(
        baseline_manifest=manifest,
        max_proposals=args.max_proposals,
        max_rounds=args.rounds,
        precomputed_baseline=precomputed,
        precomputed_identity=identity,
        fast_screen_failed_only=args.fast_screen,
        approved_candidates=approved,
    )
    return 0 if result["status"] in ("promoted", "perfect_baseline") else 2


def _run_audit_benchmark(args, manifest, agent, benchmark, split, out_dir: Path, eval_fn) -> int:
    if not split.untouched_audit:
        raise ValueError("This benchmark selection has no reserved audit tasks.")
    audit_traces = eval_fn(split.untouched_audit, "untouched_audit")
    atomic_write(
        out_dir / "audit_traces.json",
        json.dumps(
            {
                "evaluation_identity": benchmark.evaluation_identity(agent, manifest, split.untouched_audit),
                "traces": [asdict(trace) for trace in audit_traces],
                "metrics": asdict(EvaluationMetrics.from_traces(audit_traces)),
            },
            indent=2,
        ),
    )
    return 0


def _run_benchmark_command(args, manifest, agent, benchmark) -> int:
    split = benchmark.get_split()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_file = out_dir / "checkpoint.jsonl"
    has_checkpoint = supports_checkpoint_file(benchmark)

    print(
        f"Running benchmark '{args.benchmark}' on harness {manifest.harness_id} "
        f"(held_in={len(split.held_in)}, held_out={len(split.held_out)})...",
        flush=True,
    )
    write_output_guide(out_dir, audit=args.audit, checkpoint=has_checkpoint)

    def _eval(tasks, subdir):
        if not tasks:
            return []
        if has_checkpoint:
            return benchmark.run_evaluation(
                agent=agent, harness=manifest, tasks=tasks,
                work_base_dir=str(out_dir / subdir), checkpoint_file=ckpt_file,
            )
        return benchmark.run_evaluation(
            agent=agent, harness=manifest, tasks=tasks, work_base_dir=str(out_dir / subdir)
        )

    if args.audit:
        return _run_audit_benchmark(args, manifest, agent, benchmark, split, out_dir, _eval)

    review_target = target_metadata(manifest, args.pi_profile)
    traces_in = _eval(split.held_in, "held_in")
    traces_ho = _eval(split.held_out, "held_out")
    all_traces = traces_in + traces_ho
    held_in_records = [asdict(trace) for trace in traces_in]
    # A checkpoint replay returns the original measurement records.
    if has_checkpoint:
        measurements = sorted(held_in_records, key=lambda record: record["task_id"])
        run_id = digest({"target": review_target, "held_in": measurements})
    else:
        run_id = digest(uuid4().hex)

    metrics_in = EvaluationMetrics.from_traces(traces_in)
    metrics_ho = EvaluationMetrics.from_traces(traces_ho)
    metrics_all = EvaluationMetrics.from_traces(all_traces)
    atomic_write(
        out_dir / "baseline_traces.json",
        json.dumps(
            {
                "run_id": run_id,
                "evaluation_identity": benchmark.evaluation_identity(agent, manifest, split.held_in + split.held_out),
                "held_in": held_in_records,
                "held_out": [asdict(t) for t in traces_ho],
                "metrics_in": asdict(metrics_in),
                "metrics_ho": asdict(metrics_ho),
                "metrics_overall": asdict(metrics_all),
            },
            indent=2,
        ),
    )
    atomic_write(
        out_dir / "summary.json",
        json.dumps(
            {
                "harness_id": manifest.harness_id,
                "review_target": review_target,
                "run_id": run_id,
                "expected_held_in": len(split.held_in),
                "benchmark": args.benchmark,
                "overall_pass_rate": metrics_all.pass_rate,
                "passed_runs": metrics_all.passed_runs,
                "total_runs": metrics_all.total_runs,
                "held_in": asdict(metrics_in),
                "held_out": asdict(metrics_ho),
            },
            indent=2,
        ),
    )
    print(
        f"\nResults: {metrics_all.passed_runs}/{metrics_all.total_runs} passed "
        f"({metrics_all.pass_rate:.1%}) | "
        f"Held-in: {metrics_in.passed_runs}/{metrics_in.total_runs} ({metrics_in.pass_rate:.1%}) | "
        f"Held-out: {metrics_ho.passed_runs}/{metrics_ho.total_runs} ({metrics_ho.pass_rate:.1%})"
    )
    print(f"Saved benchmark reports to: {out_dir}")
    if args.review:
        try:
            review_output(out_dir, args.review_skill, AgyCliClient(default_model=args.review_model, timeout_sec=max(120, args.timeout)))
        except (OSError, ValueError, RuntimeError, KeyError, TypeError, subprocess.SubprocessError, yaml.YAMLError) as exc:
            print(f"Benchmark saved, but review failed: {exc}. Retry with review --output-dir DIR.", file=sys.stderr)
            return 1
    return 0


def _execute(args, manifest, agent, benchmark) -> int:
    if args.command == "optimize":
        return _run_optimize_command(args, manifest, agent, benchmark)
    if args.command == "benchmark":
        return _run_benchmark_command(args, manifest, agent, benchmark)
    return 0


if __name__ == "__main__":
    sys.exit(main())
