# ADR-0001: MCP Control Plane, Paired Bootstrap, Pareto Canary Rollout, and SWE-bench Dataset Adapter

## Status
Accepted

## Context
`docs/HARNESS_FRAMEWORK.md` defines the Phase 2–3 evolution architecture for `harness-tune`:
1. An MCP Control Plane server exposing 8 standardized tools (`trace.submit`, `failures.mine`, `candidate.propose`, `candidate.materialize`, `benchmark.run`, `candidate.compare`, `candidate.promote`, `candidate.rollback`) and 5 resource URI templates (`harness://{id}/{version}`, `trace://{run_id}`, `eval://{experiment_id}`, `failure://{cluster_id}`, `lineage://{harness_id}`).
2. Paired bootstrap statistical comparison for candidate promotion (`candidate.compare`).
3. A multi-objective Pareto Archive with specialist branches (`coding-specialist`, `speed-specialist`, `low-cost-specialist`) and progressive Canary Traffic (`1% -> 5% -> 100%`) with SLO-triggered Auto-Rollback.
4. Real SWE-bench / SWE-bench Lite dataset execution (`base_commit` checkout, `predictions.jsonl` emission, and `test_patch` verification) beyond the 4-task synthetic smoke stub.

In the target Python 3.10 runtime, third-party packages `mcp`, `fastmcp`, and `pytest` are not installed, and project policy forbids adding unnecessary external dependencies when stdlib suffices.

## Decision
1. **Pure-stdlib JSON-RPC 2.0 MCP Server over stdio (`harness_tune/mcp/`)**:
   - Implement `HarnessEvolutionMcpServer` (`server.py`), `handlers.py`, and `ControlPlaneStore` (`store.py`) using Python 3.10 stdlib (`json`, `sys`, `pathlib`, `re`) over newline-delimited JSON-RPC 2.0 (`protocolVersion: 2025-06-18`), invoked via `harness_tune.cli mcp-server --state-dir <dir>`.
   - Persist control-plane artifacts atomically under `traces/`, `failures/`, `evals/`, `candidates/`, `registry/`, `rollout/`, `work/`, and `index.json`, validating identifiers with `validate_task_id`, SemVer/build versions with `validate_version`, `output_dir` containment within `state_dir`, and post-resolution protected boundary checks on `harness://` resources.
2. **Deterministic Paired Bootstrap (`harness_tune/core/statistics.py` & `regression_gate.py`)**:
   - Implement `paired_bootstrap_compare(...)` using a seeded PRNG (`random.Random(seed)`) on strictly paired per-task binary outcomes (`cand.passed - base.passed`), computing percentile confidence intervals and one-sided non-regression/improvement p-values, integrated into `RegressionGate.compare_traces(...)`.
3. **Pareto Archive & Canary Rollout Controller (`harness_tune/core/registry.py`, `harness_tune/core/rollout.py`)**:
   - Extend `LineageNode` with `harness_id`, `lineage_id`, latency, cost, tool-call, safety-violation, branch, and rollback metadata (preserving backward compatibility with existing `lineage.json` files).
   - Compute harness-scoped non-dominated Pareto fronts and select `coding-specialist`, `speed-specialist`, and `low-cost-specialist` entries in `HarnessRegistry`.
   - Implement `CanaryRolloutController` with deterministic SHA-256 traffic bucketing across stages `(1, 5, 100)`, atomic `rollout_state.json` persistence, MCP `canary_action` lifecycle (`start`/`route`/`advance`), and immediate SLO-breach auto-rollback integrated with `HarnessRegistry.rollback(...)` / `mark_rolled_back(...)`.
4. **SWE-bench Dataset & Git Repo Adapter (`harness_tune/benchmarks/swe_bench.py`)**:
   - Load JSON/JSONL SWE-bench and generic `BenchmarkTask` datasets, honor `task_ids` and `limit`, copy local cloned repos from `repos_dir` (or `workspace_template`) with path containment, checkout `base_commit` via arg-array `git` (rejecting leading `-` options), emit `predictions.jsonl` (`instance_id`, `model_name_or_path`, `model_patch`) including untracked new files, and verify `test_patch` + normalized `FAIL_TO_PASS` / `PASS_TO_PASS` targets without `shell=True`, retaining the 4-task fallback when no dataset is provided.

## Consequences
- **Positive**: Zero new external dependencies; deterministic, offline-testable control plane, statistical gate, rollout controller, and SWE-bench dataset pipeline; strict path containment and protected-boundary isolation.
- **Negative / Trade-offs**: Stdio MCP transport targets local CLI/host integration rather than remote HTTP/SSE transport; SWE-bench real-repo evaluation expects pre-cloned repositories under `repos_dir` (or `workspace_template`) to avoid implicit network/disk surprises during isolated runs.

## Alternatives Considered
- **Adding `mcp` / `fastmcp` PyPI dependency**: Rejected because those packages are absent from the runtime and stdlib JSON-RPC 2.0 covers the exact 8-tool / 5-resource stdio contract cleanly.
- **SQLite control-plane database**: Rejected in favor of atomic JSON files under `state_dir`, matching `HarnessRegistry` and `TerminalBench2DockerAdapter` checkpoint patterns.
