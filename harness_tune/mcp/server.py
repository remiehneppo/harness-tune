"""Stdio JSON-RPC 2.0 MCP Server for Harness Evolution Control Plane."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, TextIO

from harness_tune.core.io_utils import validate_task_id
from harness_tune.mcp.handlers import (
    handle_benchmark_run,
    handle_candidate_compare,
    handle_candidate_materialize,
    handle_candidate_promote,
    handle_candidate_propose,
    handle_candidate_rollback,
    handle_failures_mine,
    handle_trace_submit,
)
from harness_tune.mcp.store import ControlPlaneStore

PROTOCOL_VERSION = "2025-06-18"

TOOL_SPECS: List[Dict[str, Any]] = [
    {
        "name": "trace.submit",
        "description": "Submit execution trace logs, tool outputs, and verifier results.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "run_id": {"type": "string"},
                "traces": {"type": "array", "items": {"type": "object"}},
                "trace": {"type": "object"},
            },
        },
    },
    {
        "name": "failures.mine",
        "description": "Cluster failure patterns from stored execution traces.",
        "inputSchema": {
            "type": "object",
            "properties": {"run_ids": {"type": "array", "items": {"type": "string"}}},
        },
    },
    {
        "name": "candidate.propose",
        "description": "Generate bounded declarative harness patch proposals from mined failures.",
        "inputSchema": {
            "type": "object",
            "required": ["manifest_path"],
            "properties": {
                "manifest_path": {"type": "string"},
                "run_ids": {"type": "array", "items": {"type": "string"}},
                "max_proposals": {"type": "integer", "minimum": 1},
                "orchestrator": {"type": "string", "enum": ["heuristic", "agy"]},
                "proposer_model": {"type": "string"},
                "allow_heuristic_fallback": {"type": "boolean"},
            },
        },
    },
    {
        "name": "candidate.materialize",
        "description": "Materialize a candidate patch bundle into an isolated harness directory.",
        "inputSchema": {
            "type": "object",
            "required": ["manifest_path", "candidate"],
            "properties": {
                "manifest_path": {"type": "string"},
                "candidate": {"type": "object"},
                "output_dir": {"type": "string"},
            },
        },
    },
    {
        "name": "benchmark.run",
        "description": "Run a benchmark suite on a harness and persist evaluation evidence.",
        "inputSchema": {
            "type": "object",
            "required": ["manifest_path"],
            "properties": {
                "manifest_path": {"type": "string"},
                "benchmark": {"type": "string", "enum": ["terminal_bench", "swe_bench"]},
                "agent_mode": {"type": "string", "enum": ["simulated", "real", "auto"]},
                "split": {"type": "string", "enum": ["held_in", "held_out", "both"]},
                "dataset_path": {"type": "string"},
                "repos_dir": {"type": "string"},
                "limit": {"type": "integer", "minimum": 1},
                "task_ids": {"type": "array", "items": {"type": "string"}},
                "timeout_sec": {"type": "integer", "minimum": 1},
                "experiment_id": {"type": "string"},
            },
        },
    },
    {
        "name": "candidate.compare",
        "description": "Compare candidate and baseline evaluations using non-regression gate and paired bootstrap.",
        "inputSchema": {
            "type": "object",
            "required": ["baseline_experiment_id", "candidate_experiment_id"],
            "properties": {
                "baseline_experiment_id": {"type": "string"},
                "candidate_experiment_id": {"type": "string"},
                "non_regression_margin": {"type": "number"},
                "w_tools": {"type": "number"},
                "confidence_level": {"type": "number"},
                "bootstrap_resamples": {"type": "integer", "minimum": 1},
                "seed": {"type": "integer"},
            },
        },
    },
    {
        "name": "candidate.promote",
        "description": "Promote a gate-verified candidate or start/advance/route a canary rollout.",
        "inputSchema": {
            "type": "object",
            "required": ["harness_id", "version"],
            "properties": {
                "harness_id": {"type": "string"},
                "version": {"type": "string"},
                "lineage_id": {"type": "string"},
                "parent_version": {"type": "string"},
                "hypothesis": {"type": "string"},
                "baseline_experiment_id": {"type": "string"},
                "candidate_experiment_id": {"type": "string"},
                "non_regression_margin": {"type": "number"},
                "w_tools": {"type": "number"},
                "confidence_level": {"type": "number"},
                "bootstrap_resamples": {"type": "integer", "minimum": 1},
                "seed": {"type": "integer"},
                "allow_initial_baseline": {"type": "boolean"},
                "branch": {"type": "string"},
                "canary": {"type": "boolean"},
                "canary_action": {"type": "string", "enum": ["start", "advance", "route"]},
                "experiment_id": {"type": "string"},
                "request_key": {"type": "string"},
                "stable_version": {"type": "string"},
                "slo": {"type": "object"},
            },
        },
    },
    {
        "name": "candidate.rollback",
        "description": "Immediately roll back a promoted harness version or canary rollout.",
        "inputSchema": {
            "type": "object",
            "required": ["harness_id"],
            "properties": {
                "harness_id": {"type": "string"},
                "target_version": {"type": "string"},
                "branch": {"type": "string"},
                "reason": {"type": "string"},
            },
        },
    },
]

RESOURCE_TEMPLATES: List[Dict[str, Any]] = [
    {"uriTemplate": "harness://{id}/{version}", "name": "Harness Manifest & Surfaces", "mimeType": "application/json"},
    {"uriTemplate": "trace://{run_id}", "name": "Execution Traces", "mimeType": "application/json"},
    {"uriTemplate": "eval://{experiment_id}", "name": "Benchmark Evaluation Matrix", "mimeType": "application/json"},
    {"uriTemplate": "failure://{cluster_id}", "name": "Failure Cluster Evidence", "mimeType": "application/json"},
    {"uriTemplate": "lineage://{harness_id}", "name": "Harness Lineage, Pareto Front & Rollout", "mimeType": "application/json"},
]

TOOL_DISPATCH: Dict[str, Callable[[ControlPlaneStore, Dict[str, Any]], Dict[str, Any]]] = {
    "trace.submit": handle_trace_submit,
    "failures.mine": handle_failures_mine,
    "candidate.propose": handle_candidate_propose,
    "candidate.materialize": handle_candidate_materialize,
    "benchmark.run": handle_benchmark_run,
    "candidate.compare": handle_candidate_compare,
    "candidate.promote": handle_candidate_promote,
    "candidate.rollback": handle_candidate_rollback,
}


class HarnessEvolutionMcpServer:
    """JSON-RPC 2.0 MCP server implementing the Harness Evolution control plane."""

    def __init__(self, state_dir: Path | str):
        self.store = ControlPlaneStore(state_dir)

    def _read_harness_resource(self, harness_id: str, version: str) -> Dict[str, Any]:
        manifest = self.store.resolve_harness(harness_id, version)
        surface_files: Dict[str, str] = {}
        if manifest.base_dir:
            base_resolved = manifest.base_dir.resolve()
            for rel in manifest.iter_all_surface_paths():
                if manifest.is_protected(rel):
                    continue
                raw_target = base_resolved / rel
                if raw_target.is_symlink():
                    continue
                target = raw_target.resolve()
                if not target.is_relative_to(base_resolved) or not target.is_file():
                    continue
                resolved_rel = target.relative_to(base_resolved).as_posix()
                if manifest.is_protected(resolved_rel) or resolved_rel == manifest.manifest_rel_path:
                    continue
                surface_files[rel] = target.read_text(encoding="utf-8", errors="replace")
        return {
            "harness_id": manifest.harness_id,
            "version": manifest.version,
            "model_profile": manifest.model_profile.to_dict(),
            "surfaces": manifest.surfaces,
            "immutable_boundaries": manifest.immutable_boundaries,
            "surface_files": surface_files,
        }

    def read_resource(self, uri: str) -> Dict[str, Any]:
        """Read one of the 5 control-plane MCP resources by URI."""
        if not isinstance(uri, str) or "://" not in uri:
            raise ValueError(f"Invalid resource URI: {uri!r}")
        scheme, rest = uri.split("://", 1)
        if not rest:
            raise ValueError(f"Missing resource identifier in URI: {uri!r}")

        if scheme == "harness":
            parts = rest.split("/")
            if len(parts) != 2:
                raise ValueError("harness:// URI requires harness://{id}/{version}")
            return self._read_harness_resource(parts[0], parts[1])
        if scheme == "trace":
            return self.store.load_traces(rest)
        if scheme == "eval":
            return self.store.load_eval(rest)
        if scheme == "failure":
            return self.store.load_failure_cluster(rest)
        if scheme == "lineage":
            validate_task_id(rest)
            tree = self.store.registry.lineage_tree(rest)
            if self.store.rollout.state is not None and self.store.rollout.state.harness_id == rest:
                tree["rollout"] = asdict(self.store.rollout.state)
            else:
                tree["rollout"] = None
            return tree
        raise ValueError(f"Unsupported MCP resource scheme: {scheme!r}")

    def list_resources(self) -> List[Dict[str, Any]]:
        resources: List[Dict[str, Any]] = []
        for hid, ver in self.store.list_harnesses():
            resources.append({"uri": f"harness://{hid}/{ver}", "name": f"{hid}@{ver}", "mimeType": "application/json"})
        for rid in self.store.list_run_ids():
            resources.append({"uri": f"trace://{rid}", "name": f"Trace {rid}", "mimeType": "application/json"})
        for eid in self.store.list_experiment_ids():
            resources.append({"uri": f"eval://{eid}", "name": f"Eval {eid}", "mimeType": "application/json"})
        for cid in self.store.list_cluster_ids():
            resources.append({"uri": f"failure://{cid}", "name": f"Failure {cid}", "mimeType": "application/json"})
        for hid in self.store.list_harness_ids():
            resources.append({"uri": f"lineage://{hid}", "name": f"Lineage {hid}", "mimeType": "application/json"})
        return resources

    @staticmethod
    def _error(msg_id: Any, code: int, message: str) -> Dict[str, Any]:
        return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}}

    def _handle_tools_call(self, msg_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        name = params.get("name")
        arguments = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
        handler = TOOL_DISPATCH.get(str(name))
        if handler is None:
            return self._error(msg_id, -32601, f"Unknown tool: {name!r}")
        try:
            payload = handler(self.store, arguments)
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
                    "structuredContent": payload,
                    "isError": False,
                },
            }
        except (ValueError, KeyError, TypeError, FileNotFoundError, PermissionError, RuntimeError) as exc:
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": str(exc)}],
                    "isError": True,
                },
            }

    def _handle_resources_read(self, msg_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        uri = str(params.get("uri") or "")
        try:
            payload = self.read_resource(uri)
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "contents": [
                        {"uri": uri, "mimeType": "application/json", "text": json.dumps(payload, indent=2)}
                    ]
                },
            }
        except (ValueError, FileNotFoundError) as exc:
            return self._error(msg_id, -32602, str(exc))

    def handle_message(self, message: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Dispatch a single JSON-RPC 2.0 MCP request; return None for notifications."""
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            return self._error(message.get("id") if isinstance(message, dict) else None, -32600, "Invalid Request")

        method = message.get("method")
        msg_id = message.get("id")
        params = message.get("params") if isinstance(message.get("params"), dict) else {}

        if msg_id is None:
            return None

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {}, "resources": {}},
                    "serverInfo": {"name": "harness-tune-mcp", "version": "1.0.0"},
                },
            }
        if method == "ping":
            return {"jsonrpc": "2.0", "id": msg_id, "result": {}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": TOOL_SPECS}}
        if method == "tools/call":
            return self._handle_tools_call(msg_id, params)
        if method == "resources/templates/list":
            return {"jsonrpc": "2.0", "id": msg_id, "result": {"resourceTemplates": RESOURCE_TEMPLATES}}
        if method == "resources/list":
            return {"jsonrpc": "2.0", "id": msg_id, "result": {"resources": self.list_resources()}}
        if method == "resources/read":
            return self._handle_resources_read(msg_id, params)
        return self._error(msg_id, -32601, f"Method not found: {method!r}")

    def serve_stdio(self, stdin: Optional[TextIO] = None, stdout: Optional[TextIO] = None) -> None:
        """Serve newline-delimited JSON-RPC 2.0 MCP messages over stdio."""
        in_stream = stdin or sys.stdin
        out_stream = stdout or sys.stdout
        for raw_line in in_stream:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                out_stream.write(json.dumps(self._error(None, -32700, "Parse error")) + "\n")
                out_stream.flush()
                continue
            response = self.handle_message(msg)
            if response is not None:
                out_stream.write(json.dumps(response) + "\n")
                out_stream.flush()
