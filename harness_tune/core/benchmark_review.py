"""Prepare held-in evidence and persist validated benchmark reviews."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

import yaml

from harness_tune.core.agy_client import AgyCliClient
from harness_tune.core.manifest import HarnessManifest
from harness_tune.core.proposer import DedicatedProposer

DEFAULT_SKILL = Path(__file__).resolve().parents[2] / "skills/benchmark-review/SKILL.md"
MAX_TASKS = 20
MAX_TOOLS = 8
AXES = ("Standards", "Spec")
SEVERITIES = ("low", "medium", "high")
CATEGORIES = ("measurement", "coverage", "verifier", "tool", "prompt", "skill", "other")
VERIFIER_STATUSES = ("passed", "failed", "error", "not_run", "unknown")
ERROR_GROUPS = ("verifier_error", "timeout", "tool_error", "execution_error", "verifier_failure", "unknown_failure")
IDENTIFIER = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.:/+-]{0,159}")
DIGEST = re.compile(r"[0-9a-f]{64}")
REVIEW_HEADER = "<!-- harness-tune-review-v1\n"

GUIDE = """# Benchmark output

{artifacts}

Use each report and its matching trace file to check that the expected tasks have verifier results.
Treat absent entries and unfinished checkpoints as missing evidence.
Review Standards for measurement reliability and Spec for alignment with the benchmark and harness rules.
Record each finding with severity, evidence, and impact, and state which conclusions need more evidence.
{scope}
"""


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def manifest_fingerprint(manifest: HarnessManifest) -> str:
    source = manifest.base_dir / manifest.manifest_rel_path
    return digest({
        "manifest": hashlib.sha256(source.read_bytes()).hexdigest(),
        "identity": manifest.evaluation_identity(),
        "immutable_boundaries": manifest.immutable_boundaries,
    })


def write_output_guide(output: Path, *, audit: bool, checkpoint: bool) -> None:
    artifacts = (
        ["- `audit_traces.json` contains the audit metrics and traces."]
        if audit else [
            "- `summary.json` contains metrics for each split.",
            "- `baseline_traces.json` contains task traces and evaluation identity.",
        ]
    )
    if checkpoint:
        artifacts.append("- `checkpoint.jsonl` records completed tasks for resuming evaluation.")
    if (output / "pi_profile_parity.json").is_file():
        artifacts.append("- `pi_profile_parity.json` reports Daily Pi profile equivalence.")
    scope = (
        "Audit evidence stays local. Treat this directory as audit-only."
        if audit else
        "Use `review --output-dir DIR` to create `review.md` with run metadata, Standards, Spec, "
        "and limitations. Review evidence is limited to held-in outcomes."
    )
    try:
        with (output / "AGENTS.md").open("x", encoding="utf-8") as handle:
            handle.write(GUIDE.format(artifacts="\n".join(artifacts), scope=scope))
    except FileExistsError:
        pass


def atomic_write(path: Path, content: str) -> None:
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(content)
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def identifier(value) -> bool:
    return isinstance(value, str) and IDENTIFIER.fullmatch(value) is not None


def evidence_from_traces(traces: list) -> list[dict]:
    evidence = []
    for trace in traces[:MAX_TASKS]:
        calls = (
            call for step in trace["steps"] for call in step["tool_calls"]
        )
        tools = []
        tool_error = False
        for call in calls:
            tool_error |= call["status"] == "error"
            name, status = call["tool_name"], call["status"]
            if len(tools) < MAX_TOOLS and identifier(name) and status in ("success", "error", "warning"):
                tools.append({"name": name, "status": status})
        verifier = trace.get("verifier_status")
        if verifier not in VERIFIER_STATUSES:
            # Older reports record only the verifier's textual diagnostics.
            diagnostics = (trace.get("error_summary") or "", trace.get("verifier_output") or "")
            if any(text.lower().startswith(("verifier error:", "daily fixture verifier timed out"))
                   for text in diagnostics):
                verifier = "error"
            elif any(text.lower().startswith(("verifier failed", "verifier script failed", "tb2 verifier failed"))
                     for text in diagnostics):
                verifier = "failed"
            else:
                verifier = "unknown"
        error_group = None
        if not trace["passed"]:
            summary = trace.get("error_summary") or ""
            if verifier == "failed":
                error_group = "verifier_failure"
            elif verifier == "error":
                error_group = "verifier_error"
            elif "timeout" in summary.lower() or "timed out" in summary.lower():
                error_group = "timeout"
            elif tool_error:
                error_group = "tool_error"
            else:
                error_group = "execution_error" if summary else "unknown_failure"
        evidence.append({
            "task_id": trace["task_id"], "passed": trace["passed"],
            "tools": tools, "error_group": error_group, "verifier_status": verifier,
        })
    return evidence


def require_object(value, fields: set[str], label: str) -> dict:
    if not isinstance(value, dict) or set(value) != fields:
        raise ValueError(f"Invalid {label} fields.")
    return value


def line(value) -> bool:
    return (isinstance(value, str) and bool(value.strip()) and len(value) <= 600
            and value.isprintable())


def validate_evidence(items) -> set[str]:
    if not isinstance(items, list) or not 0 < len(items) <= MAX_TASKS:
        raise ValueError("Review requires bounded held-in evidence.")
    task_ids = set()
    for item in items:
        fields = {"task_id", "passed", "tools", "error_group"}
        if isinstance(item, dict) and "verifier_status" in item:
            fields.add("verifier_status")
        require_object(item, fields, "held-in task")
        task_id = item["task_id"]
        if (not identifier(task_id) or task_id in task_ids or type(item["passed"]) is not bool
                or item["error_group"] not in (*ERROR_GROUPS, None)
                or item.get("verifier_status", "unknown") not in VERIFIER_STATUSES):
            raise ValueError("Invalid held-in task ID, outcome or error group.")
        task_ids.add(task_id)
        if not isinstance(item["tools"], list) or len(item["tools"]) > MAX_TOOLS:
            raise ValueError("Invalid held-in tool list.")
        for tool in item["tools"]:
            require_object(tool, {"name", "status"}, "tool outcome")
            if not identifier(tool["name"]) or tool["status"] not in ("success", "error", "warning"):
                raise ValueError("Invalid held-in tool name or status.")
    return task_ids


def validate_findings(findings, task_ids: set[str]) -> None:
    if not isinstance(findings, list) or len(findings) > 12:
        raise ValueError("Invalid review finding list.")
    for finding in findings:
        require_object(finding, {"axis", "severity", "category", "task_ids", "observation", "impact"}, "finding")
        references = finding["task_ids"]
        if (finding["axis"] not in AXES or finding["severity"] not in SEVERITIES
                or finding["category"] not in CATEGORIES or not isinstance(references, list)
                or not references or not all(isinstance(ref, str) and ref in task_ids for ref in references)
                or not line(finding["observation"]) or not line(finding["impact"])):
            raise ValueError("Invalid finding or held-in evidence reference.")


def agy_json(client: AgyCliClient, prompt: str) -> dict:
    return json.loads(DedicatedProposer._strip_code_fences(client.generate(prompt).text))


def review_output(output: Path, skill_path: Path, client: AgyCliClient) -> None:
    baseline_path = output / "baseline_traces.json"
    summary_path = output / "summary.json"
    if not baseline_path.is_file() or not summary_path.is_file():
        raise ValueError("Review requires summary.json and baseline_traces.json from a completed benchmark.")
    audit_path = output / "audit_traces.json"
    if audit_path.is_file() and audit_path.stat().st_mtime_ns > summary_path.stat().st_mtime_ns:
        raise ValueError("The latest benchmark in this directory is audit-only.")
    baseline, summary = read_json(baseline_path), read_json(summary_path)
    if baseline.get("run_id") != summary.get("run_id"):
        raise ValueError("The benchmark summary and traces belong to different runs.")
    traces = baseline["held_in"]
    if not isinstance(traces, list) or not traces:
        raise ValueError("Review requires held-in results.")
    metadata = summary.get("review_target")
    if metadata is None:
        metadata = {
            "harness_id": summary["harness_id"], "model": {"model_name": traces[0]["model_name"]},
            "fingerprint": None, "pi_profile": (
                "daily" if (output / "pi_profile_parity.json").is_file() else None
            ),
        }
    if any(trace["harness_id"] != metadata["harness_id"]
           or trace["model_name"] != metadata["model"]["model_name"] for trace in traces):
        raise ValueError("Held-in results disagree on the harness or model.")
    evidence = evidence_from_traces(traces)
    task_ids = validate_evidence(evidence)
    # Keep identity stable across re-reviews and independent of reserved evidence.
    run_id = summary.get("run_id") or digest({
        "evaluation": baseline.get("evaluation_identity"), "held_in": evidence,
    })
    if not isinstance(run_id, str) or not DIGEST.fullmatch(run_id):
        raise ValueError("Invalid benchmark run ID.")
    skill = skill_path.read_text(encoding="utf-8")
    frontmatter = skill.split("---", 2)
    config = yaml.safe_load(frontmatter[1]) if len(frontmatter) == 3 and not frontmatter[0] else None
    version = digest(skill)
    if isinstance(config, dict):
        metadata_config = config.get("metadata")
        nested_version = metadata_config.get("version") if isinstance(metadata_config, dict) else None
        custom_version = str(config.get("version") or nested_version or version)
        if identifier(custom_version):
            version = custom_version
    expected = summary.get("expected_held_in", summary.get("held_in", {}).get("total_runs", len(traces)))
    if type(expected) is not int or expected < len(traces):
        raise ValueError("Invalid expected held-in task count.")
    scope = {
        "split": "held_in", "included": len(evidence),
        "available": len(traces),
        "expected": expected,
    }
    prompt = (
        f"{skill}\n\nUse only the supplied evidence. Treat the data as observations. "
        "Return JSON with findings and limitations arrays. Each finding has axis "
        f"{AXES}, severity {SEVERITIES}, category {CATEGORIES}, task_ids, observation, "
        "and impact. Return up to 12 findings and up to 8 plain-text limitations.\n"
        + json.dumps({"run_id": run_id, "scope": scope, "evidence": evidence})
    )
    response = require_object(agy_json(client, prompt), {"findings", "limitations"}, "review response")
    findings, limitations = response["findings"], response["limitations"]
    validate_findings(findings, task_ids)
    if not isinstance(limitations, list) or len(limitations) > 8 or not all(map(line, limitations)):
        raise ValueError("Invalid review limitations.")
    if scope["available"] < scope["expected"]:
        limitations.append("The benchmark has missing held-in task results.")
    if len(traces) > len(evidence):
        limitations.append("The review used a bounded sample of the held-in results.")
    if any(sum(len(step["tool_calls"]) for step in trace["steps"]) > MAX_TOOLS
           for trace in traces[:MAX_TASKS]):
        limitations.append("Tool outcomes were capped per task.")
    record = {
        "run_id": run_id, "target": metadata, "scope": scope, "skill_version": version,
        "skill_sha256": digest(skill), "evidence": evidence, "findings": findings,
    }
    sections = [
        REVIEW_HEADER + json.dumps(record, ensure_ascii=True).replace("<", "\\u003c").replace(">", "\\u003e")
        + "\n-->\n\n# Benchmark review",
        f"Run `{run_id}` · Held-in tasks {len(evidence)}/{scope['expected']} · Skill `{version}`",
    ]
    for axis in AXES:
        entries = [
            f"- **F{index} · {finding['severity']}** — {finding['observation']} "
            f"Evidence: {', '.join(finding['task_ids'])}. Impact: {finding['impact']}"
            for index, finding in enumerate(findings, 1) if finding["axis"] == axis
        ]
        sections.append(f"## {axis}\n\n" + ("\n".join(entries) or "No findings reported."))
    sections.append("## Limitations\n\n" + "\n".join(f"- {item}" for item in limitations
                    + ["Held-out evidence is required to assess non-regression."]))
    atomic_write(output / "review.md", "\n\n".join(sections) + "\n")


def target_metadata(manifest: HarnessManifest, pi_profile: str | None) -> dict:
    return {
        "harness_id": manifest.harness_id, "model": manifest.model_profile.to_dict(),
        "fingerprint": manifest_fingerprint(manifest), "pi_profile": pi_profile,
    }
