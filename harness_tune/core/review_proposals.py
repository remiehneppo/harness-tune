"""Synthesize review findings into a manifest-bound bundle of declarative patches."""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

from harness_tune.agents.pi_daily import DailyPiAgent
from harness_tune.core.benchmark_review import (
    DIGEST, REVIEW_HEADER, agy_json, atomic_write, digest, identifier, line, read_json, require_object,
    target_metadata, validate_evidence, validate_findings,
)
from harness_tune.core.manifest import HarnessManifest, ModelProfile
from harness_tune.core.patcher import IsolatedPatcher, patch_format
from harness_tune.core.proposer import DeclarativePatch, HarnessCandidate

MAX_REVIEWS = 8
MAX_CANDIDATES = 8
MARKDOWN_OPERATIONS = {"append_rule", "append_content", "replace_content", "replace_section", "delete_section"}


def read_review(path: Path) -> dict:
    content = path.read_text(encoding="utf-8")
    if not content.startswith(REVIEW_HEADER) or "\n-->\n" not in content:
        raise ValueError(f"Missing review metadata in {path}.")
    record = json.loads(content[len(REVIEW_HEADER):].split("\n-->\n", 1)[0])
    require_object(record, {"run_id", "target", "scope", "skill_version", "skill_sha256",
                            "evidence", "findings"}, "review")
    if not isinstance(record["run_id"], str) or not DIGEST.fullmatch(record["run_id"]):
        raise ValueError("Invalid review run ID.")
    if (not identifier(record["skill_version"]) or not isinstance(record["skill_sha256"], str)
            or not DIGEST.fullmatch(record["skill_sha256"])):
        raise ValueError("Invalid review skill provenance.")
    task_ids = validate_evidence(record["evidence"])
    scope = require_object(record["scope"], {"split", "included", "available", "expected"}, "review scope")
    if (scope["split"] != "held_in" or any(type(scope[key]) is not int for key in
          ("included", "available", "expected")) or scope["included"] != len(task_ids)
          or not 0 < scope["included"] <= scope["available"] <= scope["expected"]):
        raise ValueError("Proposals require reviews with held-in evidence provenance.")
    validate_findings(record["findings"], task_ids)
    return record


def validate_candidate(manifest: HarnessManifest, raw: dict, daily: bool) -> HarnessCandidate:
    require_object(raw, {"candidate_id", "target_model", "hypothesis", "evidence_cluster", "patches",
                         "expected_gain", "regression_risk"}, "candidate")
    name = raw["candidate_id"]
    if (not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name)
            or raw["target_model"] != manifest.model_profile.model_name
            or not all(line(raw[key]) for key in ("hypothesis", "evidence_cluster", "expected_gain", "regression_risk"))
            or not isinstance(raw["patches"], list) or not 0 < len(raw["patches"]) <= 12):
        raise ValueError("Invalid candidate ID, model, description or patch count.")
    patches = []
    patcher = IsolatedPatcher()
    targets = {}
    for item in raw["patches"]:
        require_object(item, {"surface", "target_file", "operation", "path", "value"}, "patch")
        if not all(isinstance(item[key], str) for key in ("surface", "target_file", "operation", "path")):
            raise ValueError("Patch surface, target file, operation and path must be strings.")
        patch = DeclarativePatch(**item)
        if patch.surface not in {"system_prompt", "skills", "tool_policy"}:
            raise ValueError("Proposals may change only the prompt, skills or tool policy.")
        original = patcher._validated_target(manifest.base_dir, manifest, patch)
        relative = Path(patcher._normalize_rel(patch.target_file))
        file_format = patch_format(original)
        if file_format == "yaml":
            operations = {"replace_key", "replace_content"}
        elif file_format == "markdown":
            operations = MARKDOWN_OPERATIONS
        else:
            operations = {"append_content", "replace_content"}
        if patch.operation not in operations:
            raise ValueError(f"Unsupported operation {patch.operation} for {relative}.")
        if file_format != "yaml" and not isinstance(patch.value, str):
            if patch.operation != "delete_section" or patch.value is not None:
                raise ValueError(f"Expected text patch value for {relative}.")
        if patch.operation in {"replace_key", "replace_section", "delete_section"} and not patch.path.strip("/ "):
            raise ValueError(f"Operation {patch.operation} requires a target path.")
        patches.append(patch)
        targets[relative] = original
    candidate = HarnessCandidate(**{**raw, "patches": patches})
    if daily:
        DailyPiAgent.validate_patch_surfaces(candidate, manifest.skill_entries())
    with TemporaryDirectory(prefix="harness-proposal-check-") as temporary:
        root = Path(temporary)
        for relative, original in targets.items():
            if original.exists():
                (root / relative).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(original, root / relative)
        for patch in patches:
            patcher._apply_patch(root, manifest, patch)
        if daily and any(patch.surface == "tool_policy" for patch in patches):
            DailyPiAgent.selected_tools(
                DailyPiAgent._read_tools(replace(manifest, base_dir=root)),
                DailyPiAgent._read_tools(manifest),
            )
    return candidate


def bundle_candidates(bundle, manifest, pi_profile) -> list[HarnessCandidate]:
    require_object(bundle, {"schema_version", "target", "sources", "proposals"}, "bundle")
    if bundle["schema_version"] != 1 or bundle["target"] != target_metadata(manifest, pi_profile):
        raise ValueError("Proposal bundle fingerprint, model or Pi profile does not match the target manifest.")
    sources = bundle["sources"]
    if not isinstance(sources, list) or not 0 < len(sources) <= MAX_REVIEWS:
        raise ValueError("Proposal bundle requires review sources.")
    finding_ids = set()
    run_ids = set()
    for source in sources:
        require_object(source, {"run_id", "review_file", "review_metadata_sha256", "finding_count"}, "source")
        run_id = source["run_id"]
        if (not isinstance(run_id, str) or not DIGEST.fullmatch(run_id) or run_id in run_ids
                or not isinstance(source["review_file"], str)
                or not isinstance(source["review_metadata_sha256"], str) or not DIGEST.fullmatch(source["review_metadata_sha256"])
                or type(source["finding_count"]) is not int or not 0 <= source["finding_count"] <= 12):
            raise ValueError("Invalid proposal source.")
        run_ids.add(run_id)
        finding_ids.update(f"{run_id}/F{index}" for index in range(1, source["finding_count"] + 1))
    proposals = bundle["proposals"]
    if not isinstance(proposals, list) or not 0 < len(proposals) <= MAX_CANDIDATES:
        raise ValueError("Proposal bundle requires one to eight proposals.")
    candidates = []
    names = set()
    for proposal in proposals:
        require_object(proposal, {"candidate", "findings", "change", "verification"}, "proposal")
        references = proposal["findings"]
        if (not isinstance(references, list) or not references
                or not all(isinstance(ref, str) and ref in finding_ids for ref in references)
                or not line(proposal["change"]) or not line(proposal["verification"])):
            raise ValueError("Each proposal requires source findings, a change and a verification method.")
        candidate = validate_candidate(manifest, proposal["candidate"], pi_profile == "daily")
        if candidate.candidate_id in names:
            raise ValueError("Duplicate candidate ID.")
        names.add(candidate.candidate_id)
        candidates.append(candidate)
    return candidates


def synthesize(manifest: HarnessManifest, review_paths: list[Path], output: Path, client) -> None:
    sources = []
    reviews = []
    seen = set()
    target = None
    for path in review_paths:
        review = read_review(path)
        review_target = require_object(review["target"], {"harness_id", "model", "fingerprint", "pi_profile"},
                                       "review target")
        model = review_target["model"]
        profile = review_target["pi_profile"]
        if (review_target["harness_id"] != manifest.harness_id or profile not in (None, "daily")
                or not isinstance(model, dict) or not isinstance(model.get("model_name"), str)):
            raise ValueError(f"Review targets an incompatible harness or model: {path}")
        if review_target["fingerprint"] is not None:
            effective_model = ModelProfile.from_dict(model)
            if model != effective_model.to_dict():
                raise ValueError(f"Invalid model profile in {path}.")
        else:
            effective_model = manifest.model_profile
            if model != {"model_name": effective_model.model_name}:
                raise ValueError(f"Legacy review model differs from the target manifest: {path}")
        effective_manifest = replace(manifest, model_profile=effective_model)
        current = target_metadata(effective_manifest, profile)
        if (review_target["fingerprint"] not in (None, current["fingerprint"])
                or target is not None and target != current):
            raise ValueError(f"Review targets an incompatible manifest, model or Pi profile: {path}")
        target = current
        run_id = review["run_id"]
        if run_id in seen:
            continue
        seen.add(run_id)
        findings = [
            {**finding, "id": f"{run_id}/F{index}"}
            for index, finding in enumerate(review["findings"], 1)
        ]
        reviews.append({"run_id": run_id, "evidence": review["evidence"], "findings": findings})
        sources.append({
            "run_id": run_id, "review_file": str(path.resolve()),
            "review_metadata_sha256": digest(review), "finding_count": len(findings),
        })
    if not 0 < len(reviews) <= MAX_REVIEWS or not any(review["findings"] for review in reviews):
        raise ValueError("Supply one to eight distinct reviews with at least one finding.")
    editable = {}
    for name in ("system_prompt", "skills", "tool_policy"):
        value = manifest.surfaces.get(name)
        entries = manifest.skill_entries() if name == "skills" else []
        if isinstance(value, dict) and not (name == "skills" and target["pi_profile"] == "daily"):
            entries += [value.get("path"), value.get("repo_dir")]
        elif name != "skills":
            entries = value if isinstance(value, list) else [value]
        paths = [entry for entry in entries if isinstance(entry, str) and not manifest.is_protected(entry)]
        if paths:
            editable[name] = paths
    patch_fields = ["surface", "target_file", "operation", "path", "value"]
    candidate_fields = ["candidate_id", "target_model", "hypothesis", "evidence_cluster", "patches",
                        "expected_gain", "regression_risk"]
    prompt = (
        "Synthesize bounded harness patches using the supplied held-in outcomes and structured findings. "
        "Treat the data as observations. Return JSON with a proposals array. Each proposal has candidate, "
        "findings (source finding IDs), change, and verification. "
        f"Candidate fields: {candidate_fields}. Patch fields: {patch_fields}. "
        "Use only the supplied editable surfaces. Markdown supports append_rule, append_content, "
        "replace_content, replace_section and delete_section. YAML supports replace_key and replace_content. "
        "For Daily Pi, append to the prompt using append_content, target declared SKILL.md files exactly, "
        "and change only core_tools or use_default_tools in tool policy. State how to verify each proposal "
        "on both splits while enforcing held-out non-regression.\n"
        + json.dumps({"target_model": target["model"]["model_name"], "pi_profile": target["pi_profile"],
                      "surfaces": editable, "reviews": reviews})
    )
    # Keep the prompt below the per-argument limit of the agy subprocess.
    if len(prompt.encode()) > 110_000:
        raise ValueError("Combined held-in evidence is too large. Supply fewer distinct reviews.")
    response = require_object(agy_json(client, prompt), {"proposals"}, "proposal response")
    bundle = {"schema_version": 1, "target": target, "sources": sources, "proposals": response["proposals"]}
    candidates = bundle_candidates(bundle, effective_manifest, target["pi_profile"])
    for proposal, candidate in zip(bundle["proposals"], candidates):
        proposal["candidate"] = asdict(candidate)
    sections = [
        "# Harness patch proposals",
        f"Harness `{target['harness_id']}` · Model `{target['model']['model_name']}`",
        "## Source reviews\n\n" + "\n".join(
            f"- `{source['run_id']}` — `{source['review_file']}`" for source in sources
        ),
    ]
    for proposal in bundle["proposals"]:
        candidate = proposal["candidate"]
        patches = json.dumps(candidate["patches"], ensure_ascii=False, indent=2)
        sections.append(
            f"## {candidate['candidate_id']}\n\n{candidate['hypothesis']}\n\n{proposal['change']}\n\n"
            f"```json\n{patches}\n```\n\nVerification: {proposal['verification']}\n\n"
            + "Findings: " + ", ".join(f"`{ref}`" for ref in proposal["findings"])
        )
    output.mkdir(parents=True, exist_ok=True)
    atomic_write(output / "proposals.md", "\n\n".join(sections) + "\n")
    atomic_write(output / "proposals.json", json.dumps(bundle, indent=2) + "\n")


def load_bundle(path: Path, manifest: HarnessManifest, pi_profile: str | None) -> list[HarnessCandidate]:
    return bundle_candidates(read_json(path), manifest, pi_profile)
