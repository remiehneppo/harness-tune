"""Isolated Patcher: Materialize candidate harnesses into separate directories without touching baseline."""

from __future__ import annotations
import fnmatch
import re
import shutil
import yaml
from pathlib import Path
from typing import List, Optional
from harness_tune.core.manifest import HarnessManifest
from harness_tune.core.proposer import HarnessCandidate, DeclarativePatch


def patch_format(path: Path) -> str:
    if path.suffix in {".yaml", ".yml"}:
        return "yaml"
    return "markdown" if path.suffix == ".md" else "text"


class IsolatedPatcher:
    """Clones baseline harness into a dedicated isolated directory and applies bounded patches."""

    def __init__(self, excluded_root: Path | None = None):
        self.excluded_root = excluded_root.resolve() if excluded_root else None

    def materialize(
        self,
        baseline_manifest: HarnessManifest,
        candidate: HarnessCandidate,
        output_base_dir: Path | str,
    ) -> HarnessManifest:
        output_base = Path(output_base_dir).resolve()
        directory_name = f"{baseline_manifest.harness_id}_{candidate.candidate_id}"
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", directory_name) or directory_name in (".", ".."):
            raise ValueError("Harness and candidate IDs must form a safe directory name.")
        candidate_dir = output_base / directory_name

        # 1. Clean and duplicate baseline directory

        source_dir = baseline_manifest.base_dir
        if not source_dir or not source_dir.exists():
            raise FileNotFoundError(f"Baseline harness directory not found: {source_dir}")

        source_dir = source_dir.resolve()
        if source_dir.is_relative_to(output_base):
            raise ValueError("Candidate output must not contain the baseline harness.")

        for patch in candidate.patches:
            self.validated_target(source_dir, baseline_manifest, patch)

        def ignore_output(directory: str, names: list[str]) -> set[str]:
            return {
                name for name in names
                if name in {"__pycache__", ".git", ".pi"}
                or (Path(directory) / name).resolve() in {output_base, self.excluded_root}
            }

        if candidate_dir.exists():
            shutil.rmtree(candidate_dir)
        shutil.copytree(
            source_dir,
            candidate_dir,
            ignore=ignore_output,
            symlinks=True,
        )

        # 2. Verify and apply each patch
        for patch in candidate.patches:
            self.apply_patch(candidate_dir, baseline_manifest, patch)

        # 3. Save new candidate manifest in the isolated directory
        manifest_rel_path = baseline_manifest.manifest_rel_path
        if not manifest_rel_path:
            manifest_rel_path = (
                "configs/harness.manifest.json" if (candidate_dir / "configs").exists()
                else "harness.manifest.json"
            )
        if baseline_manifest.is_protected(manifest_rel_path):
            raise PermissionError(f"Candidate manifest path is protected: {manifest_rel_path}")
        candidate_manifest_path = candidate_dir / manifest_rel_path

        updated_manifest = HarnessManifest(
            harness_id=f"{baseline_manifest.harness_id}_{candidate.candidate_id}",
            version=f"{baseline_manifest.version}+{candidate.candidate_id}",
            model_profile=baseline_manifest.model_profile,
            surfaces=baseline_manifest.surfaces,
            immutable_boundaries=baseline_manifest.immutable_boundaries,
            base_dir=candidate_dir,
            manifest_rel_path=manifest_rel_path,
        )
        updated_manifest.save(candidate_manifest_path)
        return updated_manifest

    @staticmethod
    def normalize_rel(rel_path: str) -> str:
        """Normalize a relative harness path using forward slashes."""
        parts = [p for p in rel_path.replace("\\", "/").split("/") if p and p != "."]
        return "/".join(parts)

    _normalize_rel = normalize_rel

    def _is_declared_surface_target(
        self, manifest: HarnessManifest, surface: str, rel_str: str
    ) -> bool:
        norm_target = self.normalize_rel(rel_str)
        surface_val = manifest.surfaces.get(surface)
        if surface_val is None:
            return False

        if surface == "skills" and isinstance(surface_val, dict):
            active_entries = [str(entry) for entry in manifest.skill_entries()]
            if any(norm_target == self.normalize_rel(entry) for entry in active_entries):
                return True
            allowed_entries = [
                str(surface_val[key]) for key in ("path", "repo_dir") if key in surface_val
            ]
        else:
            allowed_entries = manifest.surface_paths(surface, include_repo_dir=True)

        for entry in allowed_entries:
            norm_entry = self.normalize_rel(entry)
            if norm_target == norm_entry:
                return True
            if surface == "skills":
                if norm_target.startswith(norm_entry.rstrip("/") + "/"):
                    return True
                if fnmatch.fnmatch(norm_target, norm_entry):
                    return True
        return False

    def validated_target(
        self,
        root_dir: Path,
        manifest: HarnessManifest,
        patch: DeclarativePatch,
    ) -> Path:
        """Validate and resolve a bounded patch target inside ``root_dir``."""
        rel_str = str(patch.target_file).replace("\\", "/")

        # Security check: Never edit immutable boundaries or path traversal
        if manifest.is_protected(rel_str):
            raise PermissionError(
                f"Patch attempted to modify immutable boundary '{rel_str}'! Denied."
            )

        if patch.surface not in manifest.ALLOWED_SURFACES:
            raise ValueError(
                f"Invalid surface '{patch.surface}'. Allowed: {sorted(manifest.ALLOWED_SURFACES)}"
            )

        root_resolved = root_dir.resolve()
        target_path = (root_resolved / rel_str).resolve()
        try:
            target_path.relative_to(root_resolved)
        except ValueError as exc:
            raise PermissionError(
                f"Patch target '{rel_str}' escapes harness directory '{root_resolved}'! Denied."
            ) from exc

        prompt = manifest.surfaces.get("system_prompt")
        prompt_rel = manifest.surface_path("system_prompt")
        if isinstance(prompt, dict) and prompt.get("immutable_sections") and prompt_rel:
            declared_prompt = root_resolved / self.normalize_rel(prompt_rel)
            if declared_prompt != declared_prompt.resolve():
                raise ValueError("An immutable prompt must use its canonical path.")

        verification = manifest.surface_path("verification_policy")
        if patch.surface == "verification_policy" or (
            verification and target_path == (root_resolved / verification).resolve()
        ):
            raise PermissionError("Verification policy is controlled by the evaluator.")

        if not self._is_declared_surface_target(manifest, patch.surface, rel_str):
            raise PermissionError(
                f"Patch target '{rel_str}' is not declared under surface '{patch.surface}'! Denied."
            )

        resolved_rel = target_path.relative_to(root_resolved).as_posix()
        if manifest.is_protected(resolved_rel) or resolved_rel == manifest.manifest_rel_path:
            raise PermissionError("Patch target resolves to a protected path.")
        if not self._is_declared_surface_target(manifest, patch.surface, resolved_rel):
            raise PermissionError("Patch target resolves outside its declared surface.")
        if resolved_rel != self.normalize_rel(rel_str):
            raise ValueError("Patch targets must use their declared canonical path.")
        return target_path

    _validated_target = validated_target

    def apply_patch(self, root_dir: Path, manifest: HarnessManifest, patch: DeclarativePatch) -> None:
        """Apply a validated declarative patch inside ``root_dir``."""
        target_path = self.validated_target(root_dir, manifest, patch)
        file_format = patch_format(target_path)
        prompt = manifest.surfaces.get("system_prompt")
        prompt_rel = manifest.surface_path("system_prompt")
        immutable_sections = prompt.get("immutable_sections") if isinstance(prompt, dict) else None
        if immutable_sections and prompt_rel and target_path == (root_dir / prompt_rel).resolve():
            if not isinstance(immutable_sections, list) or not all(
                isinstance(section, str) and section.strip() for section in immutable_sections
            ):
                raise ValueError("Immutable prompt sections must be a list of headings.")
            if file_format != "markdown" or not target_path.is_file():
                raise ValueError("Immutable prompt sections require an existing Markdown prompt.")
            original = target_path.read_text(encoding="utf-8")
            updated = self._render_markdown(original, patch)
            for section in immutable_sections:
                before = self._immutable_section(original, section)
                if not before or self._immutable_section(updated, section) != before:
                    raise PermissionError(f"Patch changes or obscures immutable prompt section {section!r}.")
            target_path.write_text(updated, encoding="utf-8")
            return

        if not target_path.exists():
            target_path.parent.mkdir(parents=True, exist_ok=True)
            target_path.write_text("{}\n" if file_format == "yaml" else "", encoding="utf-8")

        if file_format == "yaml":
            self._patch_yaml(target_path, patch)
        elif file_format == "markdown":
            original = target_path.read_text(encoding="utf-8")
            target_path.write_text(self._render_markdown(original, patch), encoding="utf-8")
        else:
            self._patch_text(target_path, patch)

    _apply_patch = apply_patch

    @staticmethod
    def _immutable_section(content: str, name: str) -> str | None:
        def normalize(title):
            return re.sub(r"[_\s-]+", " ", title.strip().strip("#").strip()).casefold()

        # A heading hidden inside an HTML comment or a fenced block is absent.
        hidden = r"<!--.*?(?:-->|\Z)|^[ \t]{0,3}(`{3,}|~{3,})[^\n]*\n.*?(?:^[ \t]{0,3}\1[ \t]*$|\Z)"
        visible = re.sub(hidden, lambda match: re.sub(r"[^\r\n]", " ", match[0]),
                         content, flags=re.MULTILINE | re.DOTALL)
        headings = [
            (match.start(), len(match[1]), normalize(match[2]))
            for match in re.finditer(r"^[ \t]{0,3}(#{1,6})[ \t]+([^\r\n]+)", visible, re.MULTILINE)
        ]
        matches = [index for index, (_, _, title) in enumerate(headings) if title == normalize(name)]
        if len(matches) != 1:
            return None
        index = matches[0]
        start, level, _ = headings[index]
        end = next((offset for offset, depth, _ in headings[index + 1:] if depth <= level), len(content))
        return content[start:end].rstrip("\r\n")

    def _patch_yaml(self, path: Path, patch: DeclarativePatch) -> None:
        if patch.operation == "replace_content":
            if isinstance(patch.value, (dict, list)):
                with open(path, "w", encoding="utf-8") as f:
                    yaml.safe_dump(patch.value, f, default_flow_style=False, sort_keys=False)
            else:
                parsed = yaml.safe_load(str(patch.value))
                if not isinstance(parsed, dict):
                    raise ValueError("replace_content on YAML must produce a mapping")
                with open(path, "w", encoding="utf-8") as f:
                    yaml.safe_dump(parsed, f, default_flow_style=False, sort_keys=False)
            return

        content = path.read_text(encoding="utf-8")
        data = yaml.safe_load(content) or {}

        keys = [k for k in patch.path.strip("/").split("/") if k]
        if not keys:
            raise ValueError("YAML patch requires non-empty path for replace_key")
        curr = data
        for k in keys[:-1]:
            if k not in curr or not isinstance(curr[k], dict):
                curr[k] = {}
            curr = curr[k]

        curr[keys[-1]] = patch.value

        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(data, f, default_flow_style=False, sort_keys=False)

    @staticmethod
    def _find_markdown_section_span(lines: List[str], target_heading: str) -> tuple[int, int, int]:
        """Locate (start_idx, end_idx, heading_level) for a Markdown heading matching target_heading."""
        needle = re.sub(r"^#+\s*", "", target_heading).strip().lower()
        heading_re = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
        headings: List[tuple[int, int, str]] = []
        for idx, line in enumerate(lines):
            m = heading_re.match(line)
            if m:
                headings.append((idx, len(m.group(1)), m.group(2).strip()))

        match_pos: Optional[int] = None
        for pos, (_, _, title) in enumerate(headings):
            if title.lower() == needle:
                match_pos = pos
                break
        if match_pos is None and needle:
            for pos, (_, _, title) in enumerate(headings):
                if needle in title.lower() or title.lower() in needle:
                    match_pos = pos
                    break
        if match_pos is None:
            return -1, -1, 2

        start_idx, level, _ = headings[match_pos]
        end_idx = len(lines)
        for next_idx, next_level, _ in headings[match_pos + 1 :]:
            if next_level <= level:
                end_idx = next_idx
                break
        return start_idx, end_idx, level

    def _render_markdown(self, content: str, patch: DeclarativePatch) -> str:
        if patch.operation == "append_rule":
            header = patch.path.strip() or "Rule"
            addition = f"\n\n### {header}\n- {patch.value}\n"
            content += addition
        elif patch.operation == "append_content":
            addition = str(patch.value)
            if content and not content.endswith("\n"):
                content += "\n"
            content += "\n" + addition.lstrip("\n") + "\n"
        elif patch.operation == "replace_content":
            content = str(patch.value)
        elif patch.operation == "replace_section":
            lines = content.splitlines()
            start_idx, end_idx, level = self._find_markdown_section_span(lines, patch.path)
            raw_val = str(patch.value).strip()
            clean_title = patch.path.lstrip("#").strip() or "Section"
            if raw_val.startswith("#"):
                new_block = raw_val.splitlines()
            else:
                new_block = [f"{'#' * level} {clean_title}", raw_val]
            if start_idx == -1:
                if content and not content.endswith("\n"):
                    content += "\n"
                content += "\n" + "\n".join(new_block) + "\n"
            else:
                updated = lines[:start_idx] + new_block + ([""] if end_idx < len(lines) else []) + lines[end_idx:]
                content = "\n".join(updated).rstrip() + "\n"
        elif patch.operation == "delete_section":
            lines = content.splitlines()
            start_idx, end_idx, _ = self._find_markdown_section_span(lines, patch.path)
            if start_idx != -1:
                updated = lines[:start_idx] + lines[end_idx:]
                content = "\n".join(updated).strip() + ("\n" if updated else "")
        else:
            raise ValueError(f"Unsupported markdown operation: {patch.operation}")
        return content

    def _patch_text(self, path: Path, patch: DeclarativePatch) -> None:
        if patch.operation == "replace_content":
            path.write_text(str(patch.value), encoding="utf-8")
        else:
            with open(path, "a", encoding="utf-8") as f:
                f.write(f"\n{patch.value}\n")
