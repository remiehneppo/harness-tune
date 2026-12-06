"""Harness Manifest and typed editable surfaces."""

from __future__ import annotations
import fnmatch
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional
from harness_tune.core.io_utils import sha256_file


@dataclass
class ModelProfile:
    provider: str
    model_name: str
    tier: str = "general"
    context_window: int = 128000
    temperature: float = 0.0
    thinking_level: Optional[str] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ModelProfile:
        return cls(
            provider=data.get("provider", "unknown"),
            model_name=data.get("model_name", "unknown"),
            tier=data.get("tier", "general"),
            context_window=data.get("context_window", 128000),
            temperature=data.get("temperature", 0.0),
            thinking_level=data.get("thinking_level"),
        )

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "provider": self.provider,
            "model_name": self.model_name,
            "tier": self.tier,
            "context_window": self.context_window,
            "temperature": self.temperature,
        }
        if self.thinking_level is not None:
            payload["thinking_level"] = self.thinking_level
        return payload


@dataclass
class HarnessManifest:
    harness_id: str
    version: str
    model_profile: ModelProfile
    surfaces: Dict[str, Any]
    immutable_boundaries: List[str] = field(
        default_factory=lambda: ["secrets/**", "auth/**", "billing/**", "sandbox/**"]
    )
    base_dir: Optional[Path] = None
    manifest_rel_path: Optional[str] = None

    ALLOWED_SURFACES = {
        "system_prompt",
        "skills",
        "tool_policy",
        "runtime_policy",
        "memory_policy",
        "verification_policy",
    }

    def skill_entries(self) -> list:
        """Decode the manifest's skill selection without validating file paths."""
        return self._decode_skill_entries(self.surfaces.get("skills"))

    def surface_path(self, surface_name: str, default: Optional[str] = None) -> Optional[str]:
        """Return the primary string path for a surface (handling str or {'path': ...} dicts)."""
        val = self.surfaces.get(surface_name)
        if isinstance(val, str):
            return val
        if isinstance(val, dict) and isinstance(val.get("path"), str):
            return val["path"]
        return default

    def surface_paths(self, surface_name: str, *, include_repo_dir: bool = False) -> List[str]:
        """Return all declared string paths for ``surface_name``."""
        return self._extract_surface_paths(
            surface_name, self.surfaces.get(surface_name), include_repo_dir=include_repo_dir
        )

    def iter_all_surface_paths(self) -> List[str]:
        """Return all unique declared surface paths across ``self.surfaces`` in order."""
        seen: List[str] = []
        for name, val in self.surfaces.items():
            for path in self._extract_surface_paths(name, val, include_repo_dir=False):
                if path not in seen:
                    seen.append(path)
        return seen

    @classmethod
    def _extract_surface_paths(
        cls, surface_name: str, val: Any, *, include_repo_dir: bool = False
    ) -> List[str]:
        paths: List[str] = []
        if surface_name == "skills":
            if isinstance(val, dict):
                paths.extend(p for p in cls._decode_skill_entries(val) if isinstance(p, str))
                if include_repo_dir:
                    for key in ("path", "repo_dir"):
                        if isinstance(val.get(key), str):
                            paths.append(val[key])
            elif isinstance(val, str):
                paths.append(val)
            elif isinstance(val, list):
                paths.extend(item for item in val if isinstance(item, str))
            return paths

        if isinstance(val, str):
            paths.append(val)
        elif isinstance(val, list):
            paths.extend(item for item in val if isinstance(item, str))
        elif isinstance(val, dict):
            if isinstance(val.get("path"), str):
                paths.append(val["path"])
            if include_repo_dir and isinstance(val.get("repo_dir"), str):
                paths.append(val["repo_dir"])
        return paths

    @staticmethod
    def _decode_skill_entries(value) -> list:
        if isinstance(value, dict):
            value = value.get("active_skills", [])
        if value is None:
            return []
        if isinstance(value, str):
            return [value]
        if isinstance(value, list):
            return list(value)
        raise ValueError("Manifest skills must specify paths or a list of active_skills.")

    @classmethod
    def _iter_surface_paths(cls, surfaces: Dict[str, Any]) -> List[str]:
        paths: List[str] = []
        for name, val in surfaces.items():
            paths.extend(cls._extract_surface_paths(name, val, include_repo_dir=False))
        return paths

    @classmethod
    def _resolve_base_dir(cls, path: Path, surfaces: Dict[str, Any]) -> tuple[Path, str]:
        parent = path.parent
        if parent.name == "configs":
            grandparent = parent.parent
            surface_paths = cls._iter_surface_paths(surfaces)
            has_prefixed_surface = any(
                s.replace("\\", "/").lstrip("./").startswith(("configs/", "prompts/", "skills/"))
                for s in surface_paths
            )
            exists_under_grandparent = any(
                (grandparent / s).exists() and not (parent / s).exists()
                for s in surface_paths
            )
            if exists_under_grandparent or has_prefixed_surface:
                return grandparent, f"configs/{path.name}"
        return parent, path.name

    @classmethod
    def load(cls, manifest_path: Path | str) -> HarnessManifest:
        path = Path(manifest_path).resolve()
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        profile_data = data.get("model_profile", {})
        profile = ModelProfile.from_dict(profile_data)

        surfaces = data.get("surfaces", {})
        for surface_name in surfaces:
            if surface_name not in cls.ALLOWED_SURFACES:
                raise ValueError(
                    f"Invalid surface '{surface_name}'. Allowed: {sorted(cls.ALLOWED_SURFACES)}"
                )

        base_dir, manifest_rel_path = cls._resolve_base_dir(path, surfaces)

        return cls(
            harness_id=data["harness_id"],
            version=data.get("version", "1.0.0"),
            model_profile=profile,
            surfaces=surfaces,
            immutable_boundaries=data.get(
                "immutable_boundaries",
                ["secrets/**", "auth/**", "billing/**", "sandbox/**"],
            ),
            base_dir=base_dir,
            manifest_rel_path=manifest_rel_path,
        )

    def evaluation_identity(self) -> dict:
        def surface_files(value, include_companions=False):
            if isinstance(value, str):
                if not self.base_dir:
                    return {}
                path = self.base_dir / value
                if include_companions and path.is_file() and path.parent != self.base_dir:
                    path = path.parent
                return file_digests(path)
            if isinstance(value, (list, tuple)):
                return [surface_files(item, include_companions) for item in value]
            if isinstance(value, dict):
                return {key: surface_files(item) for key, item in value.items()}
            return {}

        return {
            "id": self.harness_id,
            "version": self.version,
            "model": self.model_profile.to_dict(),
            "surfaces": self.surfaces,
            "files": {
                name: surface_files(value, include_companions=name == "skills")
                for name, value in self.surfaces.items()
            },
        }

    def is_protected(self, file_path: str) -> bool:
        raw = file_path.replace("\\", "/")
        if raw.startswith("/") or Path(file_path).is_absolute():
            return True
        parts = [p for p in raw.split("/") if p and p != "."]
        if ".." in parts:
            return True
        normalized = "/".join(parts)
        for pattern in [
            "secrets/**", "auth/**", "billing/**", "sandbox/**", *self.immutable_boundaries
        ]:
            if fnmatch.fnmatch(normalized, pattern) or fnmatch.fnmatch(normalized, f"*/{pattern}"):
                return True
        return False

    def save(self, target_path: Path | str) -> None:
        target = Path(target_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "harness_id": self.harness_id,
            "version": self.version,
            "model_profile": self.model_profile.to_dict(),
            "surfaces": self.surfaces,
            "immutable_boundaries": self.immutable_boundaries,
        }
        with open(target, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

def file_digests(path: Path) -> dict[str, str]:
    files = sorted(path.rglob("*")) if path.is_dir() else [path]
    return {
        str(file.relative_to(path)) if file != path else ".": sha256_file(file)
        for file in files if file.is_file()
    }
