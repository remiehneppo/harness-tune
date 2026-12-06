"""File-backed atomic state store for the Harness Evolution MCP Control Plane."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

from harness_tune.core.io_utils import atomic_write_json, validate_task_id
from harness_tune.core.manifest import HarnessManifest
from harness_tune.core.registry import HarnessRegistry
from harness_tune.core.rollout import CanaryRolloutController

_SAFE_VERSION_RE = re.compile(r"[A-Za-z0-9_.+-]+")


def validate_version(version: str) -> str:
    """Validate a harness SemVer/build version string without allowing path traversal."""
    if not isinstance(version, str) or not version or version in {".", ".."} or not _SAFE_VERSION_RE.fullmatch(version):
        raise ValueError(f"Invalid harness version: {version!r}")
    return version


class ControlPlaneStore:
    """Manages isolated, path-validated persistence for MCP tools and resources."""

    def __init__(self, state_dir: Path | str):
        self.state_dir = Path(state_dir).resolve()
        self.traces_dir = self.state_dir / "traces"
        self.failures_dir = self.state_dir / "failures"
        self.evals_dir = self.state_dir / "evals"
        self.candidates_dir = self.state_dir / "candidates"
        self.work_dir = self.state_dir / "work"
        self.index_file = self.state_dir / "index.json"

        for directory in (
            self.state_dir,
            self.traces_dir,
            self.failures_dir,
            self.evals_dir,
            self.candidates_dir,
            self.work_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

        self.registry = HarnessRegistry(self.state_dir / "registry")
        self.rollout = CanaryRolloutController(self.state_dir / "rollout")

    @staticmethod
    def _safe_json_file(directory: Path, item_id: str) -> Path:
        validate_task_id(item_id)
        base = directory.resolve()
        path = (base / f"{item_id}.json").resolve()
        if not path.is_relative_to(base):
            raise ValueError(f"Path escapes control plane directory: {item_id!r}")
        return path

    @staticmethod
    def _list_ids(directory: Path) -> List[str]:
        return sorted(p.stem for p in directory.glob("*.json") if p.is_file())

    def _save_doc(self, directory: Path, item_id: str, payload: Dict[str, Any]) -> Path:
        path = self._safe_json_file(directory, item_id)
        atomic_write_json(path, payload)
        return path

    def _load_doc(self, directory: Path, item_id: str, label: str) -> Dict[str, Any]:
        path = self._safe_json_file(directory, item_id)
        if not path.is_file():
            raise FileNotFoundError(f"{label} not found: {item_id}")
        return json.loads(path.read_text(encoding="utf-8"))

    def save_traces(self, run_id: str, payload: Dict[str, Any]) -> Path:
        return self._save_doc(self.traces_dir, run_id, payload)

    def load_traces(self, run_id: str) -> Dict[str, Any]:
        return self._load_doc(self.traces_dir, run_id, "Trace run")

    def list_run_ids(self) -> List[str]:
        return self._list_ids(self.traces_dir)

    def save_failure_cluster(self, cluster_id: str, payload: Dict[str, Any]) -> Path:
        return self._save_doc(self.failures_dir, cluster_id, payload)

    def load_failure_cluster(self, cluster_id: str) -> Dict[str, Any]:
        return self._load_doc(self.failures_dir, cluster_id, "Failure cluster")

    def list_cluster_ids(self) -> List[str]:
        return self._list_ids(self.failures_dir)

    def save_eval(self, experiment_id: str, payload: Dict[str, Any]) -> Path:
        return self._save_doc(self.evals_dir, experiment_id, payload)

    def load_eval(self, experiment_id: str) -> Dict[str, Any]:
        return self._load_doc(self.evals_dir, experiment_id, "Evaluation experiment")

    def list_experiment_ids(self) -> List[str]:
        return self._list_ids(self.evals_dir)

    def _load_harness_index(self) -> Dict[str, Dict[str, str]]:
        if not self.index_file.is_file():
            return {}
        raw = json.loads(self.index_file.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}

    def register_harness(self, manifest: HarnessManifest) -> None:
        validate_task_id(manifest.harness_id)
        validate_version(manifest.version)
        if not manifest.base_dir or not manifest.manifest_rel_path:
            raise ValueError("Registered manifest must have base_dir and manifest_rel_path.")
        index = self._load_harness_index()
        versions = index.setdefault(manifest.harness_id, {})
        versions[manifest.version] = str((manifest.base_dir / manifest.manifest_rel_path).resolve())
        atomic_write_json(self.index_file, index)

    def resolve_harness(self, harness_id: str, version: str) -> HarnessManifest:
        validate_task_id(harness_id)
        validate_version(version)
        index = self._load_harness_index()
        manifest_path = index.get(harness_id, {}).get(version)
        if not manifest_path:
            raise FileNotFoundError(f"Harness not found: {harness_id}/{version}")
        return HarnessManifest.load(manifest_path)

    def list_harnesses(self) -> List[Tuple[str, str]]:
        index = self._load_harness_index()
        return [
            (harness_id, version)
            for harness_id, versions in sorted(index.items())
            for version in sorted(versions)
        ]

    def list_harness_ids(self) -> List[str]:
        ids = set(self._load_harness_index().keys())
        for node in self.registry.history:
            if node.lineage_id:
                ids.add(node.lineage_id)
            if node.harness_id:
                ids.add(node.harness_id)
        if self.rollout.state is not None:
            ids.add(self.rollout.state.harness_id)
        return sorted(ids)
