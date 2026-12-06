"""Shared IO, hashing, and path/checkpoint validation utilities."""

from __future__ import annotations

import hashlib
import inspect
import json
import re
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any


_SAFE_TASK_ID_RE = re.compile(r"[A-Za-z0-9_.-]+")


def stable_digest(value: Any) -> str:
    """Return deterministic SHA-256 hex digest of a JSON-serializable object."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def atomic_write(path: Path, content: str) -> None:
    """Atomically write UTF-8 text to ``path`` using a sibling temp file."""
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(content)
            handle.flush()
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def atomic_write_json(path: Path, payload: Any) -> None:
    """Atomically write formatted JSON (with trailing newline) to ``path``."""
    atomic_write(path, json.dumps(payload, indent=2) + "\n")


def sha256_file(path: Path) -> str:
    """Stream ``path`` in 1 MiB chunks and return its SHA-256 hex digest."""
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def validate_task_id(task_id: str) -> str:
    """Validate that ``task_id`` is a safe single path-component identifier."""
    if not isinstance(task_id, str) or not task_id or task_id in {".", ".."} or not _SAFE_TASK_ID_RE.fullmatch(task_id):
        raise ValueError(f"Invalid task ID: {task_id!r}")
    return task_id


def safe_task_workspace(base: Path, task_id: str) -> Path:
    """Resolve ``base / f'run_{task_id}'`` while enforcing containment inside ``base``."""
    validate_task_id(task_id)
    base_resolved = base.resolve()
    task_ws = (base_resolved / f"run_{task_id}").resolve()
    if not task_ws.is_relative_to(base_resolved):
        raise ValueError(f"Task workspace escapes base directory: {task_id!r}")
    return task_ws


def supports_checkpoint_file(benchmark: Any) -> bool:
    """Return True if ``benchmark.run_evaluation`` accepts a ``checkpoint_file`` parameter."""
    return "checkpoint_file" in inspect.signature(benchmark.run_evaluation).parameters
