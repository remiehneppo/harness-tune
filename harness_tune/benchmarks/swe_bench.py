"""SWE-bench / SWE-bench Lite adapter with dataset loading, git checkout, and predictions export."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from harness_tune.agents.base import AbstractCodingAgent
from harness_tune.benchmarks.base import (
    AbstractBenchmark,
    BenchmarkSplit,
    BenchmarkTask,
    filter_and_split_tasks,
)
from harness_tune.core.io_utils import safe_task_workspace
from harness_tune.core.manifest import HarnessManifest
from harness_tune.core.trace import ExecutionTrace

_SAFE_COMMIT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/~^-]*$")
_DJANGO_NODE_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s+\(([A-Za-z0-9_.]+)\)$")


class SWEBenchAdapter(AbstractBenchmark):
    """Adapter for SWE-bench / SWE-bench Lite JSON/JSONL datasets and local smoke stubs."""

    def __init__(
        self,
        custom_tasks: Optional[List[BenchmarkTask]] = None,
        dataset_path: Optional[str | Path] = None,
        timeout_sec: int = 180,
        limit: Optional[int] = None,
        task_ids: Optional[List[str]] = None,
        repos_dir: Optional[str | Path] = None,
    ):
        if limit is not None and limit < 0:
            raise ValueError("limit must be non-negative.")
        self.custom_tasks = custom_tasks
        self.dataset_path = Path(dataset_path).resolve() if dataset_path else None
        self.timeout_sec = timeout_sec
        self.limit = limit
        self.task_ids = [t.strip() for t in task_ids if t.strip()] if task_ids else None
        self.repos_dir = Path(repos_dir).resolve() if repos_dir else None

    @staticmethod
    def _parse_test_list(raw: Any) -> List[str]:
        if raw is None:
            return []
        if isinstance(raw, list):
            return [str(x) for x in raw if str(x).strip()]
        if isinstance(raw, str):
            stripped = raw.strip()
            if not stripped:
                return []
            if stripped.startswith("["):
                parsed = json.loads(stripped)
                if isinstance(parsed, list):
                    return [str(x) for x in parsed if str(x).strip()]
            return [stripped]
        return []

    def _item_to_task(self, item: Dict[str, Any]) -> BenchmarkTask:
        if "instance_id" in item and "problem_statement" in item:
            problem = str(item["problem_statement"]).strip()
            hints = str(item.get("hints_text") or "").strip()
            instruction = f"{problem}\n\nHints:\n{hints}" if hints else problem
            meta = dict(item.get("metadata") or {})
            for key in ("repo", "base_commit", "version", "test_patch", "split", "environment_setup_commit"):
                if key in item and item[key] is not None and key not in meta:
                    meta[key] = item[key]
            meta["fail_to_pass"] = self._parse_test_list(item.get("FAIL_TO_PASS"))
            meta["pass_to_pass"] = self._parse_test_list(item.get("PASS_TO_PASS"))
            return BenchmarkTask(
                task_id=str(item["instance_id"]),
                dataset_name=str(item.get("dataset_name", "swe_bench")),
                instruction=instruction,
                workspace_template=item.get("workspace_template"),
                verification_script=item.get("verification_script"),
                setup_files=item.get("setup_files", {}),
                setup_script=item.get("setup_script"),
                timeout_sec=int(item.get("timeout_sec", self.timeout_sec)),
                metadata=meta,
            )
        return BenchmarkTask(
            task_id=str(item["task_id"]),
            dataset_name=str(item.get("dataset_name", "swe_bench")),
            instruction=str(item["instruction"]),
            workspace_template=item.get("workspace_template"),
            verification_script=item.get("verification_script"),
            setup_files=item.get("setup_files", {}),
            setup_script=item.get("setup_script"),
            timeout_sec=int(item.get("timeout_sec", self.timeout_sec)),
            metadata=dict(item.get("metadata", {})),
        )

    def _load_tasks_from_dataset(self) -> List[BenchmarkTask]:
        if self.dataset_path is None:
            raise ValueError("dataset_path is required when loading SWE-bench tasks.")
        if not self.dataset_path.is_file():
            raise FileNotFoundError(f"SWE-bench dataset file not found: {self.dataset_path}")
        raw_text = self.dataset_path.read_text(encoding="utf-8")
        if self.dataset_path.suffix.lower() == ".jsonl":
            items = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
        else:
            loaded = json.loads(raw_text)
            if isinstance(loaded, dict):
                items = loaded.get("tasks", loaded.get("instances", []))
            else:
                items = loaded
        if not isinstance(items, list):
            raise ValueError(f"SWE-bench dataset must contain a list of records: {self.dataset_path}")
        return [self._item_to_task(item) for item in items]

    @staticmethod
    def _default_tasks() -> List[BenchmarkTask]:
        return [
            BenchmarkTask(
                task_id="swe_sympy_101",
                dataset_name="swe_bench_lite",
                instruction="Fix AttributeError in sympy.core.expr when comparing complex polynomials.",
                verification_script="python3 -m py_compile solution.py",
                metadata={"repo": "sympy/sympy", "version": "1.4"},
            ),
            BenchmarkTask(
                task_id="swe_django_202",
                dataset_name="swe_bench_lite",
                instruction="Resolve ModelForm validation failure on unique_together foreign keys.",
                verification_script="test -f solution.py",
                metadata={"repo": "django/django", "version": "3.2"},
            ),
            BenchmarkTask(
                task_id="swe_flask_303",
                dataset_name="swe_bench_lite",
                instruction="Ensure request context teardown runs on async view exceptions.",
                verification_script="python3 -m py_compile solution.py",
                metadata={"repo": "pallets/flask", "version": "2.0"},
            ),
            BenchmarkTask(
                task_id="swe_requests_404",
                dataset_name="swe_bench_lite",
                instruction="Preserve auth headers across HTTP 307 redirects to same origin.",
                verification_script="test -f solution.py",
                metadata={"repo": "psf/requests", "version": "2.25"},
            ),
        ]

    def get_split(self) -> BenchmarkSplit:
        if self.custom_tasks is not None:
            return filter_and_split_tasks(
                self.custom_tasks, task_ids=self.task_ids, limit=self.limit
            )
        if self.dataset_path is not None:
            return filter_and_split_tasks(
                self._load_tasks_from_dataset(),
                task_ids=self.task_ids,
                limit=self.limit,
                respect_metadata_split=True,
            )
        return filter_and_split_tasks(
            self._default_tasks(), task_ids=self.task_ids, limit=self.limit
        )

    @staticmethod
    def _validate_contained_dir(base_dir: Path, candidate: Path, label: str) -> Path:
        base_resolved = base_dir.resolve()
        resolved = candidate.resolve()
        if not resolved.is_relative_to(base_resolved):
            raise ValueError(f"{label} escapes base directory: {candidate}")
        return resolved

    def _resolve_repo_source(self, task: BenchmarkTask) -> Optional[Path]:
        if task.workspace_template:
            raw_tpl = str(task.workspace_template)
            tpl = Path(raw_tpl)
            if not tpl.is_absolute() and self.dataset_path is not None:
                if ".." in Path(raw_tpl).parts:
                    raise ValueError(f"workspace_template contains traversal: {raw_tpl!r}")
                base = self.dataset_path.parent
                resolved = self._validate_contained_dir(base, base / tpl, "workspace_template")
                if resolved.is_dir():
                    return resolved
            elif tpl.is_dir():
                return tpl.resolve()

        repo = task.metadata.get("repo")
        if self.repos_dir and isinstance(repo, str) and repo.strip():
            repo_str = repo.strip()
            if repo_str.startswith(("/", "\\", "-")) or ".." in Path(repo_str).parts:
                raise ValueError(f"Unsafe repo identifier: {repo!r}")
            repos_base = self.repos_dir.resolve()
            candidates = (
                repos_base / repo_str.replace("/", "__"),
                repos_base / repo_str,
                repos_base / repo_str.split("/")[-1],
            )
            for cand in candidates:
                resolved = self._validate_contained_dir(repos_base, cand, "repo")
                if resolved.is_dir():
                    return resolved
        return None

    def _prepare_workspace(self, task_ws: Path, task: BenchmarkTask) -> None:
        if task_ws.exists():
            shutil.rmtree(task_ws)
        task_ws.mkdir(parents=True, exist_ok=True)

        repo_source = self._resolve_repo_source(task)
        if repo_source is not None:
            shutil.copytree(repo_source, task_ws, dirs_exist_ok=True, symlinks=True)

        base_resolved = task_ws.resolve()
        for rel_path, content in task.setup_files.items():
            dest = (base_resolved / rel_path).resolve()
            dest.relative_to(base_resolved)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8")

        base_commit = task.metadata.get("base_commit")
        if base_commit and (task_ws / ".git").exists():
            commit_str = str(base_commit).strip()
            if not _SAFE_COMMIT_RE.fullmatch(commit_str):
                raise ValueError(f"Invalid base_commit reference: {base_commit!r}")
            subprocess.run(
                ["git", "-C", str(task_ws), "checkout", "--force", commit_str],
                check=True,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=60,
            )

    @staticmethod
    def _capture_prediction(
        task_ws: Path,
        task: BenchmarkTask,
        harness: HarnessManifest,
        predictions_path: Path,
    ) -> None:
        if not (task_ws / ".git").exists():
            return
        status_proc = subprocess.run(
            ["git", "-C", str(task_ws), "status", "--porcelain", "--untracked-files=all"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=30,
        )
        untracked = [
            line[3:]
            for line in status_proc.stdout.splitlines()
            if line.startswith("?? ")
            and "__pycache__" not in line[3:].split("/")
            and not line[3:].endswith(".pyc")
        ]
        if untracked:
            subprocess.run(
                ["git", "-C", str(task_ws), "add", "-N", "--", *untracked],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=30,
            )
        diff_proc = subprocess.run(
            ["git", "-C", str(task_ws), "diff"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=30,
        )
        record = {
            "instance_id": task.task_id,
            "model_name_or_path": f"{harness.harness_id}:{harness.model_profile.model_name}",
            "model_patch": diff_proc.stdout,
        }
        with predictions_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    @staticmethod
    def _normalize_test_targets(targets: List[str], *, use_pytest: bool) -> List[str]:
        normalized: List[str] = []
        for raw in targets:
            target = str(raw).strip()
            if not target:
                continue
            if target.startswith("-") or "\x00" in target or "\n" in target or "\r" in target:
                raise ValueError(f"Unsafe test target: {raw!r}")
            if not use_pytest:
                django_match = _DJANGO_NODE_RE.fullmatch(target)
                if django_match:
                    target = f"{django_match.group(2)}.{django_match.group(1)}"
                elif "::" in target:
                    file_part, *node_parts = target.split("::")
                    mod_part = file_part.removesuffix(".py").replace("/", ".").replace("\\", ".")
                    target = ".".join([mod_part, *node_parts])
            normalized.append(target)
        return normalized

    @classmethod
    def _verify_git_test_patch(cls, task_ws: Path, task: BenchmarkTask) -> Tuple[bool, str]:
        test_patch = task.metadata.get("test_patch")
        if isinstance(test_patch, str) and test_patch.strip() and (task_ws / ".git").exists():
            apply_proc = subprocess.run(
                ["git", "-C", str(task_ws), "apply", "--whitespace=nowarn", "-"],
                input=test_patch,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=30,
            )
            if apply_proc.returncode != 0:
                return False, f"Failed to apply test_patch: {apply_proc.stderr or apply_proc.stdout}"

        raw_targets = [
            *task.metadata.get("fail_to_pass", []),
            *task.metadata.get("pass_to_pass", []),
        ]
        use_pytest = bool(shutil.which("pytest"))
        targets = cls._normalize_test_targets(raw_targets, use_pytest=use_pytest)
        if use_pytest:
            cmd = [sys.executable, "-m", "pytest", "-q", "--", *targets] if targets else [sys.executable, "-m", "pytest", "-q"]
        else:
            cmd = (
                [sys.executable, "-m", "unittest", *targets]
                if targets
                else [sys.executable, "-m", "unittest", "discover", "-s", ".", "-q"]
            )
        proc = subprocess.run(
            cmd,
            cwd=str(task_ws),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=60,
        )
        output = (proc.stdout + "\n" + proc.stderr).strip()
        return proc.returncode == 0, output

    def run_evaluation(
        self,
        agent: AbstractCodingAgent,
        harness: HarnessManifest,
        tasks: List[BenchmarkTask],
        work_base_dir: str,
    ) -> List[ExecutionTrace]:
        traces: List[ExecutionTrace] = []
        base = Path(work_base_dir).resolve()
        base.mkdir(parents=True, exist_ok=True)
        predictions_path = base / "predictions.jsonl"
        if predictions_path.exists():
            predictions_path.unlink()

        for task in tasks:
            task_ws = safe_task_workspace(base, task.task_id)
            self._prepare_workspace(task_ws, task)

            trace = agent.run_task(
                task_id=task.task_id,
                instruction=task.instruction,
                workspace_dir=str(task_ws),
                harness=harness,
                timeout_sec=task.timeout_sec or self.timeout_sec,
            )

            self._capture_prediction(task_ws, task, harness, predictions_path)
            trace.verifier_status = "not_run"

            if trace.passed and task.verification_script:
                try:
                    res = subprocess.run(
                        ["/bin/bash", "-c", task.verification_script],
                        cwd=str(task_ws),
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        timeout=30,
                    )
                    trace.verifier_status = "passed" if res.returncode == 0 else "failed"
                    if res.returncode != 0:
                        trace.passed = False
                        trace.verifier_output = f"SWE-bench test failure: {res.stderr or res.stdout}"
                except (OSError, subprocess.SubprocessError, ValueError) as ex:
                    trace.passed = False
                    trace.verifier_status = "error"
                    trace.verifier_output = f"SWE-bench verifier error: {str(ex)}"
            elif trace.passed and (task.metadata.get("test_patch") or task.metadata.get("fail_to_pass")):
                try:
                    ver_ok, ver_out = self._verify_git_test_patch(task_ws, task)
                    trace.verifier_status = "passed" if ver_ok else "failed"
                    trace.verifier_output = ver_out or None
                    if not ver_ok:
                        trace.passed = False
                        if not trace.error_summary:
                            trace.error_summary = f"SWE-bench test failure: {ver_out[:200]}"
                except (OSError, subprocess.SubprocessError, ValueError) as ex:
                    trace.passed = False
                    trace.verifier_status = "error"
                    trace.verifier_output = f"SWE-bench verifier error: {str(ex)}"

            traces.append(trace)

        return traces
