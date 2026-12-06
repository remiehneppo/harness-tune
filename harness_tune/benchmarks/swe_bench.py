"""SWE-bench / SWE-bench Lite adapter with dataset loading, git checkout, and predictions export."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from harness_tune.agents.base import AbstractCodingAgent
from harness_tune.benchmarks.base import AbstractBenchmark, BenchmarkSplit, BenchmarkTask
from harness_tune.core.io_utils import safe_task_workspace
from harness_tune.core.manifest import HarnessManifest
from harness_tune.core.trace import ExecutionTrace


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
        assert self.dataset_path is not None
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

    def _filter_tasks(self, tasks: List[BenchmarkTask]) -> List[BenchmarkTask]:
        selected = (
            [t for t in tasks if t.task_id in self.task_ids]
            if self.task_ids is not None
            else list(tasks)
        )
        if self.limit is not None:
            selected = selected[: self.limit]
        return selected

    @staticmethod
    def _half_split(tasks: List[BenchmarkTask]) -> BenchmarkSplit:
        if len(tasks) <= 1:
            return BenchmarkSplit(held_in=tasks, held_out=[])
        mid = len(tasks) // 2
        return BenchmarkSplit(held_in=tasks[:mid], held_out=tasks[mid:])

    def get_split(self) -> BenchmarkSplit:
        if self.custom_tasks is not None:
            return self._half_split(self._filter_tasks(self.custom_tasks))

        if self.dataset_path is not None:
            loaded = self._filter_tasks(self._load_tasks_from_dataset())
            held_in = [t for t in loaded if t.metadata.get("split") == "held_in"]
            held_out = [t for t in loaded if t.metadata.get("split") == "held_out"]
            audit = [t for t in loaded if t.metadata.get("split") == "untouched_audit"]
            if held_in or held_out or audit:
                return BenchmarkSplit(held_in=held_in, held_out=held_out, untouched_audit=audit)
            return self._half_split(loaded)

        return self._half_split(self._filter_tasks(self._default_tasks()))

    def _resolve_repo_source(self, task: BenchmarkTask) -> Optional[Path]:
        if task.workspace_template:
            tpl = Path(task.workspace_template)
            if not tpl.is_absolute() and self.dataset_path is not None:
                tpl = self.dataset_path.parent / tpl
            if tpl.is_dir():
                return tpl
        repo = task.metadata.get("repo")
        if self.repos_dir and isinstance(repo, str) and repo.strip():
            candidates = (
                self.repos_dir / repo.replace("/", "__"),
                self.repos_dir / repo,
                self.repos_dir / repo.split("/")[-1],
            )
            for cand in candidates:
                if cand.is_dir():
                    return cand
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
            subprocess.run(
                ["git", "-C", str(task_ws), "checkout", "--force", str(base_commit)],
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
    def _verify_git_test_patch(task_ws: Path, task: BenchmarkTask) -> Tuple[bool, str]:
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

        targets = [
            *task.metadata.get("fail_to_pass", []),
            *task.metadata.get("pass_to_pass", []),
        ]
        if shutil.which("pytest"):
            cmd = [sys.executable, "-m", "pytest", "-q", *targets] if targets else [sys.executable, "-m", "pytest", "-q"]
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
                except Exception as ex:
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
                except Exception as ex:
                    trace.passed = False
                    trace.verifier_status = "error"
                    trace.verifier_output = f"SWE-bench verifier error: {str(ex)}"

            traces.append(trace)

        return traces
