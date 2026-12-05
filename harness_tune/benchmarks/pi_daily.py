"""Frozen fixtures and sandboxed verification for daily Pi evaluations."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from harness_tune.agents.pi_daily import DailyPiAgent, tree_identity
from harness_tune.benchmarks.base import stable_digest
from harness_tune.benchmarks.terminal_bench import TerminalBenchAdapter


class DailyPiBenchmark(TerminalBenchAdapter):
    refresh_stale_baseline = True

    def __init__(self, *, tasks_file, timeout_sec, root, report_dir, task_ids=None, limit=None):
        super().__init__(tasks_file=tasks_file, timeout_sec=timeout_sec)
        self.root = root
        self.report_dir = report_dir
        self.task_ids = task_ids
        self.limit = limit
        self.fixtures = {}
        self.fixture_identities = {}
        self.split = super().get_split()
        for name in ("held_in", "held_out", "untouched_audit"):
            tasks = getattr(self.split, name)
            if self.task_ids:
                tasks = [task for task in tasks if task.task_id in self.task_ids]
            setattr(self.split, name, tasks[:self.limit])

    def get_split(self):
        return self.split

    def prepare(self, agent: DailyPiAgent, tasks):
        ids = [task.task_id for task in tasks]
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("Daily Pi requires a nonempty set of unique task IDs.")
        self.report_dir.mkdir(parents=True, exist_ok=True)
        report = {"version": agent.version, "equivalent": False, "tasks": {}}
        try:
            agent.verify_source_config()
            for task in tasks:
                if not re.fullmatch(r"[A-Za-z0-9_.-]+", task.task_id) or task.task_id in {".", ".."}:
                    raise ValueError(f"Invalid daily task ID: {task.task_id!r}")
                if not task.verification_script:
                    raise ValueError(f"Daily task {task.task_id} requires a verifier.")
                root = self.root / "fixtures" / task.task_id
                root.mkdir(parents=True)
                if task.workspace_template:
                    template = Path(task.workspace_template)
                    if not template.is_absolute() and self.tasks_file:
                        template = self.tasks_file.parent / template
                    if not template.is_dir():
                        raise ValueError(f"Fixture directory does not exist: {template}")
                    shutil.copytree(template, root, dirs_exist_ok=True, symlinks=True)
                for relative, content in task.setup_files.items():
                    path = root / relative
                    if not path.resolve().is_relative_to(root) or path.is_symlink():
                        raise ValueError(f"Invalid fixture file: {relative}")
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(content, encoding="utf-8")
                if task.setup_script:
                    subprocess.run(agent.sandbox(root, network=False) + ["--", "/bin/sh", "-ec", task.setup_script],
                                   env={}, check=True, capture_output=True, timeout=30)
                self.fixtures[task.task_id] = root
                self.fixture_identities[task.task_id] = tree_identity(root)
                # Source and copy see the same initial fixture, even if a profile
                # extension writes into its inspection workspace during startup.
                with tempfile.TemporaryDirectory(dir=self.root) as temporary:
                    workspace = Path(temporary) / "workspace"
                    def fresh_workspace():
                        if workspace.exists():
                            shutil.rmtree(workspace)
                        shutil.copytree(root, workspace, symlinks=True)
                        return workspace
                    comparison = agent.compare(fresh_workspace, task.instruction)
                report["tasks"][task.task_id] = comparison
                if not comparison["equivalent"]:
                    raise RuntimeError(f"Daily Pi baseline is not equivalent on {task.task_id}.")
            agent.verify_source_config()
            agent.identity["runtime"] = {
                task_id: task.get("selected_mcp", {}).get("runtime", task["snapshot"])
                for task_id, task in report["tasks"].items()
            }
            report["equivalent"] = True
        except Exception as exc:
            report["error"] = str(exc)
            raise
        finally:
            (self.report_dir / "pi_profile_parity.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    def task_identity(self, task):
        return {"task": super().task_identity(task), "fixture": self.fixture_identities[task.task_id]}

    def evaluation_identity(self, agent, harness, tasks):
        return stable_digest({
            "evaluation": super().evaluation_identity(agent, harness, tasks),
            "daily_pi": agent.identity,
        })

    def run_evaluation(self, agent, harness, tasks, work_base_dir):
        base = Path(work_base_dir)
        base.mkdir(parents=True, exist_ok=True)
        traces = []
        for task in tasks:
            workspace = Path(tempfile.mkdtemp(prefix=f"run_{task.task_id}_", dir=base))
            shutil.copytree(self.fixtures[task.task_id], workspace, dirs_exist_ok=True, symlinks=True)
            trace = agent.run_task(task.task_id, task.instruction, str(workspace), harness, task.timeout_sec)
            trace.verifier_status = "not_run"
            if trace.passed:
                try:
                    result = subprocess.run(
                        agent.sandbox(workspace, network=False) + ["--", "/bin/sh", "-c", task.verification_script],
                        env={}, text=True, capture_output=True, timeout=30,
                    )
                    trace.passed = result.returncode == 0
                    trace.verifier_status = "passed" if trace.passed else "failed"
                    detail = (result.stderr or result.stdout).strip()
                    trace.verifier_output = detail or f"Verifier exit code {result.returncode}"
                    if not trace.passed:
                        trace.error_summary = f"Verifier failed: {trace.verifier_output[:200]}"
                except subprocess.TimeoutExpired:
                    trace.passed = False
                    trace.verifier_status = "error"
                    trace.error_summary = "Daily fixture verifier timed out."
                    trace.verifier_output = trace.error_summary
            traces.append(trace)
        return traces
