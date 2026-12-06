"""Lightweight SWE-bench / SWE-bench Lite synthetic stub adapter for local smoke testing."""

from __future__ import annotations
import subprocess
from pathlib import Path
from typing import List, Optional
from harness_tune.benchmarks.base import AbstractBenchmark, BenchmarkTask, BenchmarkSplit
from harness_tune.agents.base import AbstractCodingAgent
from harness_tune.core.io_utils import safe_task_workspace
from harness_tune.core.manifest import HarnessManifest
from harness_tune.core.trace import ExecutionTrace


class SWEBenchAdapter(AbstractBenchmark):
    """Lightweight 4-task synthetic stub for SWE-bench / SWE-bench Lite local smoke tests.

    Provides representative issue prompts and deterministic local verification scripts
    without cloning external GitHub repositories.
    """

    def __init__(self, custom_tasks: Optional[List[BenchmarkTask]] = None, timeout_sec: int = 180):
        self.custom_tasks = custom_tasks
        self.timeout_sec = timeout_sec

    def get_split(self) -> BenchmarkSplit:
        if self.custom_tasks:
            mid = len(self.custom_tasks) // 2
            return BenchmarkSplit(
                held_in=self.custom_tasks[:mid],
                held_out=self.custom_tasks[mid:],
            )

        # Standard representation of SWE-bench Lite tasks
        tasks = [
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

        return BenchmarkSplit(
            held_in=tasks[:2],
            held_out=tasks[2:],
        )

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

        for task in tasks:
            task_ws = safe_task_workspace(base, task.task_id)
            task_ws.mkdir(parents=True, exist_ok=True)

            trace = agent.run_task(
                task_id=task.task_id,
                instruction=task.instruction,
                workspace_dir=str(task_ws),
                harness=harness,
                timeout_sec=task.timeout_sec or self.timeout_sec,
            )

            if task.verification_script and trace.passed:
                try:
                    res = subprocess.run(
                        ["/bin/bash", "-c", task.verification_script],
                        cwd=str(task_ws),
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        timeout=30,
                    )
                    if res.returncode != 0:
                        trace.passed = False
                        trace.verifier_output = f"SWE-bench test failure: {res.stderr or res.stdout}"
                except Exception as ex:
                    trace.passed = False
                    trace.verifier_output = f"SWE-bench verifier error: {str(ex)}"

            traces.append(trace)

        return traces
