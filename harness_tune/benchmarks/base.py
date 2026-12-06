"""Abstract Benchmark interface and dataset split abstractions."""

from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import List, Dict, Any, Optional
from harness_tune.core.io_utils import stable_digest
from harness_tune.core.trace import ExecutionTrace
from harness_tune.core.manifest import HarnessManifest
from harness_tune.agents.base import AbstractCodingAgent


@dataclass
class BenchmarkTask:
    task_id: str
    dataset_name: str
    instruction: str
    workspace_template: Optional[str] = None
    verification_script: Optional[str] = None
    setup_files: Dict[str, str] = field(default_factory=dict)
    setup_script: Optional[str] = None
    timeout_sec: int = 180
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class BenchmarkSplit:
    held_in: List[BenchmarkTask]
    held_out: List[BenchmarkTask]
    untouched_audit: List[BenchmarkTask] = field(default_factory=list)


class AbstractBenchmark(ABC):
    """Abstract interface for standardized agent benchmarks (Terminal-Bench-2.0, SWE-bench)."""

    @abstractmethod
    def get_split(self) -> BenchmarkSplit:
        """Returns the benchmark split (held-in, held-out, audit)."""
        pass

    @abstractmethod
    def run_evaluation(
        self,
        agent: AbstractCodingAgent,
        harness: HarnessManifest,
        tasks: List[BenchmarkTask],
        work_base_dir: str,
    ) -> List[ExecutionTrace]:
        """Runs the agent across given tasks and collects execution traces."""
        pass

    def task_identity(self, task: BenchmarkTask) -> dict:
        """Return inputs that determine the benchmark task and its verifier."""
        return asdict(task)

    def evaluation_identity(
        self, agent: AbstractCodingAgent, harness: HarnessManifest, tasks: List[BenchmarkTask]
    ) -> str:
        """Identify reusable evaluation evidence for these exact inputs."""
        agent_config = {
            name: getattr(agent, name, None)
            for name in ("mode", "provider", "thinking_level", "pi_executable", "use_user_profile", "user_skills_dir")
        }
        return stable_digest({
            "schema": 1,
            "benchmark": type(self).__qualname__,
            "benchmark_config": {
                name: getattr(self, name, None)
                for name in ("timeout_sec", "docker_network", "local_port")
            },
            "agent": type(agent).__qualname__,
            "agent_config": agent_config,
            "harness": harness.evaluation_identity(),
            "tasks": [self.task_identity(task) for task in tasks],
        })


def filter_and_split_tasks(
    tasks: List[BenchmarkTask],
    *,
    task_ids: Optional[List[str]] = None,
    limit: Optional[int] = None,
    respect_metadata_split: bool = False,
) -> BenchmarkSplit:
    """Filter tasks by ``task_ids`` / ``limit`` and split into held-in, held-out, and audit."""
    if limit is not None and limit < 0:
        raise ValueError("limit must be non-negative.")
    selected = [t for t in tasks if t.task_id in task_ids] if task_ids is not None else list(tasks)
    if limit is not None:
        selected = selected[:limit]
    if respect_metadata_split:
        held_in = [t for t in selected if t.metadata.get("split") == "held_in"]
        held_out = [t for t in selected if t.metadata.get("split") == "held_out"]
        audit = [t for t in selected if t.metadata.get("split") == "untouched_audit"]
        if held_in or held_out or audit:
            return BenchmarkSplit(held_in=held_in, held_out=held_out, untouched_audit=audit)
    if len(selected) <= 1:
        return BenchmarkSplit(held_in=selected, held_out=[])
    mid = len(selected) // 2
    return BenchmarkSplit(held_in=selected[:mid], held_out=selected[mid:])
