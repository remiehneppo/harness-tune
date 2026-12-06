"""Harness Registry, Version Lineage, and Pareto Archive."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from harness_tune.core.io_utils import atomic_write_json
from harness_tune.core.manifest import HarnessManifest

if TYPE_CHECKING:
    from harness_tune.core.regression_gate import EvaluationMetrics


@dataclass
class LineageNode:
    version: str
    harness_path: str
    parent_version: Optional[str]
    held_in_pass_rate: float
    held_out_pass_rate: float
    utility_score: float
    hypothesis: str
    promoted: bool
    avg_latency_ms: float = 0.0
    total_cost_usd: float = 0.0
    avg_tool_calls: float = 0.0
    safety_violations: int = 0
    branch: str = "main"
    rolled_back: bool = False
    harness_id: str = ""
    lineage_id: str = ""


class HarnessRegistry:
    """Maintains optimized harness versions, Pareto archive, and specialist branches."""

    def __init__(self, registry_dir: Path | str):
        self.registry_dir = Path(registry_dir).resolve()
        self.registry_dir.mkdir(parents=True, exist_ok=True)
        self.lineage_file = self.registry_dir / "lineage.json"
        self.history: List[LineageNode] = self._load_lineage()

    def _load_lineage(self) -> List[LineageNode]:
        if not self.lineage_file.exists():
            return []
        try:
            with open(self.lineage_file, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if not isinstance(raw, list):
                raise TypeError("lineage root must be a JSON array")
            return [LineageNode(**item) for item in raw]
        except (OSError, json.JSONDecodeError, TypeError, KeyError) as exc:
            raise ValueError(f"Corrupt lineage file {self.lineage_file}: {exc}") from exc

    def _save_lineage(self) -> None:
        atomic_write_json(self.lineage_file, [asdict(node) for node in self.history])

    @staticmethod
    def _matches_harness(node: LineageNode, harness_id: Optional[str]) -> bool:
        if harness_id is None:
            return True
        return node.lineage_id == harness_id or node.harness_id == harness_id

    def record_run(
        self,
        manifest: HarnessManifest,
        parent_version: Optional[str],
        in_pass: float,
        ho_pass: float,
        utility: float,
        hypothesis: str,
        promoted: bool,
        *,
        metrics: Optional[EvaluationMetrics] = None,
        avg_latency_ms: Optional[float] = None,
        total_cost_usd: Optional[float] = None,
        avg_tool_calls: Optional[float] = None,
        safety_violations: Optional[int] = None,
        branch: str = "main",
        lineage_id: Optional[str] = None,
    ) -> LineageNode:
        node = LineageNode(
            version=manifest.version,
            harness_path=str(manifest.base_dir),
            parent_version=parent_version,
            held_in_pass_rate=in_pass,
            held_out_pass_rate=ho_pass,
            utility_score=utility,
            hypothesis=hypothesis,
            promoted=promoted,
            avg_latency_ms=avg_latency_ms if avg_latency_ms is not None else (metrics.avg_latency_ms if metrics else 0.0),
            total_cost_usd=total_cost_usd if total_cost_usd is not None else (metrics.total_cost_usd if metrics else 0.0),
            avg_tool_calls=avg_tool_calls if avg_tool_calls is not None else (metrics.avg_tool_calls if metrics else 0.0),
            safety_violations=safety_violations if safety_violations is not None else (metrics.safety_violations if metrics else 0),
            branch=branch,
            harness_id=manifest.harness_id,
            lineage_id=lineage_id or manifest.harness_id,
        )
        self.history.append(node)
        self._save_lineage()
        return node

    def mark_promoted(self, node: LineageNode) -> None:
        node.promoted = True
        node.rolled_back = False
        self._save_lineage()

    def mark_rolled_back(
        self,
        version: str,
        *,
        branch: str = "main",
        harness_id: Optional[str] = None,
    ) -> Optional[LineageNode]:
        """Mark ``version`` as rolled back and demoted so it leaves the Pareto front."""
        node = self.find_version(version, harness_id=harness_id)
        if node is None:
            return None
        node.promoted = False
        node.rolled_back = True
        node.branch = branch
        self._save_lineage()
        return node

    def get_latest_promoted(
        self, branch: Optional[str] = None, *, harness_id: Optional[str] = None
    ) -> Optional[LineageNode]:
        for node in reversed(self.history):
            if (
                node.promoted
                and (branch is None or node.branch == branch)
                and self._matches_harness(node, harness_id)
            ):
                return node
        return None

    def find_version(self, version: str, *, harness_id: Optional[str] = None) -> Optional[LineageNode]:
        """Locate the most recent lineage node matching ``version`` (and optional ``harness_id``)."""
        for node in reversed(self.history):
            if node.version == version and self._matches_harness(node, harness_id):
                return node
        return None

    def promote_version(
        self, version: str, *, branch: str = "main", harness_id: Optional[str] = None
    ) -> LineageNode:
        """Promote ``version`` on ``branch`` and demote any previously promoted node on that branch."""
        target = self.find_version(version, harness_id=harness_id)
        if target is None:
            raise KeyError(f"Unknown harness version: {version!r}")
        scope_id = harness_id or target.lineage_id or target.harness_id or None
        for node in self.history:
            if node.branch == branch and node.promoted and self._matches_harness(node, scope_id):
                node.promoted = False
        target.promoted = True
        target.rolled_back = False
        target.branch = branch
        self._save_lineage()
        return target

    def _select_rollback_target(
        self,
        current: Optional[LineageNode],
        target_version: Optional[str],
        branch: str,
        harness_id: Optional[str],
    ) -> LineageNode:
        if target_version is not None:
            candidate = self.find_version(target_version, harness_id=harness_id)
            if candidate is None or candidate is current:
                raise ValueError(f"Invalid rollback target version: {target_version!r}")
            return candidate
        if current is not None and current.parent_version:
            parent = self.find_version(current.parent_version, harness_id=harness_id)
            if parent is not None and parent is not current and not parent.rolled_back:
                return parent
        for predicate in (
            lambda n: n is not current and not n.rolled_back and n.branch == branch and self._matches_harness(n, harness_id),
            lambda n: n is not current and not n.rolled_back and self._matches_harness(n, harness_id),
        ):
            for node in reversed(self.history):
                if predicate(node):
                    return node
        raise ValueError("No prior version available for rollback.")

    def rollback(
        self,
        target_version: Optional[str] = None,
        *,
        branch: str = "main",
        harness_id: Optional[str] = None,
    ) -> Tuple[LineageNode, Optional[LineageNode]]:
        """Roll back the active version on ``branch`` to ``target_version`` or prior stable node."""
        current = self.get_latest_promoted(branch=branch, harness_id=harness_id)
        restored = self._select_rollback_target(current, target_version, branch, harness_id)

        if current is not None:
            current.promoted = False
            current.rolled_back = True
        scope_id = harness_id or restored.lineage_id or restored.harness_id or None
        for node in self.history:
            if node.branch == branch and node.promoted and self._matches_harness(node, scope_id):
                node.promoted = False
        restored.promoted = True
        restored.rolled_back = False
        restored.branch = branch
        self._save_lineage()
        return restored, current

    @staticmethod
    def _dominates(other: LineageNode, target: LineageNode) -> bool:
        not_worse = (
            other.held_out_pass_rate >= target.held_out_pass_rate
            and other.total_cost_usd <= target.total_cost_usd
            and other.avg_latency_ms <= target.avg_latency_ms
            and other.avg_tool_calls <= target.avg_tool_calls
            and other.safety_violations <= target.safety_violations
        )
        strictly_better = (
            other.held_out_pass_rate > target.held_out_pass_rate
            or other.total_cost_usd < target.total_cost_usd
            or other.avg_latency_ms < target.avg_latency_ms
            or other.avg_tool_calls < target.avg_tool_calls
            or other.safety_violations < target.safety_violations
        )
        return not_worse and strictly_better

    def pareto_front(self, *, harness_id: Optional[str] = None) -> List[LineageNode]:
        """Return non-dominated lineage nodes across pass rate, cost, latency, tools, and safety."""
        eligible = [
            node for node in self.history
            if not node.rolled_back and self._matches_harness(node, harness_id)
        ]
        front: List[LineageNode] = []
        for idx, node in enumerate(eligible):
            if any(j != idx and self._dominates(other, node) for j, other in enumerate(eligible)):
                continue
            front.append(node)
        return front

    def specialists(self, *, harness_id: Optional[str] = None) -> Dict[str, Optional[LineageNode]]:
        """Select specialist variants from the current Pareto front."""
        front = self.pareto_front(harness_id=harness_id)
        if not front:
            return {
                "coding-specialist": None,
                "speed-specialist": None,
                "low-cost-specialist": None,
            }
        return {
            "coding-specialist": max(
                front,
                key=lambda n: (n.held_out_pass_rate, n.held_in_pass_rate, -n.safety_violations, n.utility_score),
            ),
            "speed-specialist": min(
                front,
                key=lambda n: (n.avg_latency_ms, -n.held_out_pass_rate, n.total_cost_usd),
            ),
            "low-cost-specialist": min(
                front,
                key=lambda n: (n.total_cost_usd, -n.held_out_pass_rate, n.avg_latency_ms),
            ),
        }

    def lineage_tree(self, harness_id: Optional[str] = None) -> Dict[str, Any]:
        """Serialize lineage history, Pareto front, specialists, and active version for ``harness_id``."""
        scoped_history = [node for node in self.history if self._matches_harness(node, harness_id)]
        active = self.get_latest_promoted(harness_id=harness_id)
        return {
            "harness_id": harness_id,
            "active_promoted": asdict(active) if active else None,
            "history": [asdict(node) for node in scoped_history],
            "pareto_front": [asdict(node) for node in self.pareto_front(harness_id=harness_id)],
            "specialists": {
                role: (asdict(node) if node else None)
                for role, node in self.specialists(harness_id=harness_id).items()
            },
        }
