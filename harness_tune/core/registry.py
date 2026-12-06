"""Harness Registry, Version Lineage, and Pareto Archive."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from harness_tune.core.io_utils import atomic_write_json
from harness_tune.core.manifest import HarnessManifest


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
        avg_latency_ms: float = 0.0,
        total_cost_usd: float = 0.0,
        avg_tool_calls: float = 0.0,
        safety_violations: int = 0,
        branch: str = "main",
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
            avg_latency_ms=avg_latency_ms,
            total_cost_usd=total_cost_usd,
            avg_tool_calls=avg_tool_calls,
            safety_violations=safety_violations,
            branch=branch,
        )
        self.history.append(node)
        self._save_lineage()
        return node

    def mark_promoted(self, node: LineageNode) -> None:
        node.promoted = True
        node.rolled_back = False
        self._save_lineage()

    def get_latest_promoted(self, branch: Optional[str] = None) -> Optional[LineageNode]:
        for node in reversed(self.history):
            if node.promoted and (branch is None or node.branch == branch):
                return node
        return None

    def _find_version(self, version: str) -> Optional[LineageNode]:
        for node in reversed(self.history):
            if node.version == version:
                return node
        return None

    def promote_version(self, version: str, *, branch: str = "main") -> LineageNode:
        """Promote ``version`` on ``branch`` and demote any previously promoted node on that branch."""
        target = self._find_version(version)
        if target is None:
            raise KeyError(f"Unknown harness version: {version!r}")
        for node in self.history:
            if node.branch == branch and node.promoted:
                node.promoted = False
        target.promoted = True
        target.rolled_back = False
        target.branch = branch
        self._save_lineage()
        return target

    def rollback(
        self,
        target_version: Optional[str] = None,
        *,
        branch: str = "main",
    ) -> Tuple[LineageNode, Optional[LineageNode]]:
        """Roll back the active version on ``branch`` to ``target_version`` or prior stable node."""
        current = self.get_latest_promoted(branch=branch)
        restored: Optional[LineageNode] = None
        if target_version is not None:
            candidate = self._find_version(target_version)
            if candidate is None or candidate is current:
                raise ValueError(f"Invalid rollback target version: {target_version!r}")
            restored = candidate
        else:
            if current is not None and current.parent_version:
                parent = self._find_version(current.parent_version)
                if parent is not None and parent is not current and not parent.rolled_back:
                    restored = parent
            if restored is None:
                for node in reversed(self.history):
                    if node is not current and not node.rolled_back and node.branch == branch:
                        restored = node
                        break
            if restored is None:
                for node in reversed(self.history):
                    if node is not current and not node.rolled_back:
                        restored = node
                        break
        if restored is None:
            raise ValueError("No prior version available for rollback.")

        if current is not None:
            current.promoted = False
            current.rolled_back = True
        for node in self.history:
            if node.branch == branch and node.promoted:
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

    def pareto_front(self) -> List[LineageNode]:
        """Return non-dominated lineage nodes across pass rate, cost, latency, tools, and safety."""
        eligible = [node for node in self.history if not node.rolled_back]
        front: List[LineageNode] = []
        for idx, node in enumerate(eligible):
            if any(
                j != idx and self._dominates(other, node)
                for j, other in enumerate(eligible)
            ):
                continue
            front.append(node)
        return front

    def specialists(self) -> Dict[str, Optional[LineageNode]]:
        """Select specialist variants from the current Pareto front."""
        front = self.pareto_front()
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
        """Serialize full lineage history, Pareto front, specialists, and active version."""
        active = self.get_latest_promoted()
        return {
            "harness_id": harness_id,
            "active_promoted": asdict(active) if active else None,
            "history": [asdict(node) for node in self.history],
            "pareto_front": [asdict(node) for node in self.pareto_front()],
            "specialists": {
                role: (asdict(node) if node else None)
                for role, node in self.specialists().items()
            },
        }
