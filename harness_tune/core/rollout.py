"""Progressive Canary Rollout controller with SLO-triggered auto-rollback."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from harness_tune.core.io_utils import atomic_write_json
from harness_tune.core.registry import HarnessRegistry
from harness_tune.core.regression_gate import EvaluationMetrics

RolloutStatus = Literal["idle", "canary", "promoted", "rolled_back"]


@dataclass(frozen=True)
class RolloutSLO:
    """Service-level objective thresholds enforced at every canary traffic stage."""

    min_pass_rate: float
    max_latency_ms: Optional[float] = None
    max_cost_usd: Optional[float] = None
    max_safety_violations: int = 0


@dataclass
class CanaryState:
    """Persisted canary rollout state."""

    harness_id: str
    branch: str
    stable_version: str
    canary_version: Optional[str]
    stage_index: int
    traffic_pct: int
    status: RolloutStatus
    slo: RolloutSLO
    history: List[Dict[str, Any]] = field(default_factory=list)


class CanaryRolloutController:
    """Manages progressive 1% -> 5% -> 100% canary rollouts and SLO auto-rollback."""

    STAGES = (1, 5, 100)

    def __init__(self, state_dir: Path | str):
        self.state_dir = Path(state_dir).resolve()
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.state_file = self.state_dir / "rollout_state.json"
        self.state: Optional[CanaryState] = self._load_state()

    def _load_state(self) -> Optional[CanaryState]:
        if not self.state_file.exists():
            return None
        try:
            raw = json.loads(self.state_file.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise TypeError("rollout state must be a JSON object")
            slo_raw = raw.get("slo")
            if not isinstance(slo_raw, dict):
                raise TypeError("rollout slo must be a JSON object")
            return CanaryState(**{**raw, "slo": RolloutSLO(**slo_raw)})
        except (OSError, json.JSONDecodeError, TypeError, KeyError) as exc:
            raise ValueError(f"Corrupt rollout state {self.state_file}: {exc}") from exc

    def _save_state(self) -> None:
        if self.state is not None:
            atomic_write_json(self.state_file, asdict(self.state))

    def start_canary(
        self,
        harness_id: str,
        stable_version: str,
        canary_version: str,
        slo: RolloutSLO,
        *,
        branch: str = "main",
    ) -> CanaryState:
        """Start a canary rollout at stage 0 (1% traffic)."""
        if stable_version == canary_version:
            raise ValueError("Canary version must differ from stable version.")
        history = list(self.state.history) if self.state is not None else []
        history.append(
            {
                "event": "canary_started",
                "branch": branch,
                "stable_version": stable_version,
                "canary_version": canary_version,
                "traffic_pct": self.STAGES[0],
            }
        )
        self.state = CanaryState(
            harness_id=harness_id,
            branch=branch,
            stable_version=stable_version,
            canary_version=canary_version,
            stage_index=0,
            traffic_pct=self.STAGES[0],
            status="canary",
            slo=slo,
            history=history,
        )
        self._save_state()
        return self.state

    def route_traffic(self, request_key: str) -> str:
        """Deterministically route ``request_key`` to canary or stable version."""
        if self.state is None:
            raise ValueError("No rollout state initialized.")
        if self.state.status != "canary" or not self.state.canary_version or self.state.traffic_pct <= 0:
            return self.state.stable_version
        bucket = int(hashlib.sha256(request_key.encode("utf-8")).hexdigest()[:8], 16) % 100
        return self.state.canary_version if bucket < self.state.traffic_pct else self.state.stable_version

    def check_slo(self, metrics: EvaluationMetrics) -> List[str]:
        """Return any SLO violations observed in ``metrics``."""
        if self.state is None:
            raise ValueError("No rollout state initialized.")
        slo = self.state.slo
        violations: List[str] = []
        if metrics.pass_rate < slo.min_pass_rate:
            violations.append(
                f"pass_rate {metrics.pass_rate:.3f} < min_pass_rate {slo.min_pass_rate:.3f}"
            )
        if slo.max_latency_ms is not None and metrics.avg_latency_ms > slo.max_latency_ms:
            violations.append(
                f"avg_latency_ms {metrics.avg_latency_ms:.1f} > max_latency_ms {slo.max_latency_ms:.1f}"
            )
        if slo.max_cost_usd is not None and metrics.total_cost_usd > slo.max_cost_usd:
            violations.append(
                f"total_cost_usd {metrics.total_cost_usd:.4f} > max_cost_usd {slo.max_cost_usd:.4f}"
            )
        if metrics.safety_violations > slo.max_safety_violations:
            violations.append(
                f"safety_violations {metrics.safety_violations} > max_safety_violations {slo.max_safety_violations}"
            )
        return violations

    def _handle_slo_breach(
        self,
        canary_version: str,
        violations: List[str],
        registry: Optional[HarnessRegistry],
    ) -> Dict[str, Any]:
        assert_state = self.state
        if assert_state is None:
            raise ValueError("No rollout state initialized.")
        assert_state.status = "rolled_back"
        assert_state.traffic_pct = 0
        assert_state.canary_version = None
        assert_state.history.append(
            {
                "event": "auto_rollback",
                "branch": assert_state.branch,
                "canary_version": canary_version,
                "restored_version": assert_state.stable_version,
                "violations": violations,
            }
        )
        if registry is not None:
            active = registry.get_latest_promoted(
                branch=assert_state.branch, harness_id=assert_state.harness_id
            )
            if active is not None and active.version == canary_version:
                registry.rollback(
                    target_version=assert_state.stable_version,
                    branch=assert_state.branch,
                    harness_id=assert_state.harness_id,
                )
            else:
                registry.mark_rolled_back(
                    canary_version,
                    branch=assert_state.branch,
                    harness_id=assert_state.harness_id,
                )
        self._save_state()
        return {
            "action": "auto_rollback",
            "violations": violations,
            "active_version": assert_state.stable_version,
            "traffic_pct": 0,
        }

    def _advance_stage(
        self, canary_version: str, registry: Optional[HarnessRegistry]
    ) -> Dict[str, Any]:
        state = self.state
        if state is None:
            raise ValueError("No rollout state initialized.")
        next_idx = min(state.stage_index + 1, len(self.STAGES) - 1)
        state.stage_index = next_idx
        next_pct = self.STAGES[next_idx]
        state.traffic_pct = next_pct

        if next_pct >= 100:
            state.stable_version = canary_version
            state.canary_version = None
            state.status = "promoted"
            state.history.append(
                {
                    "event": "canary_promoted",
                    "branch": state.branch,
                    "version": canary_version,
                    "traffic_pct": 100,
                }
            )
            if registry is not None:
                registry.promote_version(
                    canary_version, branch=state.branch, harness_id=state.harness_id
                )
            self._save_state()
            return {"action": "promoted", "active_version": canary_version, "traffic_pct": 100}

        state.history.append(
            {
                "event": "canary_advanced",
                "branch": state.branch,
                "canary_version": canary_version,
                "traffic_pct": next_pct,
            }
        )
        self._save_state()
        return {"action": "advanced", "canary_version": canary_version, "traffic_pct": next_pct}

    def evaluate_and_advance(
        self,
        metrics: EvaluationMetrics,
        registry: Optional[HarnessRegistry] = None,
    ) -> Dict[str, Any]:
        """Check SLOs on current canary metrics and either advance stage or auto-rollback."""
        if self.state is None or self.state.status != "canary" or not self.state.canary_version:
            raise ValueError("No active canary rollout to evaluate.")
        canary_version = self.state.canary_version
        violations = self.check_slo(metrics)
        if violations:
            return self._handle_slo_breach(canary_version, violations, registry)
        return self._advance_stage(canary_version, registry)

    def force_rollback(self, reason: str = "manual_rollback") -> CanaryState:
        """Immediately roll back the active canary to ``stable_version``."""
        if self.state is None:
            raise ValueError("No rollout state initialized.")
        prev_canary = self.state.canary_version
        self.state.status = "rolled_back"
        self.state.traffic_pct = 0
        self.state.canary_version = None
        self.state.history.append(
            {
                "event": "force_rollback",
                "branch": self.state.branch,
                "canary_version": prev_canary,
                "restored_version": self.state.stable_version,
                "reason": reason,
            }
        )
        self._save_state()
        return self.state
