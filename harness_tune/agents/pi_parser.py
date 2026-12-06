"""Incremental NDJSON trace parser for `pi --mode json` event streams."""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional, Tuple

from harness_tune.core.trace import StepTrace, ToolCallRecord

logger = logging.getLogger(__name__)


class PiProcessError(RuntimeError):
    """Raised when the Pi subprocess exits with an infrastructure or API error."""

    def __init__(self, message: str, returncode: int):
        super().__init__(message)
        self.returncode = returncode


class PiNdjsonTraceParser:
    """Incremental parser for `pi --mode json` NDJSON event streams."""

    def __init__(
        self,
        max_steps: int = 25,
        max_consecutive_tool_errors: int = 2,
        early_stop_on_repeated_failure: bool = True,
    ):
        self.max_steps = max_steps
        self.max_consecutive_tool_errors = max_consecutive_tool_errors
        self.early_stop_on_repeated_failure = early_stop_on_repeated_failure

        self.steps: List[StepTrace] = []
        self.seen_events: set[str] = set()
        self._current_step: Optional[StepTrace] = None
        self._pending_tools: Dict[str, Tuple[str, Dict[str, Any]]] = {}
        self.total_tokens: int = 0
        self.final_assistant_text: str = ""
        self.api_error: Optional[str] = None
        self.early_stop_reason: Optional[str] = None
        self._error_streak: int = 0
        self._last_error_sig: Optional[Tuple[str, str]] = None

    def _ensure_step(self) -> StepTrace:
        if self._current_step is None:
            self._current_step = StepTrace(step_number=len(self.steps) + 1)
        return self._current_step

    @staticmethod
    def _extract_tool_output(result: Any) -> str:
        if isinstance(result, str):
            return result
        if isinstance(result, dict):
            content = result.get("content")
            if isinstance(content, list):
                parts = [
                    item["text"]
                    for item in content
                    if isinstance(item, dict) and isinstance(item.get("text"), str)
                ]
                if parts:
                    return "\n".join(parts)
            return json.dumps(result, ensure_ascii=False)
        return str(result or "")

    def process_line(self, raw_line: str) -> Optional[str]:
        """Process one NDJSON line. Returns an early-stop reason if execution should abort."""
        line = raw_line.strip()
        if not line or not line.startswith("{"):
            return None

        try:
            ev = json.loads(line)
        except json.JSONDecodeError as exc:
            logger.debug("Ignoring malformed Pi NDJSON line: %s", exc)
            return None

        if not isinstance(ev, dict):
            return None

        ev_type = ev.get("type")
        if isinstance(ev_type, str):
            self.seen_events.add(ev_type)

        if ev_type == "turn_start":
            return self._handle_turn_start()
        if ev_type == "tool_execution_start":
            self._handle_tool_start(ev)
        elif ev_type == "tool_execution_end":
            return self._handle_tool_end(ev)
        elif ev_type == "message_end":
            self._handle_message_end(ev)
        elif ev_type == "turn_end":
            return self._handle_turn_end()
        elif ev_type == "agent_end":
            self._flush_current_step()
        return None

    def _flush_current_step(self) -> None:
        if self._current_step is not None:
            self.steps.append(self._current_step)
            self._current_step = None

    def _handle_turn_start(self) -> Optional[str]:
        self._flush_current_step()
        self._current_step = StepTrace(step_number=len(self.steps) + 1)
        return None

    def _handle_tool_start(self, ev: Dict[str, Any]) -> None:
        tool_id = str(ev.get("toolCallId") or "")
        tool_name = str(ev.get("toolName") or "unknown")
        args = ev.get("args") if isinstance(ev.get("args"), dict) else {}
        self._pending_tools[tool_id] = (tool_name, args)

    def _handle_tool_end(self, ev: Dict[str, Any]) -> Optional[str]:
        step = self._ensure_step()
        tool_id = str(ev.get("toolCallId") or "")
        tool_name = str(ev.get("toolName") or "unknown")
        args: Dict[str, Any] = {}
        if tool_id in self._pending_tools:
            pending_name, args = self._pending_tools.pop(tool_id)
            tool_name = tool_name or pending_name

        is_error = bool(ev.get("isError", False))
        output_text = self._extract_tool_output(ev.get("result"))
        duration_ms = float(ev.get("durationMs", 0.0) or 0.0)

        step.tool_calls.append(
            ToolCallRecord(
                tool_name=tool_name,
                arguments=args,
                output=output_text,
                status="error" if is_error else "success",
                duration_ms=duration_ms,
            )
        )
        step.duration_ms += duration_ms

        if not is_error:
            self._error_streak = 0
            self._last_error_sig = None
            return None

        sig = (tool_name, output_text[:100])
        self._error_streak = self._error_streak + 1 if sig == self._last_error_sig else 1
        self._last_error_sig = sig

        if (
            self.early_stop_on_repeated_failure
            and self.max_consecutive_tool_errors > 0
            and self._error_streak >= self.max_consecutive_tool_errors
        ):
            self.early_stop_reason = (
                f"Early stopped: tool '{tool_name}' failed {self._error_streak} "
                "times consecutively with the same error"
            )
            return self.early_stop_reason
        return None

    def _handle_message_end(self, ev: Dict[str, Any]) -> None:
        msg = ev.get("message")
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            return
        step = self._ensure_step()
        usage = msg.get("usage")
        if isinstance(usage, dict):
            tok = usage.get("totalTokens")
            if isinstance(tok, (int, float)) and tok > 0:
                tokens = int(tok)
            else:
                tokens = int(usage.get("input", 0) or 0) + int(usage.get("output", 0) or 0)
            step.tokens_used += tokens
            self.total_tokens += tokens

        thinking_parts: List[str] = []
        text_parts: List[str] = []
        for item in msg.get("content", []):
            if not isinstance(item, dict):
                continue
            ctype = item.get("type")
            if ctype == "thinking" and isinstance(item.get("thinking"), str):
                thinking_parts.append(item["thinking"])
            elif ctype == "text" and isinstance(item.get("text"), str):
                text_parts.append(item["text"])

        if text_parts:
            joined_text = "\n".join(text_parts).strip()
            self.final_assistant_text = joined_text
            step.thought = joined_text
        elif thinking_parts:
            step.thought = "\n".join(thinking_parts).strip()

        stop_reason = msg.get("stopReason")
        if stop_reason == "error" or msg.get("errorMessage"):
            self.api_error = str(
                msg.get("errorMessage") or f"Assistant stopped with reason '{stop_reason}'"
            )

    def _handle_turn_end(self) -> Optional[str]:
        self._flush_current_step()
        if self.max_steps > 0 and len(self.steps) >= self.max_steps:
            self.early_stop_reason = f"Early stopped: reached max_steps ({self.max_steps})"
            return self.early_stop_reason
        return None

    def finalize(self) -> List[StepTrace]:
        """Flush any trailing step and return all parsed steps."""
        self._flush_current_step()
        return self.steps
