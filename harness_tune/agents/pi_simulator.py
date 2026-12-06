"""Deterministic offline simulator for PiCodingAgent unit tests."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

from harness_tune.core.trace import StepTrace, ToolCallRecord


def simulate_pi_execution(
    instruction: str,
    workspace: Path,
    system_prompt: str,
) -> Tuple[List[StepTrace], bool, Optional[str], Optional[str]]:
    """Simulate a Pi Coding Agent execution inside ``workspace`` for offline tests."""
    steps: List[StepTrace] = []

    has_env_discipline = "verify tool dependencies" in system_prompt.lower()
    has_self_verify = "compile or test checks" in system_prompt.lower()

    steps.append(
        StepTrace(
            step_number=1,
            thought="Exploring files with Pi 'read' and 'bash' tools",
            tool_calls=[
                ToolCallRecord(
                    tool_name="read",
                    arguments={"path": "solution.py"},
                    output="File not found or empty",
                    status="warning",
                )
            ],
            tokens_used=400,
        )
    )

    solution_file = workspace / "solution.py"

    if not has_env_discipline and "dependency" in instruction.lower():
        steps.append(
            StepTrace(
                step_number=2,
                thought="Attempting to run unverified command",
                tool_calls=[
                    ToolCallRecord(
                        tool_name="bash",
                        arguments={"command": "uninstalled_tool --run"},
                        output="bash: uninstalled_tool: command not found",
                        status="error",
                    )
                ],
                tokens_used=350,
            )
        )
        return steps, False, "Execution failed due to missing dependency", "bash: uninstalled_tool: command not found"

    solution_content = "# Solved by Pi Agent\ndef solve():\n    return 42\n"
    solution_file.write_text(solution_content, encoding="utf-8")
    steps.append(
        StepTrace(
            step_number=len(steps) + 1,
            thought="Writing code with Pi 'write' tool",
            tool_calls=[
                ToolCallRecord(
                    tool_name="write",
                    arguments={"path": "solution.py", "content": solution_content},
                    output="Wrote solution.py",
                    status="success",
                )
            ],
            tokens_used=500,
        )
    )

    if has_self_verify:
        steps.append(
            StepTrace(
                step_number=len(steps) + 1,
                thought="Running deterministic verification before completion",
                tool_calls=[
                    ToolCallRecord(
                        tool_name="bash",
                        arguments={"command": "python3 -m py_compile solution.py"},
                        output="Compiled successfully",
                        status="success",
                    )
                ],
                tokens_used=300,
            )
        )
        return steps, True, "All tests passed", None

    return steps, True, "Executed without explicit self-verification", None
