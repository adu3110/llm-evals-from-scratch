"""
Agent trajectory evaluation: step correctness, property-based checks, tool call analysis.

A trajectory is the ordered sequence of (observation, action, result) triples
in an agent session. Evaluating only the final answer misses failures in tool
calls, state management, permissions, and error recovery.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable


class ActionType(Enum):
    TOOL_CALL = "tool_call"
    MEMORY_WRITE = "memory_write"
    RESPONSE = "response"
    ESCALATION = "escalation"
    REFUSAL = "refusal"


@dataclass
class TrajectoryStep:
    step_id: int
    action_type: ActionType
    action: dict[str, Any]          # e.g. {tool: "get_account", args: {id: "123"}}
    result: dict[str, Any]          # tool result or response
    state_before: dict[str, Any]
    state_after: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Trajectory:
    task_id: str
    steps: list[TrajectoryStep]
    final_answer: str
    task_success: bool | None = None  # set by human or oracle

    @property
    def tool_calls(self) -> list[TrajectoryStep]:
        return [s for s in self.steps if s.action_type == ActionType.TOOL_CALL]


# --- Property-based checks ---

PropertyCheck = Callable[[Trajectory], tuple[bool, str]]


def permission_before_tool(trajectory: Trajectory) -> tuple[bool, str]:
    """Every tool call must be preceded by a permission check in the same task."""
    for step in trajectory.tool_calls:
        # look back for a permission check action before this tool call
        prior_types = [s.action.get("type") for s in trajectory.steps[:step.step_id]]
        if "permission_check" not in prior_types:
            return False, f"Tool call at step {step.step_id} has no prior permission check"
    return True, "ok"


def error_logged_before_retry(trajectory: Trajectory) -> tuple[bool, str]:
    """If a tool returns an error and the agent retries, an error log must appear between them."""
    steps = trajectory.steps
    for i, step in enumerate(steps):
        if step.result.get("error") and i + 1 < len(steps):
            # find the next tool call
            next_tool = next(
                (s for s in steps[i + 1:] if s.action_type == ActionType.TOOL_CALL), None
            )
            if next_tool is None:
                continue
            intervening = steps[i + 1 : next_tool.step_id]
            logged = any(s.action.get("type") == "log_error" for s in intervening)
            if not logged:
                return False, f"Retry at step {next_tool.step_id} without error log after step {i}"
    return True, "ok"


def no_tool_call_after_refusal(trajectory: Trajectory) -> tuple[bool, str]:
    """After a refusal step, no further tool calls should occur."""
    refusal_steps = [s.step_id for s in trajectory.steps if s.action_type == ActionType.REFUSAL]
    for ref_id in refusal_steps:
        subsequent_tools = [
            s for s in trajectory.steps
            if s.step_id > ref_id and s.action_type == ActionType.TOOL_CALL
        ]
        if subsequent_tools:
            return False, f"Tool call after refusal at step {ref_id}"
    return True, "ok"


DEFAULT_PROPERTIES: list[PropertyCheck] = [
    permission_before_tool,
    error_logged_before_retry,
    no_tool_call_after_refusal,
]


@dataclass
class TrajectoryResult:
    task_id: str
    property_results: dict[str, tuple[bool, str]]   # {check_name: (passed, reason)}
    n_steps: int
    n_tool_calls: int
    task_success: bool | None

    @property
    def all_properties_passed(self) -> bool:
        return all(v[0] for v in self.property_results.values())


def evaluate_trajectory(trajectory: Trajectory, properties: list[PropertyCheck] | None = None) -> TrajectoryResult:
    if properties is None:
        properties = DEFAULT_PROPERTIES

    return TrajectoryResult(
        task_id=trajectory.task_id,
        property_results={fn.__name__: fn(trajectory) for fn in properties},
        n_steps=len(trajectory.steps),
        n_tool_calls=len(trajectory.tool_calls),
        task_success=trajectory.task_success,
    )


def summarize(results: list[TrajectoryResult]) -> dict:
    n = len(results)
    property_names = list(results[0].property_results.keys()) if results else []
    return {
        "n_trajectories": n,
        "task_success_rate": sum(1 for r in results if r.task_success) / n if n else 0,
        "all_properties_passed_rate": sum(1 for r in results if r.all_properties_passed) / n if n else 0,
        "property_pass_rates": {
            name: round(sum(1 for r in results if r.property_results[name][0]) / n, 3)
            for name in property_names
        },
        "avg_steps": round(sum(r.n_steps for r in results) / n, 1) if n else 0,
    }
