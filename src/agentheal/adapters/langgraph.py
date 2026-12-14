from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from agentheal.adapters.base import (
    AdapterExecution,
    AdapterToolCall,
    BaseAdapter,
    parse_json_arguments,
    read_attr_or_key,
)
from agentheal.core.types import serialize_value
from agentheal.recovery.engine import HealingResult


@dataclass(frozen=True)
class LangGraphRunResult:
    final_state: dict[str, Any]
    executions: tuple[AdapterExecution, ...]
    steps: int
    healed_calls: int
    total_extra_tokens: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "final_state": serialize_value(self.final_state),
            "executions": [item.to_dict() for item in self.executions],
            "steps": self.steps,
            "healed_calls": self.healed_calls,
            "total_extra_tokens": self.total_extra_tokens,
        }


class MockLangGraphAgent:
    def __init__(self, turns: Sequence[Mapping[str, Any]]) -> None:
        self._turns: list[dict[str, Any]] = [dict(item) for item in turns]
        self._index = 0
        self.seen_states: list[dict[str, Any]] = []

    def __call__(self, state: dict[str, Any]) -> dict[str, Any]:
        self.seen_states.append(dict(state))
        if self._index < len(self._turns):
            msg = self._turns[self._index]
            self._index += 1
            return {"messages": [msg]}
        return {"messages": [{"role": "assistant", "type": "ai", "content": "Graph finished."}]}


def _extract_user_intent(messages: Sequence[Any]) -> str:
    for msg in reversed(messages):
        role = str(read_attr_or_key(msg, "role", "")).lower()
        msg_type = str(read_attr_or_key(msg, "type", "")).lower()
        if role == "user" or msg_type == "human":
            content = read_attr_or_key(msg, "content")
            if isinstance(content, str):
                return content
    return ""


class HealedToolNode:
    def __init__(
        self,
        adapter: LangGraphAdapter,
        *,
        messages_key: str = "messages",
    ) -> None:
        self._adapter = adapter
        self._messages_key = messages_key

    def __call__(
        self,
        state: Mapping[str, Any],
        *,
        trace_id: str | None = None,
    ) -> dict[str, Any]:
        return self._adapter.invoke_state(
            state,
            messages_key=self._messages_key,
            trace_id=trace_id,
        )


class LangGraphAdapter(BaseAdapter):
    def as_tool_node(self, *, messages_key: str = "messages") -> HealedToolNode:
        return HealedToolNode(self, messages_key=messages_key)

    def export_tool_definitions(self) -> list[dict[str, Any]]:
        definitions: list[dict[str, Any]] = []
        for tool_name in sorted(self._engine.registry.keys()):
            spec = self._engine.registry[tool_name]
            definitions.append(
                {
                    "name": spec.name,
                    "description": spec.description,
                    "args_schema": serialize_value(spec.input_schema),
                }
            )
        return definitions

    def extract_tool_calls(
        self,
        state: Mapping[str, Any],
        *,
        messages_key: str = "messages",
    ) -> list[AdapterToolCall]:
        messages = state.get(messages_key)
        if not isinstance(messages, Sequence) or not messages:
            return []

        intent = _extract_user_intent(messages)
        latest_msg = messages[-1]
        raw_calls = read_attr_or_key(latest_msg, "tool_calls")
        if not isinstance(raw_calls, Sequence):
            return []

        extracted: list[AdapterToolCall] = []
        for raw_call in raw_calls:
            call_id = self.ensure_call_id(read_attr_or_key(raw_call, "id"))
            tool_name = str(read_attr_or_key(raw_call, "name", ""))
            raw_args = read_attr_or_key(raw_call, "args")
            if raw_args is None:
                raw_args = read_attr_or_key(raw_call, "arguments", {})
            parsed_args, parse_error = parse_json_arguments(raw_args)
            extracted.append(
                AdapterToolCall(
                    call_id=call_id,
                    tool_name=tool_name,
                    arguments=parsed_args,
                    raw_arguments=raw_args,
                    parse_error=parse_error,
                    intent=intent,
                    metadata={"framework": "langgraph"},
                )
            )
        return extracted

    def format_tool_message(
        self,
        call: AdapterToolCall,
        result: HealingResult,
    ) -> dict[str, Any]:
        payload = {
            "result": serialize_value(result.value),
            "succeeded": result.succeeded,
            "healed": result.healed,
            "tool_name": result.final_tool_name,
        }
        return {
            "role": "tool",
            "type": "tool",
            "tool_call_id": call.call_id,
            "name": result.final_tool_name,
            "content": json.dumps(payload, sort_keys=True),
            "additional_kwargs": {
                "healed": result.healed,
                "succeeded": result.succeeded,
                "attempts": result.attempts,
            },
        }

    def execute_state(
        self,
        state: Mapping[str, Any],
        *,
        messages_key: str = "messages",
        trace_id: str | None = None,
        parent_span_id: str | None = None,
    ) -> tuple[dict[str, Any], list[AdapterExecution]]:
        calls = self.extract_tool_calls(state, messages_key=messages_key)
        executions: list[AdapterExecution] = []
        tool_messages: list[dict[str, Any]] = []
        for call in calls:
            healing_result = self.execute_normalized(
                call,
                trace_id=trace_id,
                parent_span_id=parent_span_id,
            )
            formatted = self.format_tool_message(call, healing_result)
            tool_messages.append(formatted)
            executions.append(
                AdapterExecution(
                    call=call,
                    healing_result=healing_result,
                    formatted_response=formatted,
                )
            )
        update: dict[str, Any] = {
            messages_key: tool_messages,
            "healing_events": [item.to_dict() for item in executions],
        }
        return update, executions

    def invoke_state(
        self,
        state: Mapping[str, Any],
        *,
        messages_key: str = "messages",
        trace_id: str | None = None,
        parent_span_id: str | None = None,
    ) -> dict[str, Any]:
        update, _executions = self.execute_state(
            state,
            messages_key=messages_key,
            trace_id=trace_id,
            parent_span_id=parent_span_id,
        )
        return update

    def run_graph(
        self,
        agent_node: Callable[[dict[str, Any]], dict[str, Any]],
        initial_state: Mapping[str, Any],
        *,
        messages_key: str = "messages",
        max_steps: int = 8,
        trace_id: str | None = None,
    ) -> LangGraphRunResult:
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1")

        state: dict[str, Any] = dict(initial_state)
        existing_messages = state.get(messages_key)
        messages_list: list[Any] = (
            list(existing_messages) if isinstance(existing_messages, Sequence) else []
        )
        state[messages_key] = messages_list
        healing_events: list[dict[str, Any]] = list(state.get("healing_events", []))
        all_executions: list[AdapterExecution] = []
        steps = 0

        for step_idx in range(1, max_steps + 1):
            steps = step_idx
            agent_update = agent_node(dict(state))
            new_msgs = agent_update.get(messages_key, [])
            if isinstance(new_msgs, Sequence):
                messages_list.extend(new_msgs)
            for key, val in agent_update.items():
                if key != messages_key:
                    state[key] = val
            state[messages_key] = messages_list

            pending_calls = self.extract_tool_calls(state, messages_key=messages_key)
            if not pending_calls:
                break

            tool_update, step_execs = self.execute_state(
                state,
                messages_key=messages_key,
                trace_id=trace_id,
            )
            messages_list.extend(tool_update[messages_key])
            healing_events.extend(tool_update["healing_events"])
            all_executions.extend(step_execs)
            state[messages_key] = messages_list
            state["healing_events"] = healing_events

        healed_calls = sum(1 for item in all_executions if item.healing_result.healed)
        extra_tokens = sum(item.healing_result.extra_tokens for item in all_executions)
        return LangGraphRunResult(
            final_state=state,
            executions=tuple(all_executions),
            steps=steps,
            healed_calls=healed_calls,
            total_extra_tokens=extra_tokens,
        )
