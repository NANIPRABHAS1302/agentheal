from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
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
class OpenAILoopResult:
    final_content: str
    messages: tuple[dict[str, Any], ...]
    executions: tuple[AdapterExecution, ...]
    turns: int
    healed_calls: int
    total_extra_tokens: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "final_content": self.final_content,
            "messages": [serialize_value(msg) for msg in self.messages],
            "executions": [item.to_dict() for item in self.executions],
            "turns": self.turns,
            "healed_calls": self.healed_calls,
            "total_extra_tokens": self.total_extra_tokens,
        }


class _MockOpenAICompletions:
    def __init__(self, responses: Sequence[Mapping[str, Any]]) -> None:
        self._responses: list[dict[str, Any]] = [dict(item) for item in responses]
        self._index = 0
        self.recorded_requests: list[dict[str, Any]] = []

    def create(
        self,
        *,
        model: str,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]] | None = None,
        **extra: Any,
    ) -> dict[str, Any]:
        self.recorded_requests.append(
            {
                "model": model,
                "messages": [dict(m) for m in messages],
                "tools": [dict(t) for t in tools] if tools else [],
                "extra": dict(extra),
            }
        )
        if self._index < len(self._responses):
            out = self._responses[self._index]
            self._index += 1
            return out
        return {
            "id": f"chatcmpl-mock-{self._index}",
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "Completed offline."},
                    "finish_reason": "stop",
                }
            ],
        }


class _MockOpenAIChat:
    def __init__(self, responses: Sequence[Mapping[str, Any]]) -> None:
        self.completions = _MockOpenAICompletions(responses)


class MockOpenAIClient:
    def __init__(self, responses: Sequence[Mapping[str, Any]]) -> None:
        self.chat = _MockOpenAIChat(responses)

    @property
    def recorded_requests(self) -> list[dict[str, Any]]:
        return list(self.chat.completions.recorded_requests)


def _extract_latest_user_intent(messages: Sequence[Mapping[str, Any]]) -> str:
    for msg in reversed(messages):
        if msg.get("role") == "user":
            content = msg.get("content")
            if isinstance(content, str):
                return content
    return ""


def _assistant_message_to_dict(message: Any) -> dict[str, Any]:
    content = read_attr_or_key(message, "content")
    raw_calls = read_attr_or_key(message, "tool_calls") or []
    serialized_calls: list[dict[str, Any]] = []
    for tc in raw_calls:
        fn_obj = read_attr_or_key(tc, "function")
        serialized_calls.append(
            {
                "id": str(read_attr_or_key(tc, "id", "")),
                "type": str(read_attr_or_key(tc, "type", "function")),
                "function": {
                    "name": str(read_attr_or_key(fn_obj, "name", "")),
                    "arguments": read_attr_or_key(fn_obj, "arguments", "{}"),
                },
            }
        )
    out: dict[str, Any] = {
        "role": str(read_attr_or_key(message, "role", "assistant")),
        "content": content,
    }
    if serialized_calls:
        out["tool_calls"] = serialized_calls
    return out


class OpenAIAdapter(BaseAdapter):
    def export_tool_definitions(self) -> list[dict[str, Any]]:
        definitions: list[dict[str, Any]] = []
        for tool_name in sorted(self._engine.registry.keys()):
            spec = self._engine.registry[tool_name]
            parameters = (
                serialize_value(spec.input_schema)
                if spec.input_schema
                else {"type": "object", "properties": {}}
            )
            definitions.append(
                {
                    "type": "function",
                    "function": {
                        "name": spec.name,
                        "description": spec.description,
                        "parameters": parameters,
                    },
                }
            )
        return definitions

    def extract_tool_calls(
        self,
        response: Any,
        *,
        intent: str = "",
    ) -> list[AdapterToolCall]:
        choices = read_attr_or_key(response, "choices")
        if not isinstance(choices, Sequence) or not choices:
            return []
        first_choice = choices[0]
        message = read_attr_or_key(first_choice, "message")
        if message is None:
            return []
        raw_calls = read_attr_or_key(message, "tool_calls")
        if not isinstance(raw_calls, Sequence):
            return []

        extracted: list[AdapterToolCall] = []
        for raw_call in raw_calls:
            call_id = self.ensure_call_id(read_attr_or_key(raw_call, "id"))
            fn_obj = read_attr_or_key(raw_call, "function")
            tool_name = str(read_attr_or_key(fn_obj, "name", ""))
            raw_args = read_attr_or_key(fn_obj, "arguments", {})
            parsed_args, parse_error = parse_json_arguments(raw_args)
            extracted.append(
                AdapterToolCall(
                    call_id=call_id,
                    tool_name=tool_name,
                    arguments=parsed_args,
                    raw_arguments=raw_args,
                    parse_error=parse_error,
                    intent=intent,
                    metadata={"framework": "openai"},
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
            "tool_call_id": call.call_id,
            "name": result.final_tool_name,
            "content": json.dumps(payload, sort_keys=True),
        }

    def handle_response(
        self,
        response: Any,
        *,
        intent: str = "",
        trace_id: str | None = None,
        parent_span_id: str | None = None,
    ) -> list[AdapterExecution]:
        calls = self.extract_tool_calls(response, intent=intent)
        executions: list[AdapterExecution] = []
        for call in calls:
            healing_result = self.execute_normalized(
                call,
                trace_id=trace_id,
                parent_span_id=parent_span_id,
            )
            formatted = self.format_tool_message(call, healing_result)
            executions.append(
                AdapterExecution(
                    call=call,
                    healing_result=healing_result,
                    formatted_response=formatted,
                )
            )
        return executions

    def run_agent_loop(
        self,
        client: Any,
        messages: Sequence[Mapping[str, Any]],
        *,
        model: str = "gpt-4o-mini",
        max_turns: int = 5,
        trace_id: str | None = None,
    ) -> OpenAILoopResult:
        if max_turns < 1:
            raise ValueError("max_turns must be at least 1")

        conversation: list[dict[str, Any]] = [dict(msg) for msg in messages]
        intent = _extract_latest_user_intent(conversation)
        tool_defs = self.export_tool_definitions()
        all_executions: list[AdapterExecution] = []
        final_content = ""
        turns = 0

        for turn_idx in range(1, max_turns + 1):
            turns = turn_idx
            response = client.chat.completions.create(
                model=model,
                messages=conversation,
                tools=tool_defs,
            )
            choices = read_attr_or_key(response, "choices")
            if not isinstance(choices, Sequence) or not choices:
                break
            assistant_msg = read_attr_or_key(choices[0], "message")
            if assistant_msg is None:
                break

            assistant_dict = _assistant_message_to_dict(assistant_msg)
            conversation.append(assistant_dict)

            executions = self.handle_response(
                response,
                intent=intent,
                trace_id=trace_id,
            )
            if not executions:
                raw_content = assistant_dict.get("content")
                final_content = str(raw_content) if raw_content is not None else ""
                break

            all_executions.extend(executions)
            for item in executions:
                conversation.append(dict(item.formatted_response))

        healed_calls = sum(1 for item in all_executions if item.healing_result.healed)
        extra_tokens = sum(item.healing_result.extra_tokens for item in all_executions)
        return OpenAILoopResult(
            final_content=final_content,
            messages=tuple(conversation),
            executions=tuple(all_executions),
            turns=turns,
            healed_calls=healed_calls,
            total_extra_tokens=extra_tokens,
        )
