from __future__ import annotations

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

GEMINI_TYPE_MAP: dict[str, str] = {
    "string": "STRING",
    "integer": "INTEGER",
    "number": "NUMBER",
    "boolean": "BOOLEAN",
    "array": "ARRAY",
    "object": "OBJECT",
}


def to_gemini_schema(schema: Mapping[str, Any]) -> dict[str, Any]:
    if not schema:
        return {"type": "OBJECT", "properties": {}}

    converted: dict[str, Any] = {}
    raw_type = schema.get("type")
    if isinstance(raw_type, str):
        converted["type"] = GEMINI_TYPE_MAP.get(raw_type.lower(), raw_type.upper())
    elif isinstance(raw_type, Sequence) and not isinstance(raw_type, (str, bytes)):
        non_null = [str(item) for item in raw_type if str(item).lower() != "null"]
        if non_null:
            converted["type"] = GEMINI_TYPE_MAP.get(non_null[0].lower(), non_null[0].upper())
        if any(str(item).lower() == "null" for item in raw_type):
            converted["nullable"] = True

    if "description" in schema:
        converted["description"] = str(schema["description"])
    if "enum" in schema and isinstance(schema["enum"], Sequence):
        converted["enum"] = serialize_value(list(schema["enum"]))
    if "required" in schema and isinstance(schema["required"], Sequence):
        converted["required"] = [str(item) for item in schema["required"]]

    raw_props = schema.get("properties")
    if isinstance(raw_props, Mapping):
        converted["properties"] = {
            str(prop_name): to_gemini_schema(prop_schema)
            for prop_name, prop_schema in raw_props.items()
            if isinstance(prop_schema, Mapping)
        }

    items_schema = schema.get("items")
    if isinstance(items_schema, Mapping):
        converted["items"] = to_gemini_schema(items_schema)

    return converted


@dataclass(frozen=True)
class GeminiLoopResult:
    final_text: str
    contents: tuple[dict[str, Any], ...]
    executions: tuple[AdapterExecution, ...]
    turns: int
    healed_calls: int
    total_extra_tokens: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "final_text": self.final_text,
            "contents": [serialize_value(item) for item in self.contents],
            "executions": [item.to_dict() for item in self.executions],
            "turns": self.turns,
            "healed_calls": self.healed_calls,
            "total_extra_tokens": self.total_extra_tokens,
        }


class _MockGeminiModels:
    def __init__(self, responses: Sequence[Mapping[str, Any]]) -> None:
        self._responses: list[dict[str, Any]] = [dict(item) for item in responses]
        self._index = 0
        self.recorded_requests: list[dict[str, Any]] = []

    def generate_content(
        self,
        *,
        model: str,
        contents: Sequence[Mapping[str, Any]],
        config: Mapping[str, Any] | None = None,
        **extra: Any,
    ) -> dict[str, Any]:
        self.recorded_requests.append(
            {
                "model": model,
                "contents": [dict(c) for c in contents],
                "config": dict(config) if config else {},
                "extra": dict(extra),
            }
        )
        if self._index < len(self._responses):
            out = self._responses[self._index]
            self._index += 1
            return out
        return {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [{"text": "Completed offline."}],
                    }
                }
            ]
        }


class MockGeminiClient:
    def __init__(self, responses: Sequence[Mapping[str, Any]]) -> None:
        self.models = _MockGeminiModels(responses)

    @property
    def recorded_requests(self) -> list[dict[str, Any]]:
        return list(self.models.recorded_requests)


def _extract_gemini_parts(response: Any) -> list[Any]:
    candidates = read_attr_or_key(response, "candidates")
    if isinstance(candidates, Sequence) and candidates:
        content = read_attr_or_key(candidates[0], "content")
        parts = read_attr_or_key(content, "parts")
        if isinstance(parts, Sequence):
            return list(parts)
    direct_calls = read_attr_or_key(response, "function_calls")
    if isinstance(direct_calls, Sequence):
        return [{"function_call": fc} for fc in direct_calls]
    return []


def _serialize_model_parts(parts: Sequence[Any]) -> list[dict[str, Any]]:
    serialized: list[dict[str, Any]] = []
    for part in parts:
        fc = read_attr_or_key(part, "function_call") or read_attr_or_key(part, "functionCall")
        if fc is not None:
            serialized.append(
                {
                    "function_call": {
                        "name": str(read_attr_or_key(fc, "name", "")),
                        "args": serialize_value(read_attr_or_key(fc, "args", {})),
                    }
                }
            )
            continue
        text = read_attr_or_key(part, "text")
        if isinstance(text, str):
            serialized.append({"text": text})
    return serialized


def _extract_latest_gemini_user_intent(contents: Sequence[Mapping[str, Any]]) -> str:
    for turn in reversed(contents):
        if turn.get("role") == "user":
            parts = turn.get("parts")
            if isinstance(parts, Sequence):
                texts = [
                    str(read_attr_or_key(p, "text"))
                    for p in parts
                    if isinstance(read_attr_or_key(p, "text"), str)
                ]
                if texts:
                    return " ".join(texts)
    return ""


class GeminiAdapter(BaseAdapter):
    def export_tool_definitions(self) -> list[dict[str, Any]]:
        declarations: list[dict[str, Any]] = []
        for tool_name in sorted(self._engine.registry.keys()):
            spec = self._engine.registry[tool_name]
            declarations.append(
                {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": to_gemini_schema(spec.input_schema),
                }
            )
        return [{"function_declarations": declarations}]

    def extract_tool_calls(
        self,
        response: Any,
        *,
        intent: str = "",
    ) -> list[AdapterToolCall]:
        parts = _extract_gemini_parts(response)
        extracted: list[AdapterToolCall] = []
        for part in parts:
            fc = read_attr_or_key(part, "function_call") or read_attr_or_key(part, "functionCall")
            if fc is None:
                continue
            call_id = self.ensure_call_id(read_attr_or_key(fc, "id"))
            tool_name = str(read_attr_or_key(fc, "name", ""))
            raw_args = read_attr_or_key(fc, "args", {})
            parsed_args, parse_error = parse_json_arguments(raw_args)
            extracted.append(
                AdapterToolCall(
                    call_id=call_id,
                    tool_name=tool_name,
                    arguments=parsed_args,
                    raw_arguments=raw_args,
                    parse_error=parse_error,
                    intent=intent,
                    metadata={"framework": "gemini"},
                )
            )
        return extracted

    def format_function_response(
        self,
        call: AdapterToolCall,
        result: HealingResult,
    ) -> dict[str, Any]:
        del call
        return {
            "function_response": {
                "name": result.final_tool_name,
                "response": {
                    "result": serialize_value(result.value),
                    "succeeded": result.succeeded,
                    "healed": result.healed,
                },
            }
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
            formatted = self.format_function_response(call, healing_result)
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
        contents: Sequence[Mapping[str, Any]],
        *,
        model: str = "gemini-2.5-flash",
        max_turns: int = 5,
        trace_id: str | None = None,
    ) -> GeminiLoopResult:
        if max_turns < 1:
            raise ValueError("max_turns must be at least 1")

        conversation: list[dict[str, Any]] = [dict(turn) for turn in contents]
        intent = _extract_latest_gemini_user_intent(conversation)
        tool_defs = self.export_tool_definitions()
        all_executions: list[AdapterExecution] = []
        final_text = ""
        turns = 0

        for turn_idx in range(1, max_turns + 1):
            turns = turn_idx
            response = client.models.generate_content(
                model=model,
                contents=conversation,
                config={"tools": tool_defs},
            )
            parts = _extract_gemini_parts(response)
            model_parts = _serialize_model_parts(parts)
            conversation.append({"role": "model", "parts": model_parts})

            executions = self.handle_response(
                response,
                intent=intent,
                trace_id=trace_id,
            )
            if not executions:
                text_pieces = [
                    str(part["text"]) for part in model_parts if isinstance(part.get("text"), str)
                ]
                final_text = "\n".join(text_pieces)
                break

            all_executions.extend(executions)
            response_parts = [dict(item.formatted_response) for item in executions]
            conversation.append({"role": "user", "parts": response_parts})

        healed_calls = sum(1 for item in all_executions if item.healing_result.healed)
        extra_tokens = sum(item.healing_result.extra_tokens for item in all_executions)
        return GeminiLoopResult(
            final_text=final_text,
            contents=tuple(conversation),
            executions=tuple(all_executions),
            turns=turns,
            healed_calls=healed_calls,
            total_extra_tokens=extra_tokens,
        )
