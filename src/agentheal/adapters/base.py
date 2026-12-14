from __future__ import annotations

import ast
import json
import re
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from agentheal.core.detectors import DetectorSuite
from agentheal.core.tracer import JsonlTracer
from agentheal.core.types import (
    ToolCallRecord,
    ToolSpec,
    new_identifier,
    serialize_value,
)
from agentheal.recovery.engine import HealingResult, RecoveryEngine
from agentheal.recovery.policies import RecoveryPolicy

TRAILING_COMMA_PATTERN = re.compile(r",\s*([}\]])")


@dataclass(frozen=True)
class AdapterToolCall:
    call_id: str
    tool_name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    raw_arguments: Any = None
    parse_error: str | None = None
    intent: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "call_id": self.call_id,
            "tool_name": self.tool_name,
            "arguments": serialize_value(self.arguments),
            "raw_arguments": serialize_value(self.raw_arguments),
            "parse_error": self.parse_error,
            "intent": self.intent,
            "metadata": serialize_value(self.metadata),
        }


@dataclass(frozen=True)
class AdapterExecution:
    call: AdapterToolCall
    healing_result: HealingResult
    formatted_response: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "call": self.call.to_dict(),
            "healing_result": self.healing_result.to_dict(),
            "formatted_response": serialize_value(self.formatted_response),
        }


def parse_json_arguments(raw: Any) -> tuple[dict[str, Any], str | None]:
    if raw is None:
        return {}, None
    if isinstance(raw, Mapping):
        return {str(k): v for k, v in raw.items()}, None
    if not isinstance(raw, str):
        return {}, f"Expected mapping or JSON string, got {type(raw).__name__}"

    stripped = raw.strip()
    if not stripped:
        return {}, None

    try:
        parsed: Any = json.loads(stripped)
        if isinstance(parsed, Mapping):
            return {str(k): v for k, v in parsed.items()}, None
        return {}, f"Tool arguments JSON must decode to an object, got {type(parsed).__name__}"
    except json.JSONDecodeError as first_err:
        cleaned = TRAILING_COMMA_PATTERN.sub(r"\1", stripped)
        try:
            repaired_parsed: Any = json.loads(cleaned)
            if isinstance(repaired_parsed, Mapping):
                return {str(k): v for k, v in repaired_parsed.items()}, None
        except json.JSONDecodeError:
            pass

        try:
            literal_val: Any = ast.literal_eval(cleaned)
            if isinstance(literal_val, Mapping):
                return {str(k): v for k, v in literal_val.items()}, None
        except (ValueError, SyntaxError):
            pass

        return {}, str(first_err)


def read_attr_or_key(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


class BaseAdapter(ABC):
    def __init__(
        self,
        *,
        engine: RecoveryEngine | None = None,
        policies: Sequence[RecoveryPolicy] | None = None,
        detector_suite: DetectorSuite | None = None,
        tracer: JsonlTracer | None = None,
        registry: Mapping[str, ToolSpec] | None = None,
        tools: Mapping[str, Callable[..., Any]] | None = None,
        default_values: Mapping[str, Any] | None = None,
        max_recovery_attempts: int = 3,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if engine is not None:
            self._engine = engine
        else:
            self._engine = RecoveryEngine(
                policies=policies,
                detector_suite=detector_suite,
                tracer=tracer,
                registry=registry,
                tools=tools,
                default_values=default_values,
                max_recovery_attempts=max_recovery_attempts,
                sleep_fn=sleep_fn,
            )
        self._history: list[ToolCallRecord] = []

    @property
    def engine(self) -> RecoveryEngine:
        return self._engine

    @property
    def history(self) -> list[ToolCallRecord]:
        return list(self._history)

    def reset_history(self) -> None:
        self._history.clear()

    def register_tool(
        self,
        fn: Callable[..., Any],
        *,
        spec: ToolSpec | None = None,
        name: str | None = None,
    ) -> ToolSpec:
        return self._engine.register_tool(fn, spec=spec, name=name)

    def execute_normalized(
        self,
        call: AdapterToolCall,
        *,
        trace_id: str | None = None,
        parent_span_id: str | None = None,
    ) -> HealingResult:
        call_metadata = dict(call.metadata)
        call_metadata["adapter_call_id"] = call.call_id
        if call.parse_error is not None:
            call_metadata["parse_error"] = call.parse_error

        result = self._engine.execute(
            call.tool_name,
            call.arguments,
            intent=call.intent,
            history=tuple(self._history),
            trace_id=trace_id,
            parent_span_id=parent_span_id,
            metadata=call_metadata,
        )
        if result.records:
            self._history.append(result.records[-1])
        return result

    @abstractmethod
    def export_tool_definitions(self) -> list[dict[str, Any]]:
        raise NotImplementedError

    @staticmethod
    def ensure_call_id(raw_id: Any) -> str:
        if isinstance(raw_id, str) and raw_id.strip():
            return raw_id.strip()
        return new_identifier("call")
