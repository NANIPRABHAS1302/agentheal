from __future__ import annotations

import json
import math
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class FailureType(str, Enum):
    SCHEMA_VIOLATION = "schema_violation"
    WRONG_TOOL = "wrong_tool"
    BAD_ARGS = "bad_args"
    TIMEOUT = "timeout"
    EMPTY_RESULT = "empty_result"
    LOOP = "loop"


class Severity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class EventKind(str, Enum):
    RUN_START = "run_start"
    RUN_END = "run_end"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    FAILURE_DETECTED = "failure_detected"
    RECOVERY_ATTEMPT = "recovery_attempt"
    RECOVERY_SUCCEEDED = "recovery_succeeded"
    RECOVERY_FAILED = "recovery_failed"


def new_identifier(prefix: str = "") -> str:
    raw = uuid.uuid4().hex[:16]
    return f"{prefix}_{raw}" if prefix else raw


def serialize_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        if math.isnan(value):
            return "NaN"
        if math.isinf(value):
            return "Infinity" if value > 0 else "-Infinity"
        return value
    if isinstance(value, Enum):
        return serialize_value(value.value)
    if isinstance(value, Mapping):
        return {str(k): serialize_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [serialize_value(item) for item in value]
    if isinstance(value, (set, frozenset)):
        serialized_items = [serialize_value(item) for item in value]
        return sorted(serialized_items, key=lambda item: json.dumps(item, sort_keys=True))
    to_dict_fn = getattr(value, "to_dict", None)
    if callable(to_dict_fn):
        return serialize_value(to_dict_fn())
    return repr(value)


def canonical_json(value: Any) -> str:
    return json.dumps(serialize_value(value), sort_keys=True, separators=(",", ":"))


@dataclass
class ToolSpec:
    name: str
    description: str = ""
    input_schema: dict[str, Any] = field(default_factory=dict)
    output_schema: dict[str, Any] | None = None
    timeout_seconds: float | None = None
    allow_empty_result: bool = False
    keywords: tuple[str, ...] = ()
    arg_validators: dict[str, Callable[[Any], bool]] = field(default_factory=dict, repr=False)

    @classmethod
    def from_callable(
        cls,
        fn: Callable[..., Any],
        *,
        name: str | None = None,
        description: str = "",
        timeout_seconds: float | None = None,
        allow_empty_result: bool = False,
        keywords: tuple[str, ...] = (),
        arg_validators: dict[str, Callable[[Any], bool]] | None = None,
    ) -> ToolSpec:
        from agentheal.core.schema import infer_schema_from_callable

        resolved_name = name or str(getattr(fn, "__name__", "anonymous_tool"))
        inferred_input = infer_schema_from_callable(fn)
        return cls(
            name=resolved_name,
            description=description,
            input_schema=inferred_input,
            timeout_seconds=timeout_seconds,
            allow_empty_result=allow_empty_result,
            keywords=keywords,
            arg_validators=dict(arg_validators) if arg_validators else {},
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": serialize_value(self.input_schema),
            "output_schema": serialize_value(self.output_schema),
            "timeout_seconds": self.timeout_seconds,
            "allow_empty_result": self.allow_empty_result,
            "keywords": list(self.keywords),
        }


@dataclass
class ToolCallRecord:
    tool_name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    call_id: str = field(default_factory=lambda: new_identifier("call"))
    intent: str = ""
    result: Any = None
    error: str | None = None
    error_type: str | None = None
    duration_ms: float = 0.0
    timeout_ms: float | None = None
    timed_out: bool = False
    attempt: int = 1
    tokens_used: int = 0
    timestamp: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)

    def signature_key(self) -> str:
        return f"{self.tool_name}:{canonical_json(self.arguments)}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "call_id": self.call_id,
            "tool_name": self.tool_name,
            "arguments": serialize_value(self.arguments),
            "intent": self.intent,
            "result": serialize_value(self.result),
            "error": self.error,
            "error_type": self.error_type,
            "duration_ms": self.duration_ms,
            "timeout_ms": self.timeout_ms,
            "timed_out": self.timed_out,
            "attempt": self.attempt,
            "tokens_used": self.tokens_used,
            "timestamp": self.timestamp,
            "metadata": serialize_value(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ToolCallRecord:
        raw_args = data.get("arguments")
        args_dict = dict(raw_args) if isinstance(raw_args, Mapping) else {}
        raw_meta = data.get("metadata")
        meta_dict = dict(raw_meta) if isinstance(raw_meta, Mapping) else {}
        raw_timeout = data.get("timeout_ms")
        timeout_val = float(raw_timeout) if isinstance(raw_timeout, (int, float)) else None
        return cls(
            call_id=str(data.get("call_id") or new_identifier("call")),
            tool_name=str(data["tool_name"]),
            arguments=args_dict,
            intent=str(data.get("intent", "")),
            result=data.get("result"),
            error=str(data["error"]) if data.get("error") is not None else None,
            error_type=str(data["error_type"]) if data.get("error_type") is not None else None,
            duration_ms=float(data.get("duration_ms", 0.0)),
            timeout_ms=timeout_val,
            timed_out=bool(data.get("timed_out", False)),
            attempt=int(data.get("attempt", 1)),
            tokens_used=int(data.get("tokens_used", 0)),
            timestamp=float(data.get("timestamp", time.time())),
            metadata=meta_dict,
        )


@dataclass(frozen=True)
class FailureDetection:
    failure_type: FailureType
    detector_name: str
    tool_name: str
    call_id: str
    message: str
    severity: Severity = Severity.MEDIUM
    details: dict[str, Any] = field(default_factory=dict)
    recoverable: bool = True
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "failure_type": self.failure_type.value,
            "detector_name": self.detector_name,
            "tool_name": self.tool_name,
            "call_id": self.call_id,
            "message": self.message,
            "severity": self.severity.value,
            "details": serialize_value(self.details),
            "recoverable": self.recoverable,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FailureDetection:
        raw_details = data.get("details")
        details_dict = dict(raw_details) if isinstance(raw_details, Mapping) else {}
        return cls(
            failure_type=FailureType(str(data["failure_type"])),
            detector_name=str(data["detector_name"]),
            tool_name=str(data["tool_name"]),
            call_id=str(data["call_id"]),
            message=str(data["message"]),
            severity=Severity(str(data.get("severity", Severity.MEDIUM.value))),
            details=details_dict,
            recoverable=bool(data.get("recoverable", True)),
            timestamp=float(data.get("timestamp", time.time())),
        )


@dataclass(frozen=True)
class TraceSummary:
    trace_id: str
    agent_name: str
    total_events: int
    tool_calls: int
    failures_by_type: dict[str, int]
    recoveries_attempted: int
    recoveries_succeeded: int
    recoveries_failed: int
    total_duration_ms: float
    total_tokens_used: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "agent_name": self.agent_name,
            "total_events": self.total_events,
            "tool_calls": self.tool_calls,
            "failures_by_type": dict(self.failures_by_type),
            "recoveries_attempted": self.recoveries_attempted,
            "recoveries_succeeded": self.recoveries_succeeded,
            "recoveries_failed": self.recoveries_failed,
            "total_duration_ms": self.total_duration_ms,
            "total_tokens_used": self.total_tokens_used,
        }
