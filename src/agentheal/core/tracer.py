from __future__ import annotations

import datetime
import json
import threading
import time
import types
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentheal.core.types import (
    EventKind,
    FailureDetection,
    FailureType,
    ToolCallRecord,
    TraceSummary,
    new_identifier,
    serialize_value,
)


def format_iso_utc(timestamp: float) -> str:
    return datetime.datetime.fromtimestamp(timestamp, tz=datetime.timezone.utc).isoformat()


@dataclass(frozen=True)
class TraceEvent:
    event_id: str
    trace_id: str
    span_id: str
    parent_span_id: str | None
    kind: EventKind
    timestamp: float
    iso_timestamp: str
    agent_name: str
    tool_name: str | None = None
    duration_ms: float | None = None
    tokens_used: int = 0
    failure_type: FailureType | None = None
    payload: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_span_id": self.parent_span_id,
            "kind": self.kind.value,
            "timestamp": self.timestamp,
            "iso_timestamp": self.iso_timestamp,
            "agent_name": self.agent_name,
            "tool_name": self.tool_name,
            "duration_ms": self.duration_ms,
            "tokens_used": self.tokens_used,
            "failure_type": self.failure_type.value if self.failure_type is not None else None,
            "payload": serialize_value(self.payload),
            "metadata": serialize_value(self.metadata),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TraceEvent:
        raw_duration = data.get("duration_ms")
        duration_val = float(raw_duration) if isinstance(raw_duration, (int, float)) else None
        raw_failure = data.get("failure_type")
        failure_val = FailureType(str(raw_failure)) if raw_failure is not None else None
        raw_payload = data.get("payload")
        payload_dict = dict(raw_payload) if isinstance(raw_payload, Mapping) else {}
        raw_meta = data.get("metadata")
        meta_dict = dict(raw_meta) if isinstance(raw_meta, Mapping) else {}
        ts = float(data["timestamp"])
        iso_ts = str(data.get("iso_timestamp") or format_iso_utc(ts))
        return cls(
            event_id=str(data["event_id"]),
            trace_id=str(data["trace_id"]),
            span_id=str(data["span_id"]),
            parent_span_id=(
                str(data["parent_span_id"]) if data.get("parent_span_id") is not None else None
            ),
            kind=EventKind(str(data["kind"])),
            timestamp=ts,
            iso_timestamp=iso_ts,
            agent_name=str(data.get("agent_name", "default-agent")),
            tool_name=str(data["tool_name"]) if data.get("tool_name") is not None else None,
            duration_ms=duration_val,
            tokens_used=int(data.get("tokens_used", 0)),
            failure_type=failure_val,
            payload=payload_dict,
            metadata=meta_dict,
        )

    @classmethod
    def from_json(cls, line: str) -> TraceEvent:
        parsed: Any = json.loads(line)
        if not isinstance(parsed, Mapping):
            raise ValueError("TraceEvent JSON line must decode to an object")
        return cls.from_dict(parsed)


class ToolSpanContext:
    def __init__(
        self,
        tracer: JsonlTracer,
        *,
        tool_name: str,
        arguments: Mapping[str, Any] | None = None,
        intent: str = "",
        timeout_ms: float | None = None,
        trace_id: str | None = None,
        parent_span_id: str | None = None,
        agent_name: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self._tracer = tracer
        self.trace_id = trace_id or tracer.active_trace_id or new_identifier("trace")
        self.span_id = new_identifier("span")
        self.parent_span_id = parent_span_id
        self._agent_name = agent_name or tracer.agent_name
        self._metadata = dict(metadata) if metadata else {}
        self._start_perf = 0.0
        self.record = ToolCallRecord(
            tool_name=tool_name,
            arguments=dict(arguments) if arguments else {},
            intent=intent,
            timeout_ms=timeout_ms,
            metadata=dict(self._metadata),
        )

    def set_result(self, result: Any, *, tokens_used: int = 0) -> None:
        self.record.result = result
        self.record.tokens_used += tokens_used

    def mark_timed_out(self, timeout_ms: float | None = None) -> None:
        self.record.timed_out = True
        if timeout_ms is not None:
            self.record.timeout_ms = timeout_ms

    def __enter__(self) -> ToolSpanContext:
        self._start_perf = time.perf_counter()
        self.record.timestamp = time.time()
        self._tracer.record_tool_call(
            self.record,
            trace_id=self.trace_id,
            span_id=self.span_id,
            parent_span_id=self.parent_span_id,
            agent_name=self._agent_name,
            metadata=self._metadata,
        )
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: types.TracebackType | None,
    ) -> None:
        elapsed_ms = (time.perf_counter() - self._start_perf) * 1000.0
        self.record.duration_ms = round(elapsed_ms, 4)
        if exc_val is not None:
            self.record.error = str(exc_val)
            self.record.error_type = exc_type.__name__ if exc_type is not None else "Exception"
            if isinstance(exc_val, TimeoutError):
                self.record.timed_out = True
        self._tracer.record_tool_result(
            self.record,
            trace_id=self.trace_id,
            span_id=self.span_id,
            parent_span_id=self.parent_span_id,
            agent_name=self._agent_name,
            metadata=self._metadata,
        )


class RunTraceContext:
    def __init__(
        self,
        tracer: JsonlTracer,
        *,
        trace_id: str | None = None,
        agent_name: str | None = None,
        payload: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self._tracer = tracer
        self.trace_id = trace_id or new_identifier("trace")
        self.span_id = new_identifier("run")
        self.agent_name = agent_name or tracer.agent_name
        self._payload = dict(payload) if payload else {}
        self._metadata = dict(metadata) if metadata else {}
        self._tokens_used = 0
        self._start_perf = 0.0
        self._previous_trace_id: str | None = None

    def add_tokens(self, count: int) -> None:
        self._tokens_used += count

    def trace_tool_call(
        self,
        tool_name: str,
        arguments: Mapping[str, Any] | None = None,
        *,
        intent: str = "",
        timeout_ms: float | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ToolSpanContext:
        return self._tracer.trace_tool_call(
            tool_name=tool_name,
            arguments=arguments,
            intent=intent,
            timeout_ms=timeout_ms,
            trace_id=self.trace_id,
            parent_span_id=self.span_id,
            agent_name=self.agent_name,
            metadata=metadata,
        )

    def __enter__(self) -> RunTraceContext:
        self._previous_trace_id = self._tracer.active_trace_id
        self._tracer.set_active_trace_id(self.trace_id)
        self._start_perf = time.perf_counter()
        self._tracer.record_event(
            kind=EventKind.RUN_START,
            trace_id=self.trace_id,
            span_id=self.span_id,
            parent_span_id=None,
            agent_name=self.agent_name,
            payload=self._payload,
            metadata=self._metadata,
        )
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: types.TracebackType | None,
    ) -> None:
        elapsed_ms = round((time.perf_counter() - self._start_perf) * 1000.0, 4)
        end_payload: dict[str, Any] = {
            "status": "error" if exc_val is not None else "ok",
        }
        if exc_val is not None:
            end_payload["error"] = str(exc_val)
            end_payload["error_type"] = exc_type.__name__ if exc_type is not None else "Exception"
        self._tracer.record_event(
            kind=EventKind.RUN_END,
            trace_id=self.trace_id,
            span_id=self.span_id,
            parent_span_id=None,
            agent_name=self.agent_name,
            duration_ms=elapsed_ms,
            tokens_used=self._tokens_used,
            payload=end_payload,
            metadata=self._metadata,
        )
        self._tracer.set_active_trace_id(self._previous_trace_id)


class JsonlTracer:
    def __init__(
        self,
        path: Path | str | None = None,
        *,
        agent_name: str = "default-agent",
        keep_in_memory: bool = True,
    ) -> None:
        self._path = Path(path) if path is not None else None
        self.agent_name = agent_name
        self._keep_in_memory = keep_in_memory
        self._events: list[TraceEvent] = []
        self._lock = threading.Lock()
        self._active_trace_id: str | None = None
        if self._path is not None:
            self._path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def path(self) -> Path | None:
        return self._path

    @property
    def active_trace_id(self) -> str | None:
        return self._active_trace_id

    def set_active_trace_id(self, trace_id: str | None) -> None:
        self._active_trace_id = trace_id

    @property
    def events(self) -> list[TraceEvent]:
        with self._lock:
            return list(self._events)

    def clear_memory(self) -> None:
        with self._lock:
            self._events.clear()

    def record_event(
        self,
        *,
        kind: EventKind,
        trace_id: str | None = None,
        span_id: str | None = None,
        parent_span_id: str | None = None,
        agent_name: str | None = None,
        tool_name: str | None = None,
        duration_ms: float | None = None,
        tokens_used: int = 0,
        failure_type: FailureType | None = None,
        payload: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
        timestamp: float | None = None,
    ) -> TraceEvent:
        now = timestamp if timestamp is not None else time.time()
        resolved_trace_id = trace_id or self._active_trace_id or new_identifier("trace")
        resolved_span_id = span_id or new_identifier("span")
        event = TraceEvent(
            event_id=new_identifier("evt"),
            trace_id=resolved_trace_id,
            span_id=resolved_span_id,
            parent_span_id=parent_span_id,
            kind=kind,
            timestamp=now,
            iso_timestamp=format_iso_utc(now),
            agent_name=agent_name or self.agent_name,
            tool_name=tool_name,
            duration_ms=duration_ms,
            tokens_used=tokens_used,
            failure_type=failure_type,
            payload=dict(payload) if payload else {},
            metadata=dict(metadata) if metadata else {},
        )
        json_line = event.to_json()
        with self._lock:
            if self._keep_in_memory:
                self._events.append(event)
            if self._path is not None:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                with self._path.open("a", encoding="utf-8", newline="\n") as handle:
                    handle.write(json_line + "\n")
                    handle.flush()
        return event

    def record_tool_call(
        self,
        record: ToolCallRecord,
        *,
        trace_id: str | None = None,
        span_id: str | None = None,
        parent_span_id: str | None = None,
        agent_name: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> TraceEvent:
        return self.record_event(
            kind=EventKind.TOOL_CALL,
            trace_id=trace_id,
            span_id=span_id or record.call_id,
            parent_span_id=parent_span_id,
            agent_name=agent_name,
            tool_name=record.tool_name,
            payload={
                "call_id": record.call_id,
                "arguments": serialize_value(record.arguments),
                "intent": record.intent,
                "attempt": record.attempt,
                "timeout_ms": record.timeout_ms,
            },
            metadata=metadata if metadata is not None else record.metadata,
            timestamp=record.timestamp,
        )

    def record_tool_result(
        self,
        record: ToolCallRecord,
        *,
        trace_id: str | None = None,
        span_id: str | None = None,
        parent_span_id: str | None = None,
        agent_name: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> TraceEvent:
        return self.record_event(
            kind=EventKind.TOOL_RESULT,
            trace_id=trace_id,
            span_id=span_id or record.call_id,
            parent_span_id=parent_span_id,
            agent_name=agent_name,
            tool_name=record.tool_name,
            duration_ms=record.duration_ms,
            tokens_used=record.tokens_used,
            payload={
                "call_id": record.call_id,
                "result": serialize_value(record.result),
                "error": record.error,
                "error_type": record.error_type,
                "timed_out": record.timed_out,
                "attempt": record.attempt,
            },
            metadata=metadata if metadata is not None else record.metadata,
        )

    def record_failure(
        self,
        detection: FailureDetection,
        *,
        trace_id: str | None = None,
        span_id: str | None = None,
        parent_span_id: str | None = None,
        agent_name: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> TraceEvent:
        return self.record_event(
            kind=EventKind.FAILURE_DETECTED,
            trace_id=trace_id,
            span_id=span_id or detection.call_id,
            parent_span_id=parent_span_id,
            agent_name=agent_name,
            tool_name=detection.tool_name,
            failure_type=detection.failure_type,
            payload=detection.to_dict(),
            metadata=metadata,
            timestamp=detection.timestamp,
        )

    def record_recovery_attempt(
        self,
        policy_name: str,
        failure_type: FailureType,
        *,
        tool_name: str | None = None,
        details: Mapping[str, Any] | None = None,
        trace_id: str | None = None,
        span_id: str | None = None,
        parent_span_id: str | None = None,
        agent_name: str | None = None,
    ) -> TraceEvent:
        return self.record_event(
            kind=EventKind.RECOVERY_ATTEMPT,
            trace_id=trace_id,
            span_id=span_id,
            parent_span_id=parent_span_id,
            agent_name=agent_name,
            tool_name=tool_name,
            failure_type=failure_type,
            payload={
                "policy_name": policy_name,
                "details": serialize_value(dict(details) if details else {}),
            },
        )

    def record_recovery_outcome(
        self,
        policy_name: str,
        failure_type: FailureType,
        *,
        succeeded: bool,
        tool_name: str | None = None,
        duration_ms: float | None = None,
        tokens_used: int = 0,
        details: Mapping[str, Any] | None = None,
        trace_id: str | None = None,
        span_id: str | None = None,
        parent_span_id: str | None = None,
        agent_name: str | None = None,
    ) -> TraceEvent:
        outcome_kind = EventKind.RECOVERY_SUCCEEDED if succeeded else EventKind.RECOVERY_FAILED
        return self.record_event(
            kind=outcome_kind,
            trace_id=trace_id,
            span_id=span_id,
            parent_span_id=parent_span_id,
            agent_name=agent_name,
            tool_name=tool_name,
            duration_ms=duration_ms,
            tokens_used=tokens_used,
            failure_type=failure_type,
            payload={
                "policy_name": policy_name,
                "succeeded": succeeded,
                "details": serialize_value(dict(details) if details else {}),
            },
        )

    def trace_run(
        self,
        *,
        trace_id: str | None = None,
        agent_name: str | None = None,
        payload: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> RunTraceContext:
        return RunTraceContext(
            self,
            trace_id=trace_id,
            agent_name=agent_name,
            payload=payload,
            metadata=metadata,
        )

    def trace_tool_call(
        self,
        tool_name: str,
        arguments: Mapping[str, Any] | None = None,
        *,
        intent: str = "",
        timeout_ms: float | None = None,
        trace_id: str | None = None,
        parent_span_id: str | None = None,
        agent_name: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ToolSpanContext:
        return ToolSpanContext(
            self,
            tool_name=tool_name,
            arguments=arguments,
            intent=intent,
            timeout_ms=timeout_ms,
            trace_id=trace_id,
            parent_span_id=parent_span_id,
            agent_name=agent_name,
            metadata=metadata,
        )

    @classmethod
    def load_jsonl(cls, path: Path | str) -> list[TraceEvent]:
        target = Path(path)
        if not target.exists():
            return []
        loaded: list[TraceEvent] = []
        with target.open("r", encoding="utf-8") as handle:
            for raw_line in handle:
                stripped = raw_line.strip()
                if stripped:
                    loaded.append(TraceEvent.from_json(stripped))
        return loaded

    def read_events(
        self,
        *,
        trace_id: str | None = None,
        kind: EventKind | None = None,
    ) -> list[TraceEvent]:
        if self._path is not None and self._path.exists():
            source = self.load_jsonl(self._path)
        else:
            source = self.events
        filtered: list[TraceEvent] = []
        for evt in source:
            if trace_id is not None and evt.trace_id != trace_id:
                continue
            if kind is not None and evt.kind is not kind:
                continue
            filtered.append(evt)
        return filtered

    def summarize(self, trace_id: str | None = None) -> TraceSummary:
        target_events = self.read_events(trace_id=trace_id)
        resolved_trace_id = (
            trace_id
            or (target_events[0].trace_id if target_events else None)
            or self._active_trace_id
            or "empty"
        )
        resolved_agent = target_events[0].agent_name if target_events else self.agent_name

        tool_calls = 0
        failures_by_type: dict[str, int] = {}
        recoveries_attempted = 0
        recoveries_succeeded = 0
        recoveries_failed = 0
        run_end_duration: float | None = None
        summed_tool_duration = 0.0
        total_tokens = 0

        for evt in target_events:
            total_tokens += evt.tokens_used
            if evt.kind is EventKind.TOOL_CALL:
                tool_calls += 1
            elif evt.kind is EventKind.TOOL_RESULT:
                if evt.duration_ms is not None:
                    summed_tool_duration += evt.duration_ms
            elif evt.kind is EventKind.FAILURE_DETECTED and evt.failure_type is not None:
                key = evt.failure_type.value
                failures_by_type[key] = failures_by_type.get(key, 0) + 1
            elif evt.kind is EventKind.RECOVERY_ATTEMPT:
                recoveries_attempted += 1
            elif evt.kind is EventKind.RECOVERY_SUCCEEDED:
                recoveries_succeeded += 1
            elif evt.kind is EventKind.RECOVERY_FAILED:
                recoveries_failed += 1
            elif evt.kind is EventKind.RUN_END and evt.duration_ms is not None:
                run_end_duration = evt.duration_ms

        effective_duration = (
            run_end_duration if run_end_duration is not None else round(summed_tool_duration, 4)
        )
        return TraceSummary(
            trace_id=resolved_trace_id,
            agent_name=resolved_agent,
            total_events=len(target_events),
            tool_calls=tool_calls,
            failures_by_type=failures_by_type,
            recoveries_attempted=recoveries_attempted,
            recoveries_succeeded=recoveries_succeeded,
            recoveries_failed=recoveries_failed,
            total_duration_ms=effective_duration,
            total_tokens_used=total_tokens,
        )
