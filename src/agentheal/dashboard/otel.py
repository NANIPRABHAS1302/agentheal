from __future__ import annotations

import hashlib
import json
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from agentheal._version import __version__
from agentheal.core.tracer import TraceEvent
from agentheal.core.types import EventKind


def to_otlp_trace_id(trace_id: str) -> str:
    return hashlib.sha256(trace_id.encode("utf-8")).hexdigest()[:32]


def to_otlp_span_id(span_id: str) -> str:
    return hashlib.sha256(span_id.encode("utf-8")).hexdigest()[:16]


def _otlp_attribute(key: str, value: Any) -> dict[str, Any]:
    if isinstance(value, bool):
        return {"key": key, "value": {"boolValue": value}}
    if isinstance(value, int):
        return {"key": key, "value": {"intValue": str(value)}}
    if isinstance(value, float):
        return {"key": key, "value": {"doubleValue": value}}
    return {"key": key, "value": {"stringValue": str(value)}}


def _to_unix_nano(timestamp_seconds: float) -> str:
    return str(int(timestamp_seconds * 1_000_000_000))


class OtelExporter:
    def __init__(
        self,
        *,
        service_name: str = "agentheal",
        scope_name: str = "agentheal.telemetry",
        http_sender: Callable[[str, bytes, Mapping[str, str], float], int] | None = None,
    ) -> None:
        self._service_name = service_name
        self._scope_name = scope_name
        self._http_sender = http_sender

    def build_otlp_payload(self, events: Sequence[TraceEvent]) -> dict[str, Any]:
        grouped: dict[tuple[str, str], list[TraceEvent]] = {}
        order: list[tuple[str, str]] = []
        for evt in events:
            key = (evt.trace_id, evt.span_id)
            if key not in grouped:
                grouped[key] = []
                order.append(key)
            grouped[key].append(evt)

        spans: list[dict[str, Any]] = []
        for key in order:
            span_events_list = grouped[key]
            first = span_events_list[0]
            last = span_events_list[-1]
            start_ts = min(item.timestamp for item in span_events_list)
            duration_ms = next(
                (
                    item.duration_ms
                    for item in reversed(span_events_list)
                    if item.duration_ms is not None
                ),
                None,
            )
            if duration_ms is not None and duration_ms > 0.0:
                end_ts = start_ts + (duration_ms / 1000.0)
            else:
                end_ts = max(item.timestamp for item in span_events_list)

            tool_name = next((item.tool_name for item in span_events_list if item.tool_name), None)
            span_name = (
                f"agentheal.tool.{tool_name}" if tool_name else f"agentheal.{first.kind.value}"
            )
            span_kind = 3 if tool_name else 1
            tokens_total = sum(item.tokens_used for item in span_events_list)
            failures = [
                item.failure_type.value
                for item in span_events_list
                if item.kind is EventKind.FAILURE_DETECTED and item.failure_type is not None
            ]
            healed = any(item.kind is EventKind.RECOVERY_SUCCEEDED for item in span_events_list)
            failed_recovery = any(
                item.kind is EventKind.RECOVERY_FAILED for item in span_events_list
            )
            error_msg = next(
                (
                    str(item.payload["error"])
                    for item in reversed(span_events_list)
                    if item.payload.get("error") is not None
                ),
                None,
            )

            attributes: list[dict[str, Any]] = [
                _otlp_attribute("agentheal.agent_name", first.agent_name),
                _otlp_attribute("agentheal.raw_trace_id", first.trace_id),
                _otlp_attribute("agentheal.raw_span_id", first.span_id),
                _otlp_attribute("agentheal.tokens_used", tokens_total),
                _otlp_attribute("agentheal.healed", healed),
            ]
            if tool_name is not None:
                attributes.append(_otlp_attribute("agentheal.tool_name", tool_name))
            if failures:
                attributes.append(_otlp_attribute("agentheal.failure_types", ",".join(failures)))

            otel_events: list[dict[str, Any]] = []
            for item in span_events_list:
                ev_attrs: list[dict[str, Any]] = [
                    _otlp_attribute("agentheal.event_id", item.event_id),
                    _otlp_attribute("agentheal.event_kind", item.kind.value),
                ]
                if item.failure_type is not None:
                    ev_attrs.append(
                        _otlp_attribute("agentheal.failure_type", item.failure_type.value)
                    )
                if item.payload.get("policy_name"):
                    ev_attrs.append(
                        _otlp_attribute("agentheal.policy_name", str(item.payload["policy_name"]))
                    )
                otel_events.append(
                    {
                        "timeUnixNano": _to_unix_nano(item.timestamp),
                        "name": item.kind.value,
                        "attributes": ev_attrs,
                    }
                )

            if (failed_recovery or error_msg is not None) and not healed:
                status: dict[str, Any] = {
                    "code": 2,
                    "message": error_msg or "Recovery failed",
                }
            else:
                status = {"code": 1}

            span_obj: dict[str, Any] = {
                "traceId": to_otlp_trace_id(first.trace_id),
                "spanId": to_otlp_span_id(first.span_id),
                "name": span_name,
                "kind": span_kind,
                "startTimeUnixNano": _to_unix_nano(start_ts),
                "endTimeUnixNano": _to_unix_nano(end_ts),
                "attributes": attributes,
                "events": otel_events,
                "status": status,
            }
            if first.parent_span_id is not None:
                span_obj["parentSpanId"] = to_otlp_span_id(first.parent_span_id)
            if last.kind is EventKind.RUN_END and last.payload.get("status") == "error":
                span_obj["status"] = {
                    "code": 2,
                    "message": str(last.payload.get("error", "Run error")),
                }
            spans.append(span_obj)

        return {
            "resourceSpans": [
                {
                    "resource": {
                        "attributes": [
                            _otlp_attribute("service.name", self._service_name),
                            _otlp_attribute("service.version", __version__),
                        ]
                    },
                    "scopeSpans": [
                        {
                            "scope": {
                                "name": self._scope_name,
                                "version": __version__,
                            },
                            "spans": spans,
                        }
                    ],
                }
            ]
        }

    def write_otlp_json(self, events: Sequence[TraceEvent], path: Path | str) -> Path:
        payload = self.build_otlp_payload(events)
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return target

    def post_otlp_http(
        self,
        events: Sequence[TraceEvent],
        endpoint: str,
        *,
        headers: Mapping[str, str] | None = None,
        timeout_seconds: float = 5.0,
    ) -> int:
        payload = self.build_otlp_payload(events)
        body = json.dumps(payload, sort_keys=True).encode("utf-8")
        req_headers = {"Content-Type": "application/json"}
        if headers:
            req_headers.update({str(k): str(v) for k, v in headers.items()})

        if self._http_sender is not None:
            return self._http_sender(endpoint, body, req_headers, timeout_seconds)

        request = urllib.request.Request(
            endpoint,
            data=body,
            headers=req_headers,
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            return int(response.status)
