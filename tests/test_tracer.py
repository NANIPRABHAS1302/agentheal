from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from agentheal.core import (
    EventKind,
    FailureDetection,
    FailureType,
    JsonlTracer,
    Severity,
    TraceEvent,
)


def test_jsonl_tracer_run_and_tool_lifecycle(tmp_path: Path) -> None:
    trace_file = tmp_path / "logs" / "agent_trace.jsonl"
    tracer = JsonlTracer(trace_file, agent_name="order-agent")

    with tracer.trace_run(payload={"task": "lookup_order"}, metadata={"env": "ci"}) as run_ctx:
        run_ctx.add_tokens(25)
        with run_ctx.trace_tool_call(
            "get_order",
            {"order_id": "ORD-100"},
            intent="fetch order details",
            timeout_ms=500.0,
        ) as span:
            span.set_result({"order_id": "ORD-100", "status": "shipped"}, tokens_used=12)

        detection = FailureDetection(
            failure_type=FailureType.EMPTY_RESULT,
            detector_name="EmptyResultDetector",
            tool_name="get_tracking",
            call_id="call_track_1",
            message="Tracking empty",
            severity=Severity.LOW,
        )
        tracer.record_failure(detection, trace_id=run_ctx.trace_id, parent_span_id=run_ctx.span_id)
        tracer.record_recovery_attempt(
            "FallbackTool",
            FailureType.EMPTY_RESULT,
            tool_name="get_tracking",
            details={"fallback": "carrier_lookup"},
            trace_id=run_ctx.trace_id,
        )
        tracer.record_recovery_outcome(
            "FallbackTool",
            FailureType.EMPTY_RESULT,
            succeeded=True,
            tool_name="carrier_lookup",
            duration_ms=8.5,
            tokens_used=15,
            trace_id=run_ctx.trace_id,
        )

    assert trace_file.exists()
    loaded = JsonlTracer.load_jsonl(trace_file)
    assert len(loaded) == 7
    kinds = [evt.kind for evt in loaded]
    assert kinds == [
        EventKind.RUN_START,
        EventKind.TOOL_CALL,
        EventKind.TOOL_RESULT,
        EventKind.FAILURE_DETECTED,
        EventKind.RECOVERY_ATTEMPT,
        EventKind.RECOVERY_SUCCEEDED,
        EventKind.RUN_END,
    ]

    summary = tracer.summarize(run_ctx.trace_id)
    assert summary.trace_id == run_ctx.trace_id
    assert summary.agent_name == "order-agent"
    assert summary.total_events == 7
    assert summary.tool_calls == 1
    assert summary.failures_by_type == {"empty_result": 1}
    assert summary.recoveries_attempted == 1
    assert summary.recoveries_succeeded == 1
    assert summary.recoveries_failed == 0
    assert summary.total_tokens_used == 52
    assert summary.total_duration_ms >= 0.0
    assert summary.to_dict()["tool_calls"] == 1


def test_tracer_exception_and_timeout_recording(tmp_path: Path) -> None:
    tracer = JsonlTracer(tmp_path / "errors.jsonl", agent_name="faulty-agent")

    with (
        pytest.raises(TimeoutError, match="gateway timeout"),
        tracer.trace_run() as run_ctx,
        run_ctx.trace_tool_call("remote_api", {"endpoint": "/v1"}) as span,
    ):
        span.mark_timed_out(250.0)
        raise TimeoutError("gateway timeout")

    tool_results = tracer.read_events(trace_id=run_ctx.trace_id, kind=EventKind.TOOL_RESULT)
    assert len(tool_results) == 1
    assert tool_results[0].payload["timed_out"] is True
    assert tool_results[0].payload["error_type"] == "TimeoutError"

    run_ends = tracer.read_events(trace_id=run_ctx.trace_id, kind=EventKind.RUN_END)
    assert len(run_ends) == 1
    assert run_ends[0].payload["status"] == "error"
    assert run_ends[0].payload["error_type"] == "TimeoutError"


def test_tracer_memory_modes_filtering_and_invalid_json(tmp_path: Path) -> None:
    disk_only_path = tmp_path / "disk_only.jsonl"
    tracer = JsonlTracer(disk_only_path, keep_in_memory=False)
    tracer.record_recovery_outcome(
        "RetryBackoff",
        FailureType.TIMEOUT,
        succeeded=False,
        trace_id="trace_a",
    )
    tracer.record_event(kind=EventKind.TOOL_CALL, trace_id="trace_b", tool_name="ping")
    assert tracer.events == []
    assert len(tracer.read_events(trace_id="trace_a")) == 1
    assert tracer.summarize("trace_a").recoveries_failed == 1

    mem_tracer = JsonlTracer(keep_in_memory=True)
    mem_tracer.record_event(kind=EventKind.TOOL_CALL, trace_id="t1", tool_name="echo")
    assert len(mem_tracer.read_events()) == 1
    mem_tracer.clear_memory()
    assert mem_tracer.read_events() == []
    assert JsonlTracer.load_jsonl(tmp_path / "missing.jsonl") == []

    with pytest.raises(ValueError, match="must decode to an object"):
        TraceEvent.from_json("[1, 2, 3]")


def test_tracer_thread_safe_concurrent_writes(tmp_path: Path) -> None:
    trace_path = tmp_path / "concurrent.jsonl"
    tracer = JsonlTracer(trace_path, agent_name="parallel-agent")

    def worker(worker_id: int) -> None:
        for step in range(25):
            tracer.record_event(
                kind=EventKind.TOOL_CALL,
                trace_id=f"trace_{worker_id}",
                tool_name="compute",
                payload={"worker": worker_id, "step": step},
            )

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(worker, idx) for idx in range(8)]
        for fut in futures:
            fut.result()

    persisted = JsonlTracer.load_jsonl(trace_path)
    assert len(persisted) == 200
    assert len(tracer.events) == 200
