from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from agentheal.core import EventKind, FailureDetection, FailureType, JsonlTracer, Severity
from agentheal.dashboard import (
    OtelExporter,
    SqliteTraceStore,
    create_app,
    to_otlp_span_id,
    to_otlp_trace_id,
)


def _generate_sample_trace_file(path: Path) -> tuple[str, str]:
    tracer = JsonlTracer(path, agent_name="checkout-agent")

    with tracer.trace_run(agent_name="checkout-agent") as run_healed:
        with run_healed.trace_tool_call("calculate_tax", {"amount": -10, "region": "CA"}) as span:
            span.set_result({"total": 108.25}, tokens_used=14)
        tracer.record_failure(
            FailureDetection(
                failure_type=FailureType.BAD_ARGS,
                detector_name="BadArgsDetector",
                tool_name="calculate_tax",
                call_id=span.record.call_id,
                message="Negative amount",
                severity=Severity.MEDIUM,
            ),
            trace_id=run_healed.trace_id,
            span_id=span.span_id,
            parent_span_id=run_healed.span_id,
        )
        tracer.record_recovery_attempt(
            "RepairArgs",
            FailureType.BAD_ARGS,
            tool_name="calculate_tax",
            trace_id=run_healed.trace_id,
            span_id=span.span_id,
            parent_span_id=run_healed.span_id,
        )
        tracer.record_recovery_outcome(
            "RepairArgs",
            FailureType.BAD_ARGS,
            succeeded=True,
            tool_name="calculate_tax",
            duration_ms=2.5,
            tokens_used=12,
            trace_id=run_healed.trace_id,
            span_id=span.span_id,
            parent_span_id=run_healed.span_id,
        )

    with tracer.trace_run(agent_name="search-agent") as run_escalated:
        tracer.record_failure(
            FailureDetection(
                failure_type=FailureType.TIMEOUT,
                detector_name="TimeoutDetector",
                tool_name="search_docs",
                call_id="call_timeout_1",
                message="Upstream timed out",
                severity=Severity.HIGH,
            ),
            trace_id=run_escalated.trace_id,
            span_id="span_timeout_1",
            parent_span_id=run_escalated.span_id,
        )
        tracer.record_recovery_attempt(
            "Escalate",
            FailureType.TIMEOUT,
            tool_name="search_docs",
            trace_id=run_escalated.trace_id,
            span_id="span_timeout_1",
            parent_span_id=run_escalated.span_id,
        )
        tracer.record_recovery_outcome(
            "Escalate",
            FailureType.TIMEOUT,
            succeeded=False,
            tool_name="search_docs",
            trace_id=run_escalated.trace_id,
            span_id="span_timeout_1",
            parent_span_id=run_escalated.span_id,
        )

    return run_healed.trace_id, run_escalated.trace_id


def test_sqlite_trace_store_ingestion_heatmap_and_overview(tmp_path: Path) -> None:
    trace_file = tmp_path / "sample.jsonl"
    healed_id, escalated_id = _generate_sample_trace_file(trace_file)

    store = SqliteTraceStore(tmp_path / "store.sqlite3")
    inserted = store.ingest_jsonl(trace_file)
    assert inserted > 0
    assert store.ingest_jsonl(trace_file) == 0

    traces = store.list_traces()
    assert len(traces) == 2
    by_id = {item["trace_id"]: item for item in traces}
    assert by_id[healed_id]["status"] == "healed"
    assert by_id[escalated_id]["status"] == "escalated"

    summary = store.get_trace_summary(healed_id)
    assert summary is not None
    assert summary.recoveries_succeeded == 1
    assert store.get_trace_summary("nonexistent") is None

    heatmap = store.get_failure_heatmap()
    assert heatmap["tools"] == ["calculate_tax", "search_docs"]
    assert heatmap["totals_by_failure"]["bad_args"] == 1
    assert heatmap["totals_by_failure"]["timeout"] == 1
    assert heatmap["max_cell_count"] == 1

    overview = store.get_overview_stats()
    assert overview["total_traces"] == 2
    assert overview["total_failures"] == 2
    assert overview["recoveries_succeeded"] == 1
    assert overview["recoveries_failed"] == 1
    assert overview["recovery_rate"] == 0.5
    assert overview["policy_invocations"]["RepairArgs"] == 1

    store.clear()
    assert store.list_traces() == []


def test_otel_exporter_payload_file_and_http_sender(tmp_path: Path) -> None:
    trace_file = tmp_path / "otel_src.jsonl"
    healed_id, _escalated_id = _generate_sample_trace_file(trace_file)
    events = JsonlTracer.load_jsonl(trace_file)

    assert len(to_otlp_trace_id(healed_id)) == 32
    assert len(to_otlp_span_id("span_abc")) == 16

    sent_payloads: list[dict[str, Any]] = []

    def fake_sender(
        endpoint: str,
        body: bytes,
        headers: Mapping[str, str],
        timeout: float,
    ) -> int:
        sent_payloads.append(
            {
                "endpoint": endpoint,
                "headers": dict(headers),
                "timeout": timeout,
                "json": json.loads(body.decode("utf-8")),
            }
        )
        return 200

    exporter = OtelExporter(service_name="agentheal-test", http_sender=fake_sender)
    otlp = exporter.build_otlp_payload(events)
    spans = otlp["resourceSpans"][0]["scopeSpans"][0]["spans"]
    assert len(spans) >= 3
    assert any(s["name"] == "agentheal.tool.calculate_tax" for s in spans)
    assert any(s["status"]["code"] == 2 for s in spans)

    out_path = exporter.write_otlp_json(events, tmp_path / "exports" / "otel.json")
    assert out_path.exists()
    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert loaded == otlp

    status_code = exporter.post_otlp_http(
        events,
        "http://127.0.0.1:4318/v1/traces",
        headers={"X-Env": "offline"},
    )
    assert status_code == 200
    assert sent_payloads[0]["headers"]["X-Env"] == "offline"


def test_fastapi_dashboard_endpoints_and_static_mount(tmp_path: Path) -> None:
    trace_file = tmp_path / "preload.jsonl"
    healed_id, _escalated_id = _generate_sample_trace_file(trace_file)

    static_dir = tmp_path / "dist"
    static_dir.mkdir()
    (static_dir / "index.html").write_text(
        "<html><body>AgentHeal UI</body></html>", encoding="utf-8"
    )

    app = create_app(
        db_path=tmp_path / "api.sqlite3",
        trace_file=trace_file,
        static_dir=static_dir,
    )
    client = TestClient(app)

    health_res = client.get("/health")
    assert health_res.status_code == 200
    assert health_res.json()["traces"] == 2

    overview_res = client.get("/api/overview")
    assert overview_res.status_code == 200
    assert overview_res.json()["total_failures"] == 2

    traces_res = client.get("/api/traces")
    assert traces_res.status_code == 200
    assert traces_res.json()["count"] == 2

    detail_res = client.get(f"/api/traces/{healed_id}")
    assert detail_res.status_code == 200
    assert detail_res.json()["trace_id"] == healed_id
    assert len(detail_res.json()["events"]) >= 4

    assert client.get("/api/traces/unknown_id").status_code == 404

    heatmap_res = client.get("/api/heatmap")
    assert heatmap_res.status_code == 200
    assert "calculate_tax" in heatmap_res.json()["tools"]

    otel_res = client.get("/api/otel/export", params={"trace_id": healed_id})
    assert otel_res.status_code == 200
    assert len(otel_res.json()["resourceSpans"][0]["scopeSpans"][0]["spans"]) >= 2
    assert client.get("/api/otel/export", params={"trace_id": "missing"}).status_code == 404

    tracer = JsonlTracer(keep_in_memory=True, agent_name="ingest-agent")
    evt = tracer.record_event(kind=EventKind.TOOL_CALL, trace_id="trace_ingested", tool_name="ping")
    ingest_res = client.post("/api/ingest/events", json={"events": [evt.to_dict()]})
    assert ingest_res.status_code == 200
    assert ingest_res.json() == {"received": 1, "inserted": 1}

    seed_res = client.post("/api/demo/seed", json={"limit": 7, "seed": 42})
    assert seed_res.status_code == 200
    assert seed_res.json()["tasks_run"] == 7
    assert seed_res.json()["events_inserted"] > 0

    ui_res = client.get("/")
    assert ui_res.status_code == 200
    assert "AgentHeal UI" in ui_res.text


def test_policy_metrics_empty_database(tmp_path: Path) -> None:
    with TestClient(create_app(db_path=tmp_path / "empty.sqlite3")) as client:
        response = client.get("/api/metrics/policies")
    assert response.status_code == 200
    assert response.json() == []


def test_policy_metrics_group_completed_recoveries(tmp_path: Path) -> None:
    trace_file = tmp_path / "policy-events.jsonl"
    _generate_sample_trace_file(trace_file)
    app = create_app(db_path=tmp_path / "metrics.sqlite3", trace_file=trace_file)

    tracer = JsonlTracer(keep_in_memory=True)
    tracer.record_recovery_outcome(
        "RepairArgs", FailureType.BAD_ARGS, succeeded=False, tokens_used=6
    )
    tracer.record_recovery_attempt("RepairArgs", FailureType.BAD_ARGS)
    tracer.record_recovery_outcome("", FailureType.BAD_ARGS, succeeded=True, tokens_used=400)
    tracer.record_event(kind=EventKind.RECOVERY_SUCCEEDED, tokens_used=500)

    with TestClient(app) as client:
        ingest = client.post(
            "/api/ingest/events",
            json={"events": [event.to_dict() for event in tracer.events]},
        )
        assert ingest.status_code == 200
        response = client.get("/api/metrics/policies")

    assert response.status_code == 200
    assert response.json() == [
        {
            "policy_name": "Escalate",
            "completed_recoveries": 1,
            "recovery_success_rate": 0.0,
            "average_tokens": 0.0,
        },
        {
            "policy_name": "RepairArgs",
            "completed_recoveries": 2,
            "recovery_success_rate": 0.5,
            "average_tokens": 9.0,
        },
    ]
