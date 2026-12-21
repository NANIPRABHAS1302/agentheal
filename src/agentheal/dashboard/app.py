from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agentheal._version import __version__
from agentheal.bench.suite import AgentHealBench
from agentheal.core.tracer import JsonlTracer, TraceEvent
from agentheal.dashboard.otel import OtelExporter
from agentheal.dashboard.store import PolicyMetrics, SqliteTraceStore


class IngestEventsRequest(BaseModel):
    events: list[dict[str, Any]] = Field(default_factory=list)


class SeedDemoRequest(BaseModel):
    limit: int = Field(default=18, ge=1, le=132)
    seed: int = Field(default=42)
    categories: list[str] | None = None


def _default_static_dir() -> Path:
    return Path(__file__).resolve().parents[3] / "dashboard" / "dist"


def create_app(
    *,
    db_path: Path | str = "agentheal.sqlite3",
    trace_file: Path | str | None = None,
    static_dir: Path | str | None = None,
) -> FastAPI:
    store = SqliteTraceStore(db_path)
    exporter = OtelExporter()

    if trace_file is not None:
        trace_path = Path(trace_file)
        if trace_path.exists():
            store.ingest_jsonl(trace_path)

    app = FastAPI(
        title="AgentHeal Dashboard API",
        version=__version__,
        description="Trace timeline, failure heatmap, and OpenTelemetry export API for AgentHeal.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.store = store
    app.state.exporter = exporter

    @app.get("/health")
    def health() -> dict[str, Any]:
        stats = store.get_overview_stats()
        return {
            "status": "ok",
            "version": __version__,
            "db_path": str(store.db_path),
            "traces": stats["total_traces"],
            "events": stats["total_events"],
        }

    @app.get("/api/overview")
    def overview() -> dict[str, Any]:
        return store.get_overview_stats()

    @app.get(
        "/api/metrics/policies",
        description="Group completed recoveries by policy. Rates are fractions from 0 to 1; "
        "average tokens are per completed recovery, not per trace.",
    )
    def policy_metrics() -> list[PolicyMetrics]:
        return store.get_policy_metrics()

    @app.get("/api/traces")
    def list_traces(
        limit: int = Query(default=50, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        items = store.list_traces(limit=limit, offset=offset)
        return {"count": len(items), "traces": items}

    @app.get("/api/traces/{trace_id}")
    def get_trace(trace_id: str) -> dict[str, Any]:
        events = store.get_trace_events(trace_id)
        if not events:
            raise HTTPException(status_code=404, detail=f"Trace '{trace_id}' not found")
        summary = store.get_trace_summary(trace_id)
        return {
            "trace_id": trace_id,
            "summary": summary.to_dict() if summary is not None else None,
            "events": [evt.to_dict() for evt in events],
        }

    @app.get("/api/heatmap")
    def failure_heatmap() -> dict[str, Any]:
        return store.get_failure_heatmap()

    @app.get("/api/otel/export")
    def export_otel(trace_id: str | None = Query(default=None)) -> dict[str, Any]:
        events = store.get_all_events(trace_id=trace_id)
        if trace_id is not None and not events:
            raise HTTPException(status_code=404, detail=f"Trace '{trace_id}' not found")
        return exporter.build_otlp_payload(events)

    @app.post("/api/ingest/events")
    def ingest_events(body: IngestEventsRequest) -> dict[str, Any]:
        parsed = [TraceEvent.from_dict(item) for item in body.events]
        inserted = store.ingest_events(parsed)
        return {"received": len(parsed), "inserted": inserted}

    @app.post("/api/demo/seed")
    def seed_demo(body: SeedDemoRequest) -> dict[str, Any]:
        tracer = JsonlTracer(keep_in_memory=True, agent_name="agentheal-demo")
        bench = AgentHealBench(seed=body.seed)
        selected_cats = body.categories or [
            "clean",
            "schema_violation",
            "wrong_tool",
            "bad_args",
            "timeout",
            "empty_result",
            "loop",
        ]
        per_cat = max(1, body.limit // max(1, len(selected_cats)))
        picked_tasks = []
        for cat in selected_cats:
            cat_tasks = [t for t in bench.tasks if t.category == cat][:per_cat]
            picked_tasks.extend(cat_tasks)
        picked_tasks = picked_tasks[: body.limit]
        subset_bench = AgentHealBench(tasks=picked_tasks, seed=body.seed)
        report = subset_bench.run(tracer=tracer)
        inserted = store.ingest_events(tracer.events)
        return {
            "tasks_run": report.metrics.total_tasks,
            "events_inserted": inserted,
            "recovery_rate": report.metrics.recovery_rate,
            "healed_success_rate": report.metrics.healed_success_rate,
        }

    resolved_static = Path(static_dir) if static_dir is not None else _default_static_dir()
    if resolved_static.exists() and (resolved_static / "index.html").exists():
        app.mount("/", StaticFiles(directory=str(resolved_static), html=True), name="dashboard-ui")

    return app
