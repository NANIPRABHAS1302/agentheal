from __future__ import annotations

import contextlib
import json
import sqlite3
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentheal.core.tracer import JsonlTracer, TraceEvent
from agentheal.core.types import EventKind, FailureType, TraceSummary


@dataclass(frozen=True)
class PolicyMetrics:
    policy_name: str
    completed_recoveries: int
    recovery_success_rate: float
    average_tokens: float


class SqliteTraceStore:
    def __init__(self, db_path: Path | str = "agentheal.sqlite3") -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @property
    def db_path(self) -> Path:
        return self._db_path

    @contextlib.contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self._db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS events (
                    event_id TEXT PRIMARY KEY,
                    trace_id TEXT NOT NULL,
                    span_id TEXT NOT NULL,
                    parent_span_id TEXT,
                    kind TEXT NOT NULL,
                    timestamp REAL NOT NULL,
                    iso_timestamp TEXT NOT NULL,
                    agent_name TEXT NOT NULL,
                    tool_name TEXT,
                    duration_ms REAL,
                    tokens_used INTEGER NOT NULL DEFAULT 0,
                    failure_type TEXT,
                    payload_json TEXT NOT NULL,
                    metadata_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_events_trace_ts ON events(trace_id, timestamp)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_events_tool_failure "
                "ON events(tool_name, failure_type)"
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_events_kind ON events(kind)")
            conn.commit()

    def clear(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM events")
            conn.commit()

    def ingest_event(self, event: TraceEvent) -> bool:
        return self.ingest_events([event]) > 0

    def ingest_events(self, events: Sequence[TraceEvent]) -> int:
        if not events:
            return 0
        rows = [
            (
                evt.event_id,
                evt.trace_id,
                evt.span_id,
                evt.parent_span_id,
                evt.kind.value,
                evt.timestamp,
                evt.iso_timestamp,
                evt.agent_name,
                evt.tool_name,
                evt.duration_ms,
                evt.tokens_used,
                evt.failure_type.value if evt.failure_type is not None else None,
                json.dumps(evt.to_dict()["payload"], sort_keys=True),
                json.dumps(evt.to_dict()["metadata"], sort_keys=True),
            )
            for evt in events
        ]
        with self._connect() as conn:
            before = conn.total_changes
            conn.executemany(
                """
                INSERT OR IGNORE INTO events (
                    event_id, trace_id, span_id, parent_span_id, kind, timestamp,
                    iso_timestamp, agent_name, tool_name, duration_ms, tokens_used,
                    failure_type, payload_json, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            conn.commit()
            return conn.total_changes - before

    def ingest_jsonl(self, path: Path | str) -> int:
        loaded = JsonlTracer.load_jsonl(path)
        return self.ingest_events(loaded)

    @staticmethod
    def _row_to_event(row: sqlite3.Row) -> TraceEvent:
        payload_raw: Any = json.loads(str(row["payload_json"]))
        meta_raw: Any = json.loads(str(row["metadata_json"]))
        payload_dict: dict[str, Any] = dict(payload_raw) if isinstance(payload_raw, Mapping) else {}
        meta_dict: dict[str, Any] = dict(meta_raw) if isinstance(meta_raw, Mapping) else {}
        raw_failure = row["failure_type"]
        return TraceEvent(
            event_id=str(row["event_id"]),
            trace_id=str(row["trace_id"]),
            span_id=str(row["span_id"]),
            parent_span_id=(
                str(row["parent_span_id"]) if row["parent_span_id"] is not None else None
            ),
            kind=EventKind(str(row["kind"])),
            timestamp=float(row["timestamp"]),
            iso_timestamp=str(row["iso_timestamp"]),
            agent_name=str(row["agent_name"]),
            tool_name=str(row["tool_name"]) if row["tool_name"] is not None else None,
            duration_ms=(float(row["duration_ms"]) if row["duration_ms"] is not None else None),
            tokens_used=int(row["tokens_used"]),
            failure_type=FailureType(str(raw_failure)) if raw_failure is not None else None,
            payload=payload_dict,
            metadata=meta_dict,
        )

    def get_all_events(self, *, trace_id: str | None = None) -> list[TraceEvent]:
        with self._connect() as conn:
            if trace_id is not None:
                cursor = conn.execute(
                    "SELECT * FROM events WHERE trace_id = ? ORDER BY timestamp ASC, rowid ASC",
                    (trace_id,),
                )
            else:
                cursor = conn.execute("SELECT * FROM events ORDER BY timestamp ASC, rowid ASC")
            return [self._row_to_event(row) for row in cursor.fetchall()]

    def get_trace_events(self, trace_id: str) -> list[TraceEvent]:
        return self.get_all_events(trace_id=trace_id)

    def get_trace_summary(self, trace_id: str) -> TraceSummary | None:
        events = self.get_trace_events(trace_id)
        if not events:
            return None
        tracer = JsonlTracer(keep_in_memory=True)
        for evt in events:
            tracer._events.append(evt)
        return tracer.summarize(trace_id=trace_id)

    def list_traces(self, *, limit: int = 50, offset: int = 0) -> list[dict[str, Any]]:
        with self._connect() as conn:
            cursor = conn.execute(
                """
                SELECT
                    trace_id,
                    MIN(agent_name) AS agent_name,
                    MIN(timestamp) AS started_ts,
                    MIN(iso_timestamp) AS started_at,
                    COUNT(*) AS event_count,
                    SUM(CASE WHEN kind = 'tool_call' THEN 1 ELSE 0 END) AS tool_calls,
                    SUM(CASE WHEN kind = 'failure_detected' THEN 1 ELSE 0 END) AS failure_count,
                    SUM(
                        CASE WHEN kind = 'recovery_attempt' THEN 1 ELSE 0 END
                    ) AS recoveries_attempted,
                    SUM(
                        CASE WHEN kind = 'recovery_succeeded' THEN 1 ELSE 0 END
                    ) AS recoveries_succeeded,
                    SUM(
                        CASE WHEN kind = 'recovery_failed' THEN 1 ELSE 0 END
                    ) AS recoveries_failed,
                    SUM(tokens_used) AS total_tokens,
                    COALESCE(
                        MAX(CASE WHEN kind = 'run_end' THEN duration_ms END),
                        SUM(
                            CASE WHEN kind = 'tool_result'
                            THEN COALESCE(duration_ms, 0.0) ELSE 0.0 END
                        ),
                        0.0
                    ) AS total_duration_ms
                FROM events
                GROUP BY trace_id
                ORDER BY started_ts DESC
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            )
            traces: list[dict[str, Any]] = []
            for row in cursor.fetchall():
                failures = int(row["failure_count"] or 0)
                rec_ok = int(row["recoveries_succeeded"] or 0)
                rec_fail = int(row["recoveries_failed"] or 0)
                if failures == 0:
                    status = "ok"
                elif (rec_ok > 0 and rec_ok >= failures) or rec_ok > 0:
                    status = "healed"
                elif rec_fail > 0:
                    status = "escalated"
                else:
                    status = "failed"
                traces.append(
                    {
                        "trace_id": str(row["trace_id"]),
                        "agent_name": str(row["agent_name"]),
                        "started_at": str(row["started_at"]),
                        "event_count": int(row["event_count"]),
                        "tool_calls": int(row["tool_calls"] or 0),
                        "failure_count": failures,
                        "recoveries_attempted": int(row["recoveries_attempted"] or 0),
                        "recoveries_succeeded": rec_ok,
                        "recoveries_failed": rec_fail,
                        "total_tokens": int(row["total_tokens"] or 0),
                        "total_duration_ms": round(float(row["total_duration_ms"] or 0.0), 4),
                        "status": status,
                    }
                )
            return traces

    def get_failure_heatmap(self) -> dict[str, Any]:
        failure_types = [item.value for item in FailureType]
        counts: dict[tuple[str, str], dict[str, int]] = {}
        tools_seen: set[str] = set()
        totals_by_failure: dict[str, int] = dict.fromkeys(failure_types, 0)
        totals_by_tool: dict[str, int] = {}

        with self._connect() as conn:
            cursor = conn.execute(
                """
                SELECT tool_name, failure_type, kind
                FROM events
                WHERE failure_type IS NOT NULL
                  AND kind IN ('failure_detected', 'recovery_succeeded', 'recovery_failed')
                """
            )
            for row in cursor.fetchall():
                tool_name = str(row["tool_name"] or "unknown")
                ft = str(row["failure_type"])
                kind = str(row["kind"])
                tools_seen.add(tool_name)
                bucket = counts.setdefault(
                    (tool_name, ft),
                    {"count": 0, "recovered": 0, "failed": 0},
                )
                if kind == EventKind.FAILURE_DETECTED.value:
                    bucket["count"] += 1
                    totals_by_failure[ft] = totals_by_failure.get(ft, 0) + 1
                    totals_by_tool[tool_name] = totals_by_tool.get(tool_name, 0) + 1
                elif kind == EventKind.RECOVERY_SUCCEEDED.value:
                    bucket["recovered"] += 1
                elif kind == EventKind.RECOVERY_FAILED.value:
                    bucket["failed"] += 1

        sorted_tools = sorted(tools_seen)
        cells: list[dict[str, Any]] = []
        max_cell_count = 0
        for tool_name in sorted_tools:
            for ft in failure_types:
                bucket = counts.get((tool_name, ft), {"count": 0, "recovered": 0, "failed": 0})
                if bucket["count"] > max_cell_count:
                    max_cell_count = bucket["count"]
                cells.append(
                    {
                        "tool_name": tool_name,
                        "failure_type": ft,
                        "count": bucket["count"],
                        "recovered": bucket["recovered"],
                        "failed": bucket["failed"],
                    }
                )

        return {
            "failure_types": failure_types,
            "tools": sorted_tools,
            "cells": cells,
            "totals_by_failure": totals_by_failure,
            "totals_by_tool": totals_by_tool,
            "max_cell_count": max_cell_count,
        }

    def get_policy_metrics(self) -> list[PolicyMetrics]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                WITH recoveries AS (
                    SELECT json_extract(payload_json, '$.policy_name') AS policy_name,
                           kind, tokens_used
                    FROM events
                    WHERE kind IN ('recovery_succeeded', 'recovery_failed')
                      AND json_type(payload_json, '$.policy_name') = 'text'
                )
                SELECT policy_name,
                       COUNT(*) AS completed_recoveries,
                       AVG(CASE WHEN kind = 'recovery_succeeded' THEN 1.0 ELSE 0.0 END)
                           AS recovery_success_rate,
                       AVG(tokens_used) AS average_tokens
                FROM recoveries
                WHERE trim(policy_name) <> ''
                GROUP BY policy_name
                ORDER BY policy_name
                """
            ).fetchall()
        return [
            PolicyMetrics(
                policy_name=str(row["policy_name"]),
                completed_recoveries=int(row["completed_recoveries"]),
                recovery_success_rate=float(row["recovery_success_rate"]),
                average_tokens=float(row["average_tokens"]),
            )
            for row in rows
        ]

    def get_overview_stats(self) -> dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(DISTINCT trace_id) AS total_traces,
                    COUNT(*) AS total_events,
                    SUM(CASE WHEN kind = 'tool_call' THEN 1 ELSE 0 END) AS total_tool_calls,
                    SUM(CASE WHEN kind = 'failure_detected' THEN 1 ELSE 0 END) AS total_failures,
                    SUM(
                        CASE WHEN kind = 'recovery_attempt' THEN 1 ELSE 0 END
                    ) AS recoveries_attempted,
                    SUM(
                        CASE WHEN kind = 'recovery_succeeded' THEN 1 ELSE 0 END
                    ) AS recoveries_succeeded,
                    SUM(
                        CASE WHEN kind = 'recovery_failed' THEN 1 ELSE 0 END
                    ) AS recoveries_failed,
                    SUM(tokens_used) AS total_tokens
                FROM events
                """
            ).fetchone()

            policy_rows = conn.execute(
                "SELECT payload_json FROM events WHERE kind = 'recovery_attempt'"
            ).fetchall()

        policy_counts: dict[str, int] = {}
        for p_row in policy_rows:
            parsed: Any = json.loads(str(p_row["payload_json"]))
            if isinstance(parsed, Mapping):
                pol = str(parsed.get("policy_name", "unknown"))
                policy_counts[pol] = policy_counts.get(pol, 0) + 1

        total_failures = int(row["total_failures"] or 0) if row is not None else 0
        rec_succeeded = int(row["recoveries_succeeded"] or 0) if row is not None else 0
        rec_rate = round(rec_succeeded / total_failures, 4) if total_failures > 0 else 0.0
        return {
            "total_traces": int(row["total_traces"] or 0) if row is not None else 0,
            "total_events": int(row["total_events"] or 0) if row is not None else 0,
            "total_tool_calls": int(row["total_tool_calls"] or 0) if row is not None else 0,
            "total_failures": total_failures,
            "recoveries_attempted": (
                int(row["recoveries_attempted"] or 0) if row is not None else 0
            ),
            "recoveries_succeeded": rec_succeeded,
            "recoveries_failed": int(row["recoveries_failed"] or 0) if row is not None else 0,
            "recovery_rate": min(1.0, rec_rate),
            "total_tokens": int(row["total_tokens"] or 0) if row is not None else 0,
            "policy_invocations": dict(
                sorted(policy_counts.items(), key=lambda pair: (-pair[1], pair[0]))
            ),
        }
