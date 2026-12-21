# CLI & Observability Dashboard

## CLI Commands

- `agentheal run PROMPT [--adapter plain|openai|langgraph|gemini] [--fault ...] [--trace-file PATH] [--json]`
- `agentheal bench [--seed 42] [--category ...] [--limit N] [--json-out PATH] [--md-out PATH] [--trace-file PATH]`
- `agentheal replay TRACE_FILE [--trace-id ID] [--failures-only] [--json]`
- `agentheal serve [--host 127.0.0.1] [--port 8000] [--db agentheal.sqlite3] [--trace-file PATH] [--dry-run]`

## FastAPI Backend Endpoints

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/health` | `GET` | Service status, version, SQLite path, and trace counts |
| `/api/overview` | `GET` | Global KPIs and recovery policy invocation breakdown |
| `GET /api/metrics/policies` | Completed recovery count, success rate (0–1), and mean tokens per completed recovery, grouped by named policy. |
| `/api/traces` | `GET` | Paginated list of recorded traces with status badges |
| `/api/traces/{trace_id}` | `GET` | Trace summary and chronological event timeline |
| `/api/heatmap` | `GET` | Tool × `FailureType` density matrix with recovered/failed counts |
| `/api/otel/export` | `GET` | OpenTelemetry OTLP/JSON export for all traces or a specific `trace_id` |
| `/api/ingest/events` | `POST` | Ingest structured `TraceEvent` JSON batches into SQLite |
| `/api/demo/seed` | `POST` | Seed offline deterministic demo traces into SQLite |

## React/Vite Dark-Mode Frontend

Build the production frontend bundle locally:

```bash
cd dashboard
npm ci
npm run build
```

When `dashboard/dist/` exists, `agentheal serve` serves the SPA automatically at `http://127.0.0.1:8000`.
