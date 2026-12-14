# Good First Issues

Below are 10 self-contained, ready-to-open starter issues designed for first-time contributors to **AgentHeal**. Every issue runs 100% offline with zero API keys required.

## 1. Add `async` Tool Support to `@heal` and `RecoveryEngine`

- **Labels**: `good first issue`, `enhancement`, `recovery`
- **Target Files**: `src/agentheal/recovery/engine.py`, `src/agentheal/recovery/decorator.py`, `tests/test_recovery_engine_and_heal.py`
- **Scope**: Add `execute_async()` on `RecoveryEngine` and detect coroutine functions via `inspect.iscoroutinefunction` inside `@heal` so async tools heal seamlessly using `asyncio.sleep` for `RetryBackoff`.
- **Acceptance Criteria**: Async `@heal` recovers `schema_violation`, `timeout`, and `empty_result` deterministically under `pytest-asyncio` with full `mypy --strict` typing.

## 2. Add ISO-8601 `date-time` and `ipv4` Format Validators to `schema.py`

- **Labels**: `good first issue`, `enhancement`, `core`
- **Target Files**: `src/agentheal/core/schema.py`, `tests/test_types_and_schema.py`
- **Scope**: Extend `_is_valid_format` in `src/agentheal/core/schema.py` using stdlib `datetime.datetime.fromisoformat` and `ipaddress.IPv4Address` to support `"date-time"` and `"ipv4"` JSON Schema formats.
- **Acceptance Criteria**: Invalid timestamps and IPv4 strings trigger `BadArgsDetector` (`reason == "invalid_format"`); valid values pass cleanly.

## 3. Add Fuzzy Date Normalization in `RepairArgs`

- **Labels**: `good first issue`, `enhancement`, `recovery`
- **Target Files**: `src/agentheal/recovery/policies.py`, `tests/test_recovery_policies.py`
- **Scope**: When a string property declares `"format": "date"` and receives `MM/DD/YYYY` or `YYYY/MM/DD`, normalize deterministically to ISO `YYYY-MM-DD` inside `RepairArgs._repair_field_value`.
- **Acceptance Criteria**: `RepairArgs` converts slash-delimited valid dates to `YYYY-MM-DD`, skips impossible calendar dates like `02/30/2026`, and passes all existing tests.

## 4. Add CSV Export Format to `agentheal.bench.exporter` and `agentheal bench`

- **Labels**: `good first issue`, `enhancement`, `bench`
- **Target Files**: `src/agentheal/bench/exporter.py`, `src/agentheal/cli/main.py`, `tests/test_bench.py`, `tests/test_cli.py`
- **Scope**: Add `export_csv(report, path)` using stdlib `csv.DictWriter` for per-task outcomes and wire `--csv-out` into `agentheal bench`.
- **Acceptance Criteria**: `agentheal bench --limit 10 --csv-out out.csv` writes a valid 10-row CSV with header matching `TaskOutcome` fields.

## 5. Add Anthropic Messages Tool-Use Adapter (`AnthropicAdapter`)

- **Labels**: `good first issue`, `help wanted`, `adapters`
- **Target Files**: `src/agentheal/adapters/anthropic.py`, `src/agentheal/adapters/__init__.py`, `tests/test_adapters.py`
- **Scope**: Implement `AnthropicAdapter` and offline `MockAnthropicClient` supporting `tool_use` content blocks, `input_schema` tool declarations, and `tool_result` user message formatting.
- **Acceptance Criteria**: Offline multi-turn loop test heals a faulty tool call and returns the final assistant text without requiring the `anthropic` package.

## 6. Add `agentheal otel-export` CLI Subcommand

- **Labels**: `good first issue`, `enhancement`, `cli`
- **Target Files**: `src/agentheal/cli/main.py`, `tests/test_cli.py`
- **Scope**: Add a CLI command that reads a JSONL trace file via `JsonlTracer.load_jsonl` and exports an OTLP/JSON document via `OtelExporter.write_otlp_json`.
- **Acceptance Criteria**: `agentheal otel-export run.jsonl --out otel.json` writes valid OTLP JSON and exits `1` gracefully if the input file does not exist.

## 7. Add Click-to-Filter by Tool and Failure Type in the Dashboard Failure Heatmap

- **Labels**: `good first issue`, `dashboard`, `frontend`
- **Target Files**: `dashboard/src/components/FailureHeatmap.tsx`, `dashboard/src/App.tsx`, `dashboard/src/styles.css`
- **Scope**: Clicking a non-zero heatmap cell filters the left-hand trace list to traces containing that `(tool_name, failure_type)` pair, with a clear filter badge to reset.
- **Acceptance Criteria**: `npm run build` (`tsc --noEmit && vite build`) passes with zero errors and dark-mode styling stays consistent.

## 8. Add Trace Search & Status Filter Bar to the Dashboard Sidebar

- **Labels**: `good first issue`, `dashboard`, `frontend`
- **Target Files**: `dashboard/src/App.tsx`, `dashboard/src/styles.css`
- **Scope**: Add a client-side search input (`agent_name` / `trace_id`) and status pill filter (`all`, `ok`, `healed`, `escalated`) above the trace list in `App.tsx`.
- **Acceptance Criteria**: Filtering updates the sidebar live without extra network calls and compiles strictly under TypeScript.

## 9. Add Per-Trace Cost Summary Endpoint to `SqliteTraceStore` and FastAPI

- **Labels**: `good first issue`, `enhancement`, `dashboard`
- **Target Files**: `src/agentheal/dashboard/store.py`, `src/agentheal/dashboard/app.py`, `tests/test_dashboard_and_otel.py`
- **Scope**: Expose `GET /api/metrics/policies` returning recovery success rate and average tokens grouped by policy name directly from SQLite.
- **Acceptance Criteria**: Verified via `fastapi.testclient.TestClient` with empty DB and seeded demo traces.

## 10. Expand `AgentHeal-Bench` with 20 Multi-Step Chained Tool Tasks

- **Labels**: `good first issue`, `help wanted`, `bench`
- **Target Files**: `src/agentheal/bench/suite.py`, `tests/test_bench.py`
- **Scope**: Add an optional `build_multistep_tasks()` task generator testing two-step pipelines (e.g., `lookup_customer` -> `query_orders`) where a fault in step 1 must heal before step 2 executes.
- **Acceptance Criteria**: All new tasks are 100% deterministic with `seed=42`, verified via unit tests, and keep total coverage above 85%.
