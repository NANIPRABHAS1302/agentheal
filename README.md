# AgentHeal

**Framework-agnostic, 100% offline self-healing reliability middleware for tool-calling LLM agents — tracing, diagnosing, and recovering 6 runtime failure classes with 90.0% fault recovery and 95.4% test coverage.**

[![CI](https://github.com/NANIPRABHAS1302/agentheal/actions/workflows/ci.yml/badge.svg)](https://github.com/NANIPRABHAS1302/agentheal/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/NANIPRABHAS1302/agentheal?color=E11D48&label=release)](https://github.com/NANIPRABHAS1302/agentheal/releases/tag/v1.0.0)
[![Coverage](https://img.shields.io/badge/coverage-95.4%25-16A34A.svg)](https://github.com/NANIPRABHAS1302/agentheal/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-3776AB.svg)](pyproject.toml)
[![mypy: strict](https://img.shields.io/badge/mypy-strict-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Live Dashboard Preview

*Headless Playwright capture of the `agentheal serve` FastAPI + React/Vite dark-mode trace timeline and failure heatmap after seeding offline demo traces.*

![AgentHeal Dark-Mode Trace Timeline and Failure Heatmap](docs/media/dashboard-preview.png)

---

## Architecture

```mermaid
flowchart LR
    Agent["LLM Agent / Framework Adapter<br/>(Plain, OpenAI, LangGraph, Gemini)"] --> Engine["RecoveryEngine & @heal"]
    Engine --> Tracer["JsonlTracer"]
    Engine --> Detectors["DetectorSuite<br/>schema_violation | wrong_tool | bad_args<br/>timeout | empty_result | loop"]
    Detectors -->|Healthy| Output["Validated Tool Result"]
    Detectors -->|FailureDetection| Cascade["Recovery Cascade<br/>RepairArgs -> RetryBackoff -> FallbackTool -> Replan -> Escalate"]
    Cascade -->|Retry / Switch / Replan| Engine
    Cascade -->|Exhausted| Escalation["EscalationError / Degraded Fallback"]
    Tracer --> SQLite["SqliteTraceStore & FastAPI"]
    SQLite --> UI["React/Vite Dark-Mode Dashboard<br/>Timeline & Failure Heatmap"]
    SQLite --> OTel["OtelExporter (OTLP/JSON)"]
```

---

## Results &amp; Benchmarks (`AgentHeal-Bench v1`, `seed = 42`)

Measured offline via `agentheal bench --seed 42` (`132` tasks: `12` clean controls + `120` fault-injected tasks across all `6` failure classes, including `12` intentionally unrecoverable tasks testing honest escalation) and `pytest -v --cov=agentheal` (**`49 passed`**, **`95.4%` coverage**, `ruff` + strict `mypy` clean).

### Overall Benchmark Comparison

| Metric | Baseline | **AgentHeal** | Delta |
| :--- | ---: | ---: | ---: |
| **Task Success Rate** | `9.09%` (`12/132`) | **`90.91%`** (`120/132`) | **`+81.82 pp`** |
| **Fault Recovery Rate** | `0.00%` (`0/120`) | **`90.00%`** (`108/120`) | **`+90.00 pp`** |
| **Honest Escalations** | `—` | **`12`** (`100%` of unrecoverable) | `—` |
| **Total Tokens / Extra per Recovery** | `26,596` | `28,724` (**`19.70`** / recovery) | `+2,128` |
| **Total Cost / Extra per Recovery (USD)** | `$0.080848` | `$0.087232` (**`$0.000059`** / recovery) | `+$0.006384` |
| **Mean Latency (ms)** | `0.003` | **`0.335`** | `+0.332 ms` |

<details>
<summary><strong>Per-Failure-Class Breakdown &amp; Recovery Policy Invocations</strong></summary>

<br />

| Failure Category | Tasks | Baseline Pass | AgentHeal Pass | Recovery Rate | Escalated | Avg Extra Tokens |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `clean` | `12` | `100.00%` (`12/12`) | `100.00%` (`12/12`) | N/A | `0` | `0.00` |
| `schema_violation` | `20` | `0.00%` (`0/20`) | `90.00%` (`18/20`) | `90.00%` | `2` | `10.80` |
| `wrong_tool` | `20` | `0.00%` (`0/20`) | `90.00%` (`18/20`) | `90.00%` | `2` | `19.20` |
| `bad_args` | `20` | `0.00%` (`0/20`) | `90.00%` (`18/20`) | `90.00%` | `2` | `10.80` |
| `timeout` | `20` | `0.00%` (`0/20`) | `90.00%` (`18/20`) | `90.00%` | `2` | `6.40` |
| `empty_result` | `20` | `0.00%` (`0/20`) | `90.00%` (`18/20`) | `90.00%` | `2` | `16.00` |
| `loop` | `20` | `0.00%` (`0/20`) | `90.00%` (`18/20`) | `90.00%` | `2` | `43.20` |

Policy invocations across the 132-task benchmark: `RetryBackoff` (`69`), `RepairArgs` (`36`), `FallbackTool` (`34`), `Replan` (`24`), `Escalate` (`12`).

</details>

---

## Quick Start (3 Commands)

```bash
# 1. Create virtual environment & install AgentHeal with dev tooling (100% offline, no API keys needed)
python -m venv .venv && .venv/bin/pip install -e ".[dev]"  # Windows: .venv\Scripts\pip install -e ".[dev]"

# 2. Run the 132-task AgentHeal-Bench v1 evaluation & full quality/coverage suite
agentheal bench --seed 42 --json-out bench.json --md-out bench.md && pytest -v --cov=agentheal

# 3. Start the FastAPI + React/Vite dark-mode trace dashboard (or docker compose up --build)
agentheal serve --host 127.0.0.1 --port 8000
```

Open **`http://127.0.0.1:8000`** and click **Seed Offline Demo Traces** to inspect spans and the failure heatmap.

---

To export one row per task for a spreadsheet, run `agentheal bench --limit 10 --csv-out tasks.csv`. Omit `--limit 10` for the full benchmark.

## Design Decisions &amp; Trade-offs

- **Deterministic Rule-First Detectors Over LLM-as-a-Judge Recovery:** Running prioritized deterministic detectors (`WrongTool`, `SchemaViolation`, `BadArgs`, `Timeout`, `EmptyResult`, `Loop`) before invoking an LLM keeps mean recovery overhead at **`0.335 ms`** and **`19.70`** extra tokens per recovery. *Trade-off:* Purely semantic tool errors that conform to valid schemas require downstream verification or explicit escalation.
- **Composable Decorator (`@heal`) + Framework Adapters (`Plain`, `OpenAI`, `LangGraph`, `Gemini`):** Allows single-line adoption on existing Python functions or LangGraph `ToolNode`s without locking teams into a custom agent runtime. *Trade-off:* Adapter shims must track upstream SDK signature changes across providers.
- **Append-Only JSONL + SQLite + W3C OTLP/JSON Export:** Thread-safe JSONL logs support zero-dependency local replay (`agentheal replay`), SQLite backs the FastAPI dashboard, and `OtelExporter` integrates with Jaeger/Grafana/Datadog. *Trade-off:* SQLite is optimized for local/single-node observability rather than high-throughput multi-region clusters.
- **Strict Typing (`mypy --strict`) + 85% CI Coverage Floor (`95.4%` Actual):** Enforcing strict static types across `src` and `tests` across Python 3.10–3.12 catches policy-cascade state bugs at lint time. *Trade-off:* Slightly higher verbosity when authoring new custom adapters.

---

## Limitations &amp; Future Work

- **Syntactic vs. Semantic Fault Boundary:** `RepairArgs` repairs fuzzy parameter typos, type coercions, and extra noise keys deterministically; semantically wrong queries (valid schema, wrong entity) are outside tool-layer repair and should pair with claim verification (see `TraceRecover`).
- **Offline Mock Benchmark Baseline:** `AgentHeal-Bench v1` isolates deterministic tool-layer reliability without network jitter; real production latency depends on upstream LLM and tool SLAs.
- **Roadmap:** Add async-first `@aheal` middleware for streaming tool calls, native MCP (Model Context Protocol) tool-server adapter, and live OpenTelemetry gRPC collector exporter.

---

## Documentation &amp; License

- **Model Card:** [docs/MODEL_CARD.md](docs/MODEL_CARD.md) · **Docs Source:** [docs/index.md](docs/index.md)
- **Community &amp; Governance:** [CONTRIBUTING.md](CONTRIBUTING.md) · [CHANGELOG.md](CHANGELOG.md) · [SECURITY.md](SECURITY.md) · [CITATION.cff](CITATION.cff)
- **License:** Released under the [MIT License](LICENSE).
