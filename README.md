# AgentHeal

[![CI](https://github.com/NANIPRABHAS1302/agentheal/actions/workflows/ci.yml/badge.svg)](https://github.com/NANIPRABHAS1302/agentheal/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/downloads/)
[![Coverage](https://img.shields.io/badge/coverage-95.4%25-brightgreen.svg)](https://github.com/NANIPRABHAS1302/agentheal/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![mypy: strict](https://img.shields.io/badge/mypy-strict-blue.svg)](https://mypy-lang.org/)

**Self-healing reliability layer that traces, diagnoses, and recovers failures in tool-calling LLM agents — 100% offline, deterministic, and framework-agnostic.**

Tool-calling LLM agents fail silently in production: hallucinated tool names, typoed JSON keys, out-of-range arguments, transient API timeouts, empty search results, and infinite retry loops. **AgentHeal** intercepts every tool invocation, emits structured JSONL/OpenTelemetry traces, diagnoses failures deterministically across six failure classes, and applies a composable recovery cascade before escalating.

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

## Key Capabilities

- **Structured Observability**: Thread-safe JSONL tracer (`JsonlTracer`) with run/tool span context managers, SQLite trace storage (`SqliteTraceStore`), and W3C-compliant OpenTelemetry OTLP/JSON export (`OtelExporter`).
- **Six Deterministic Failure Detectors**: `WrongToolDetector`, `SchemaViolationDetector`, `BadArgsDetector`, `TimeoutDetector`, `EmptyResultDetector`, and `LoopDetector` running in a prioritized `DetectorSuite`.
- **Five Composable Recovery Policies**: `RepairArgs`, `RetryBackoff`, `FallbackTool`, `Replan`, and `Escalate` wired via `RecoveryEngine` or a one-line `@heal` decorator.
- **Framework Adapters**: Drop-in offline-testable adapters for plain Python functions (`PlainFunctionAdapter`), OpenAI Chat Completions (`OpenAIAdapter`), LangGraph (`LangGraphAdapter` & `HealedToolNode`), and Google Gemini (`GeminiAdapter`).
- **AgentHeal-Bench**: 132 deterministic offline tasks (`12` clean control + `120` fault-injected across all 6 failure types) with exact token/cost accounting and JSON/Markdown exporters.
- **Typer CLI & Dark-Mode Dashboard**: `agentheal run | bench | replay | serve` with Rich terminal tables and a FastAPI + React/Vite trace timeline and failure heatmap UI.

## Quickstart

### Installation

```bash
git clone https://github.com/NANIPRABHAS1302/agentheal.git
cd agentheal
python -m venv .venv
pip install -e ".[dev]"
```

### Self-Heal Any Tool with `@heal`

```python
from typing import Literal
from agentheal import Escalate, FallbackTool, JsonlTracer, RepairArgs, RetryBackoff, heal

tracer = JsonlTracer("traces/demo.jsonl", agent_name="docs-agent")

def backup_search(query: str, limit: int = 5, category: Literal["api", "guide"] = "guide") -> dict[str, object]:
    return {"source": "cache", "results": [f"cached:{category}:{query}"] * limit}

@heal(
    policies=[
        RepairArgs(),
        RetryBackoff(max_retries=2, base_delay_seconds=0.05),
        FallbackTool(),
        Escalate(),
    ],
    tracer=tracer,
    fallbacks=[backup_search],
)
def search_docs(query: str, limit: int = 5, category: Literal["api", "guide"] = "guide") -> dict[str, object]:
    return {"source": "primary", "results": [f"{category}:{query}"] * limit}

result = search_docs(qurey="oauth2", limit="3", category="API", extra_noise=True)
print(result)
```

### CLI Workflow (100% Offline, No API Keys Required)

```bash
agentheal run "search documentation for oauth" --adapter openai --fault wrong_tool --trace-file run.jsonl
agentheal replay run.jsonl
agentheal bench --seed 42 --json-out bench.json --md-out bench.md
agentheal bench --limit 10 --csv-out tasks.csv
agentheal serve --host 127.0.0.1 --port 8000 --trace-file run.jsonl
```

### Docker Quickstart

```bash
docker compose up --build
```

Open `http://127.0.0.1:8000` and click **Seed Offline Demo Traces** to populate the dark-mode failure heatmap and span timeline immediately.

## AgentHeal-Bench v1 Results

All numbers below were generated directly by running `agentheal bench --seed 42` offline (`132` tasks: `12` clean control tasks + `20` fault-injected tasks per each of the `6` failure types, including `12` intentionally unrecoverable edge cases to test honest escalation).

### Overall Comparison

| Metric | Baseline | AgentHeal | Delta |
| :--- | ---: | ---: | ---: |
| Task Success Rate | 9.09% (12/132) | 90.91% (120/132) | +81.82% |
| Fault Recovery Rate | 0.00% (0/120) | 90.00% (108/120) | +90.00% |
| Escalated Tasks | - | 12 | - |
| Total Tokens | 26596 | 28724 | +2128 |
| Extra Tokens / Recovery | - | 19.70 | - |
| Total Cost (USD) | $0.080848 | $0.087232 | +$0.006384 |
| Extra Cost / Recovery (USD) | - | $0.000059 | - |
| Mean Latency (ms) | 0.003 | 0.335 | +0.332 |

### Breakdown by Failure Category

| Category | Tasks | Baseline Pass | AgentHeal Pass | Recovery Rate | Escalated | Avg Extra Tokens | Avg Extra Cost (USD) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `clean` | 12 | 100.00% (12/12) | 100.00% (12/12) | N/A | 0 | 0.00 | $0.000000 |
| `schema_violation` | 20 | 0.00% (0/20) | 90.00% (18/20) | 90.00% | 2 | 10.80 | $0.000032 |
| `wrong_tool` | 20 | 0.00% (0/20) | 90.00% (18/20) | 90.00% | 2 | 19.20 | $0.000058 |
| `bad_args` | 20 | 0.00% (0/20) | 90.00% (18/20) | 90.00% | 2 | 10.80 | $0.000032 |
| `timeout` | 20 | 0.00% (0/20) | 90.00% (18/20) | 90.00% | 2 | 6.40 | $0.000019 |
| `empty_result` | 20 | 0.00% (0/20) | 90.00% (18/20) | 90.00% | 2 | 16.00 | $0.000048 |
| `loop` | 20 | 0.00% (0/20) | 90.00% (18/20) | 90.00% | 2 | 43.20 | $0.000130 |

### Recovery Policy Invocations

| Policy | Invocations |
| :--- | ---: |
| `RetryBackoff` | 69 |
| `RepairArgs` | 36 |
| `FallbackTool` | 34 |
| `Replan` | 24 |
| `Escalate` | 12 |

## Framework Adapters

| Adapter | Target Ecosystem | Offline Mock Included | Key Entry Point |
| :--- | :--- | :--- | :--- |
| `PlainFunctionAdapter` | Any Python callable | Built-in | `adapter.wrap(fn)` / `adapter.invoke(...)` |
| `OpenAIAdapter` | OpenAI Chat Completions SDK & REST | `MockOpenAIClient` | `adapter.run_agent_loop(...)` |
| `LangGraphAdapter` | LangGraph `StateGraph` & `ToolNode` | `MockLangGraphAgent` | `adapter.as_tool_node()` / `adapter.run_graph(...)` |
| `GeminiAdapter` | Google Gemini `google-genai` & REST | `MockGeminiClient` | `adapter.run_agent_loop(...)` |

## Documentation & Community

- [Documentation Site](docs/index.md) — Architecture, detectors, recovery policies, adapters, benchmark methodology, and dashboard guide.
- [Contributing Guide](CONTRIBUTING.md) — Local development setup, Conventional Commits, and quality gates.
- [Good First Issues](docs/community/good-first-issues.md) — 10 scoped starter issues ready for contributors.
- [Changelog](CHANGELOG.md) — Release history.
- [Security Policy](SECURITY.md) — Vulnerability disclosure process.
- [Code of Conduct](CODE_OF_CONDUCT.md) — Community standards.
- [Citation](CITATION.cff) — Academic citation metadata.

## License

Released under the [MIT License](LICENSE).
