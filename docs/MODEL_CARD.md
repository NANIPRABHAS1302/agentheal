# Model Card: AgentHeal Deterministic Reliability Engine & AgentHeal-Bench v1

## 1. System Details
- **System:** `agentheal` (`v1.0.0`) — Framework-agnostic, 100% offline self-healing middleware (`@heal` + `RecoveryEngine`) for tool-calling LLM agents.
- **Architecture:** Six prioritized deterministic failure detectors (`WrongToolDetector`, `SchemaViolationDetector`, `BadArgsDetector`, `TimeoutDetector`, `EmptyResultDetector`, `LoopDetector`) paired with a five-stage composable recovery cascade (`RepairArgs → RetryBackoff → FallbackTool → Replan → Escalate`) and JSONL/SQLite/OpenTelemetry OTLP tracing.
- **Owner:** Pyadhindi Lakshmi Narasimha Reddy (`NANIPRABHAS1302`)
- **License:** MIT

## 2. Intended Use & Out-of-Scope Uses
- **Intended Use:** Wrapping tool-calling Python agents (plain callables, OpenAI Chat Completions, LangGraph `ToolNode`, Google Gemini) to intercept runtime tool faults, repair malformed calls deterministically, and surface structured escalation telemetry.
- **Out-of-Scope Uses:** Semantic fact-checking of unconstrained free-form LLM prose (see `TraceRecover` for NLI claim verification) or bypassing tool authorization policies (see `mcp-dev-orchestrator` / `aegis-mcp`).

## 3. Evaluation Benchmark (`AgentHeal-Bench v1`, `seed = 42`)
- **Suite Size:** `132` deterministic offline tasks — `12` clean control tasks + `120` fault-injected tasks (`20` per each of the `6` failure classes, including `12` intentionally unrecoverable edge cases verifying honest escalation).

## 4. Verified Results
Source: `agentheal bench --seed 42` and `pytest -v --cov=agentheal` (`49 passed`, `95.4%` coverage, `ruff` + strict `mypy` clean).

| Metric | Baseline | AgentHeal | Delta |
| :--- | ---: | ---: | ---: |
| Task Success Rate | `9.09%` (`12/132`) | **`90.91%`** (`120/132`) | **`+81.82 pp`** |
| Fault Recovery Rate | `0.00%` (`0/120`) | **`90.00%`** (`108/120`) | **`+90.00 pp`** |
| Clean Control Pass Rate | `100.00%` (`12/12`) | **`100.00%`** (`12/12`) | `0.00 pp` |
| Honest Escalations | — | `12` (`100%` of unrecoverable cases) | — |
| Extra Tokens / Recovery | — | `19.70` | `+$0.000059` / recovery |
| Mean Latency (ms) | `0.003` | `0.335` | `+0.332 ms` |

## 5. Limitations
- **Deterministic Argument Repair Scope:** Fuzzy key matching and type coercion repair syntactic/schema mismatches; semantic intent mismatches (valid schema, wrong entity) require downstream verification or human escalation.
- **Offline Mock Benchmark:** `AgentHeal-Bench v1` isolates deterministic tool-layer reliability without network jitter; live hosted LLM latency/cost will scale with upstream provider SLA.
