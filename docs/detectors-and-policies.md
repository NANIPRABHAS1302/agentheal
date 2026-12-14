# Detectors & Recovery Policies

## Failure Detectors

All detectors implement `FailureDetector.detect(record, history, registry) -> FailureDetection | None` and run deterministically with zero external dependencies.

| Priority | Detector | `FailureType` | What It Detects |
| ---: | :--- | :--- | :--- |
| 1 | `WrongToolDetector` | `wrong_tool` | Unregistered tool names (with fuzzy ranked suggestions), explicit `expected_tool` mismatch, or intent-to-capability mismatch |
| 2 | `SchemaViolationDetector` | `schema_violation` | Missing required fields, unexpected properties, JSON/Python type mismatches (including `bool` vs `int`), output schema violations, and signature `TypeError`/`JSONDecodeError` |
| 3 | `BadArgsDetector` | `bad_args` | Numeric bounds, string length/pattern/format (`email`, `url`, `date`, `uuid`, `non_empty`), invalid enums, blank strings, placeholder tokens (`<TODO>`, `{{var}}`), non-finite floats, custom `arg_validators`, and runtime `ValueError`/`ZeroDivisionError` |
| 4 | `TimeoutDetector` | `timeout` | Explicit `timed_out` flag, timeout exception types/messages, or elapsed duration exceeding `timeout_ms` / `ToolSpec.timeout_seconds` |
| 5 | `EmptyResultDetector` | `empty_result` | `None`, blank strings, empty bytes/collections/objects, or empty container envelopes such as `{"results": [], "total": 0}` while preserving valid `0` and `False` scalars |
| 6 | `LoopDetector` | `loop` | Identical call repeats, alternating multi-tool cycles (`A -> B -> A -> B`), and consecutive failing streaks on the same tool |

## Recovery Policies

Policies inherit from `RecoveryPolicy` and return a `RecoveryAction` (`RETRY_WITH_ARGS`, `SWITCH_TOOL`, `REPLAN`, `ESCALATE`, or `SKIP`).

| Policy | Handled Failures | Behavior |
| :--- | :--- | :--- |
| `RepairArgs` | `schema_violation`, `bad_args` | Maps aliases and fuzzy typo keys, strips unexpected properties, fills defaults/intent, coerces types, clamps numeric bounds, snaps enums, and deduplicates arrays |
| `RetryBackoff` | `timeout`, `empty_result` | Retries with deterministic exponential backoff and optional hash-based deterministic jitter up to `max_retries` |
| `FallbackTool` | `wrong_tool`, `timeout`, `empty_result`, `schema_violation`, `bad_args` | Switches to configured `fallback_map` targets or detector `suggested_tools`, adapting arguments cleanly |
| `Replan` | `loop`, `wrong_tool`, `empty_result`, `bad_args`, `timeout` | Invokes an optional custom/LLM `planner` callback or deterministic query broadening and untried tool switching |
| `Escalate` | All 6 failure types | Terminal safety net supporting `EscalationError` raising, degraded `fallback_value`, or custom `on_escalate` callbacks |
