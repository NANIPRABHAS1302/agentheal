# AgentHeal-Bench v1

`AgentHeal-Bench` is a deterministic, 100% offline benchmark suite built into `agentheal.bench` to measure tool-calling agent reliability, recovery effectiveness, and token/cost overhead without external API keys.

## Suite Design

- **132 deterministic tasks** (`seed=42`):
  - **12 clean control tasks** verifying zero false-positive overhead on healthy tool calls.
  - **120 fault-injected tasks** (`20` per each of the `6` `FailureType` categories), including `12` intentionally unrecoverable tasks (`2` per category) to validate honest escalation behavior.
- Every task runs side-by-side in **Baseline** (no recovery layer) and **AgentHeal** (full `DetectorSuite` + `RecoveryEngine`) modes with identical tool proposals, fault injections, and strict output validators.

## Reproducing Results

```bash
agentheal bench --seed 42 --json-out bench_results.json --md-out bench_results.md
```

## Recorded Results (`seed=42`)

### Overall Summary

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

### Breakdown by Category

| Category | Tasks | Baseline Pass | AgentHeal Pass | Recovery Rate | Escalated | Avg Extra Tokens | Avg Extra Cost (USD) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `clean` | 12 | 100.00% (12/12) | 100.00% (12/12) | N/A | 0 | 0.00 | $0.000000 |
| `schema_violation` | 20 | 0.00% (0/20) | 90.00% (18/20) | 90.00% | 2 | 10.80 | $0.000032 |
| `wrong_tool` | 20 | 0.00% (0/20) | 90.00% (18/20) | 90.00% | 2 | 19.20 | $0.000058 |
| `bad_args` | 20 | 0.00% (0/20) | 90.00% (18/20) | 90.00% | 2 | 10.80 | $0.000032 |
| `timeout` | 20 | 0.00% (0/20) | 90.00% (18/20) | 90.00% | 2 | 6.40 | $0.000019 |
| `empty_result` | 20 | 0.00% (0/20) | 90.00% (18/20) | 90.00% | 2 | 16.00 | $0.000048 |
| `loop` | 20 | 0.00% (0/20) | 90.00% (18/20) | 90.00% | 2 | 43.20 | $0.000130 |
