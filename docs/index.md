# AgentHeal Documentation

**AgentHeal** is a production-grade Python library, CLI, and observability dashboard that traces, diagnoses, and self-heals failures in tool-calling LLM agents.

## Why AgentHeal?

Production LLM agents frequently break on deterministic tool-calling faults:

1. **Schema Violations** — Missing required parameters, unexpected keys, or wrong JSON types.
2. **Wrong Tool Calls** — Hallucinated tool names, typos, or intent-to-tool mismatches.
3. **Bad Arguments** — Negative limits, invalid enum values, blank strings, placeholder tokens, or runtime `ValueError` exceptions.
4. **Timeouts** — Upstream gateway latency spikes or explicit `TimeoutError` exceptions.
5. **Empty Results** — Vacuous responses (`None`, `""`, `[]`, `{}`, `{"results": []}`).
6. **Execution Loops** — Repeated identical calls, alternating ping-pong cycles, or consecutive failing streaks.

AgentHeal turns silent failures into observable, recoverable, and measurable events with zero external API keys required for local development and benchmarking.

## Next Steps

- Follow the [Quickstart](quickstart.md) to decorate your first tool with `@heal`.
- Explore the [Architecture](architecture.md) to understand the detect-recover-trace loop.
- Review real benchmark numbers on [AgentHeal-Bench](benchmark.md).
- Browse [Good First Issues](community/good-first-issues.md) to contribute.
