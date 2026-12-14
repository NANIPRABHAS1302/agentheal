# Changelog

All notable changes to **AgentHeal** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-14

### Added

- **Core Tracer & Detectors (`agentheal.core`)**: Thread-safe `JsonlTracer`, `TraceEvent`, `ToolSpec` (with callable schema inference), `FailureType` enum (`schema_violation`, `wrong_tool`, `bad_args`, `timeout`, `empty_result`, `loop`), JSON-Schema and domain constraint validators, and 6 deterministic detectors in `DetectorSuite`.
- **Recovery Engine & `@heal` Decorator (`agentheal.recovery`)**: `RecoveryPolicy` ABC, `RepairArgs`, `RetryBackoff`, `FallbackTool`, `Replan`, `Escalate`, `RecoveryEngine`, `HealingResult`, and bare/parameterized `@heal` decorator.
- **Mock LLM & AgentHeal-Bench (`agentheal.bench`)**: Deterministic offline `MockLLM`, `FaultInjector`, 132-task `AgentHealBench` suite (`12` clean + `120` fault-injected), `compute_metrics`, and JSON/Markdown exporters.
- **Framework Adapters (`agentheal.adapters`)**: `PlainFunctionAdapter`, `OpenAIAdapter` (`MockOpenAIClient`), `LangGraphAdapter` (`HealedToolNode`, `MockLangGraphAgent`), and `GeminiAdapter` (`MockGeminiClient`, `to_gemini_schema`).
- **Typer CLI (`agentheal.cli`)**: `agentheal run`, `agentheal bench`, `agentheal replay`, and `agentheal serve` commands with Rich terminal UI.
- **Dashboard & OpenTelemetry Export (`agentheal.dashboard`, `dashboard/`)**: `SqliteTraceStore`, OTLP/JSON `OtelExporter`, FastAPI backend (`create_app`), and React/Vite TypeScript dark-mode trace timeline and failure heatmap UI.
- **Quality, Containerization & CI/CD**: Strict `mypy`, `ruff` lint/format, `>=85%` coverage gate (`95.4%` achieved), `.pre-commit-config.yaml`, multi-stage `Dockerfile`, `docker-compose.yml`, and GitHub Actions workflows (`ci.yml`, `docs.yml`, `release.yml`).
- **Docs & Community Launch**: Recruiter-ready `README.md`, MkDocs Material site (`mkdocs.yml`, `docs/`), MIT `LICENSE`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, `CITATION.cff`, GitHub issue/PR templates, and 10 scoped "good first issue" drafts.
