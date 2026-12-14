# Architecture

AgentHeal separates tracing, failure detection, recovery execution, framework adaptation, and observability storage into cohesive, strictly typed modules under `src/agentheal/`.

## System Topology

```mermaid
flowchart TD
    Caller["User Code / Adapter<br/>Plain | OpenAI | LangGraph | Gemini"] --> Engine["RecoveryEngine"]
    Engine --> PreCheck["Pre-Execution Detectors<br/>WrongTool, SchemaViolation, BadArgs, Loop"]
    PreCheck -->|Valid| Tool["Tool Callable Execution"]
    PreCheck -->|FailureDetection| PolicySelect["Policy Cascade Selection"]
    Tool --> PostCheck["Post-Execution Detectors<br/>Timeout, EmptyResult, Output Schema, Runtime Args"]
    PostCheck -->|Clean| Success["HealingResult (succeeded=True)"]
    PostCheck -->|FailureDetection| PolicySelect
    PolicySelect --> Repair["RepairArgs"]
    PolicySelect --> Retry["RetryBackoff"]
    PolicySelect --> Fallback["FallbackTool"]
    PolicySelect --> Replan["Replan"]
    PolicySelect --> Escalate["Escalate"]
    Repair --> Engine
    Retry --> Engine
    Fallback --> Engine
    Replan --> Engine
    Engine --> Tracer["JsonlTracer"]
    Tracer --> Store["SqliteTraceStore"]
    Store --> FastAPI["FastAPI Backend & React UI"]
    Store --> OTel["OtelExporter (OTLP/JSON)"]
```

## Closed-Loop Recovery Sequence

```mermaid
sequenceDiagram
    participant Adapter
    participant Engine as RecoveryEngine
    participant Suite as DetectorSuite
    participant Policy as RecoveryPolicy
    participant Tracer as JsonlTracer

    Adapter->>Engine: execute(tool_name, arguments)
    Engine->>Tracer: record_tool_call
    Engine->>Suite: detect_first(record, history, registry)
    Suite-->>Engine: FailureDetection
    Engine->>Tracer: record_failure
    Engine->>Policy: recover(RecoveryContext)
    Policy-->>Engine: RecoveryAction
    Engine->>Tracer: record_recovery_attempt
    Engine->>Engine: apply repaired tool/args and retry
    Engine->>Tracer: record_recovery_outcome(succeeded=True)
    Engine-->>Adapter: HealingResult(healed=True)
```

## Package Layout

| Package | Responsibility |
| :--- | :--- |
| `agentheal.core` | Enums, `ToolSpec`, JSON-Schema & constraint validators, `JsonlTracer`, and 6 deterministic detectors |
| `agentheal.recovery` | `RecoveryPolicy` ABC, 5 concrete policies, `RecoveryEngine`, and `@heal` decorator |
| `agentheal.bench` | Deterministic `MockLLM`, `FaultInjector`, 132-task `AgentHealBench`, metrics, and JSON/Markdown exporters |
| `agentheal.adapters` | `PlainFunctionAdapter`, `OpenAIAdapter`, `LangGraphAdapter`, `GeminiAdapter`, and offline mocks |
| `agentheal.cli` | Typer CLI (`run`, `bench`, `replay`, `serve`) and Rich terminal renderers |
| `agentheal.dashboard` | `SqliteTraceStore`, `OtelExporter`, FastAPI backend (`create_app`), plus `dashboard/` React/Vite UI |
