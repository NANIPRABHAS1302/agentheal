from __future__ import annotations

import importlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console

from agentheal._version import __version__
from agentheal.adapters import (
    GeminiAdapter,
    LangGraphAdapter,
    MockGeminiClient,
    MockLangGraphAgent,
    MockOpenAIClient,
    OpenAIAdapter,
    PlainFunctionAdapter,
)
from agentheal.bench import (
    BENCH_FALLBACK_MAP,
    AgentHealBench,
    FaultInjector,
    FaultSpec,
    MockLLM,
    MockLLMConfig,
    build_benchmark_tools,
    export_json,
    export_markdown,
)
from agentheal.cli.render import (
    render_benchmark_report,
    render_replay,
    render_run_result,
    render_server_banner,
)
from agentheal.core.tracer import JsonlTracer, TraceEvent
from agentheal.core.types import EventKind, FailureType, TraceSummary, serialize_value
from agentheal.recovery.engine import HealingResult, RecoveryEngine
from agentheal.recovery.policies import (
    Escalate,
    FallbackTool,
    RepairArgs,
    Replan,
    RetryBackoff,
)

app = typer.Typer(
    name="agentheal",
    help="Trace, diagnose, benchmark, replay, and self-heal tool-calling LLM agents.",
    no_args_is_help=True,
    add_completion=False,
)

FAILURE_EVENT_KINDS = frozenset(
    {
        EventKind.FAILURE_DETECTED,
        EventKind.RECOVERY_ATTEMPT,
        EventKind.RECOVERY_SUCCEEDED,
        EventKind.RECOVERY_FAILED,
    }
)


def _version_callback(show_version: bool) -> None:
    if show_version:
        typer.echo(f"agentheal {__version__}")
        raise typer.Exit(code=0)


@app.callback()
def main_callback(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            "-V",
            callback=_version_callback,
            is_eager=True,
            help="Show installed agentheal version and exit.",
        ),
    ] = False,
) -> None:
    del version


def _build_fault_spec(fault_name: str, tool_name: str, arguments: dict[str, Any]) -> FaultSpec:
    normalized = fault_name.strip().lower()
    if normalized in {"none", ""}:
        return FaultSpec(failure_type=None)

    try:
        failure_type = FailureType(normalized)
    except ValueError as exc:
        valid = ", ".join(["none", *[item.value for item in FailureType]])
        raise typer.BadParameter(f"Unknown fault '{fault_name}'. Choose from: {valid}") from exc

    first_key = next(iter(arguments.keys()), None)
    if failure_type is FailureType.SCHEMA_VIOLATION:
        return FaultSpec(
            failure_type=failure_type,
            variant="typo_key" if first_key else "extra_field",
            corrupt_field=first_key,
        )
    if failure_type is FailureType.WRONG_TOOL:
        return FaultSpec(failure_type=failure_type, variant="typo")
    if failure_type is FailureType.BAD_ARGS:
        if "top_k" in arguments:
            return FaultSpec(
                failure_type=failure_type,
                corrupt_field="top_k",
                corrupt_value=-5,
            )
        if "amount" in arguments:
            return FaultSpec(
                failure_type=failure_type,
                corrupt_field="amount",
                corrupt_value=-20.0,
            )
        if first_key is not None:
            return FaultSpec(
                failure_type=failure_type,
                corrupt_field=first_key,
                corrupt_value="<TODO>",
            )
        return FaultSpec(failure_type=failure_type)
    if failure_type is FailureType.TIMEOUT:
        return FaultSpec(failure_type=failure_type, variant="transient_1", transient_failures=1)
    if failure_type is FailureType.EMPTY_RESULT:
        return FaultSpec(
            failure_type=failure_type,
            variant="primary_empty",
            transient_failures=5,
        )
    if failure_type is FailureType.LOOP:
        return FaultSpec(
            failure_type=failure_type,
            variant="identical_repeat",
            prior_loop_repeats=2,
            wrong_tool_name=tool_name,
        )
    return FaultSpec(failure_type=None)


def _execute_via_adapter(
    *,
    adapter_name: str,
    prompt: str,
    tool_name: str,
    arguments: dict[str, Any],
    prior_history: tuple[Any, ...],
    engine: RecoveryEngine,
    trace_id: str,
) -> HealingResult:
    normalized = adapter_name.strip().lower()
    if normalized == "plain":
        plain_adapter = PlainFunctionAdapter(engine=engine)
        if prior_history:
            return engine.execute(
                tool_name,
                arguments,
                intent=prompt,
                history=prior_history,
                trace_id=trace_id,
            )
        return plain_adapter.invoke(
            tool_name,
            arguments,
            intent=prompt,
            trace_id=trace_id,
        ).healing_result

    if normalized == "openai":
        openai_adapter = OpenAIAdapter(engine=engine)
        for rec in prior_history:
            openai_adapter._history.append(rec)
        client = MockOpenAIClient(
            responses=[
                {
                    "id": "chatcmpl-cli-1",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_cli_1",
                                        "type": "function",
                                        "function": {
                                            "name": tool_name,
                                            "arguments": json.dumps(arguments),
                                        },
                                    }
                                ],
                            },
                        }
                    ],
                },
                {
                    "id": "chatcmpl-cli-2",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "Completed via OpenAI."},
                        }
                    ],
                },
            ]
        )
        loop_res = openai_adapter.run_agent_loop(
            client,
            [{"role": "user", "content": prompt}],
            trace_id=trace_id,
        )
        return loop_res.executions[-1].healing_result

    if normalized == "langgraph":
        lg_adapter = LangGraphAdapter(engine=engine)
        for rec in prior_history:
            lg_adapter._history.append(rec)
        agent = MockLangGraphAgent(
            turns=[
                {
                    "role": "assistant",
                    "type": "ai",
                    "content": "",
                    "tool_calls": [{"id": "lg_cli_1", "name": tool_name, "args": arguments}],
                },
                {
                    "role": "assistant",
                    "type": "ai",
                    "content": "Completed via LangGraph.",
                },
            ]
        )
        graph_res = lg_adapter.run_graph(
            agent,
            {"messages": [{"role": "user", "type": "human", "content": prompt}]},
            trace_id=trace_id,
        )
        return graph_res.executions[-1].healing_result

    if normalized == "gemini":
        gemini_adapter = GeminiAdapter(engine=engine)
        for rec in prior_history:
            gemini_adapter._history.append(rec)
        client_gem = MockGeminiClient(
            responses=[
                {
                    "candidates": [
                        {
                            "content": {
                                "role": "model",
                                "parts": [
                                    {"function_call": {"name": tool_name, "args": arguments}}
                                ],
                            }
                        }
                    ]
                },
                {
                    "candidates": [
                        {
                            "content": {
                                "role": "model",
                                "parts": [{"text": "Completed via Gemini."}],
                            }
                        }
                    ]
                },
            ]
        )
        gem_res = gemini_adapter.run_agent_loop(
            client_gem,
            [{"role": "user", "parts": [{"text": prompt}]}],
            trace_id=trace_id,
        )
        return gem_res.executions[-1].healing_result

    raise typer.BadParameter(
        f"Unknown adapter '{adapter_name}'. Choose from: plain, openai, langgraph, gemini"
    )


@app.command(name="run", help="Run an offline self-healing agent turn with optional fault injection.")
def run_command(
    prompt: Annotated[str, typer.Argument(help="User prompt to execute with offline tools.")],
    adapter: Annotated[
        str,
        typer.Option("--adapter", "-a", help="Adapter: plain, openai, langgraph, or gemini."),
    ] = "plain",
    fault: Annotated[
        str,
        typer.Option(
            "--fault",
            "-f",
            help="Fault to inject: none, schema_violation, wrong_tool, bad_args, timeout, empty_result, loop.",
        ),
    ] = "none",
    trace_file: Annotated[
        Path | None,
        typer.Option("--trace-file", "-t", help="Optional JSONL trace output file path."),
    ] = None,
    seed: Annotated[int, typer.Option("--seed", help="Deterministic seed.")] = 42,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    console = Console()
    raw_tools, registry = build_benchmark_tools()
    mock_llm = MockLLM(config=MockLLMConfig(seed=seed))
    proposal = mock_llm.propose_tool_call(prompt, registry)

    fault_spec = _build_fault_spec(
        fault,
        proposal.tool_call.tool_name,
        proposal.tool_call.arguments,
    )
    injector = FaultInjector(seed=seed)
    injected = injector.inject_call(
        proposal.tool_call.tool_name,
        proposal.tool_call.arguments,
        fault_spec,
    )
    wrapped_tools = injector.wrap_tools(raw_tools, proposal.tool_call.tool_name, fault_spec)

    tracer = JsonlTracer(trace_file, agent_name=f"cli-{adapter}")
    engine = RecoveryEngine(
        policies=[
            RepairArgs(aliases={"q": "query", "lim": "limit", "amt": "amount"}),
            RetryBackoff(max_retries=2, base_delay_seconds=0.0),
            FallbackTool(fallback_map=BENCH_FALLBACK_MAP),
            Replan(planner=mock_llm.replan_from_failure, max_replans=2),
            Escalate(raise_error=False, fallback_value=None),
        ],
        tracer=tracer,
        registry=registry,
        tools=wrapped_tools,
        max_recovery_attempts=4,
        sleep_fn=lambda _d: None,
    )

    with tracer.trace_run(
        agent_name=f"cli-{adapter}",
        payload={"prompt": prompt, "fault": fault, "adapter": adapter},
    ) as run_ctx:
        healing_result = _execute_via_adapter(
            adapter_name=adapter,
            prompt=prompt,
            tool_name=injected.tool_name,
            arguments=injected.arguments,
            prior_history=injected.prior_history,
            engine=engine,
            trace_id=run_ctx.trace_id,
        )

    if as_json:
        typer.echo(
            json.dumps(
                {
                    "prompt": prompt,
                    "adapter": adapter,
                    "fault": fault,
                    "trace_id": run_ctx.trace_id,
                    "trace_file": str(trace_file) if trace_file is not None else None,
                    "healing_result": healing_result.to_dict(),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return

    render_run_result(
        console,
        prompt=prompt,
        adapter_name=adapter,
        fault_name=fault,
        healing_result=healing_result,
        trace_file=trace_file,
    )


@app.command(name="bench", help="Run the offline AgentHeal-Bench suite and export metrics.")
def bench_command(
    seed: Annotated[int, typer.Option("--seed", help="Deterministic benchmark seed.")] = 42,
    category: Annotated[
        list[str] | None,
        typer.Option("--category", "-c", help="Filter benchmark categories (repeatable)."),
    ] = None,
    limit: Annotated[
        int | None,
        typer.Option("--limit", "-n", help="Limit total benchmark tasks executed."),
    ] = None,
    json_out: Annotated[
        Path | None,
        typer.Option("--json-out", help="Write full JSON benchmark report to file."),
    ] = None,
    md_out: Annotated[
        Path | None,
        typer.Option("--md-out", help="Write Markdown benchmark report to file."),
    ] = None,
    trace_file: Annotated[
        Path | None,
        typer.Option("--trace-file", "-t", help="Record benchmark execution traces to JSONL."),
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Print JSON report to stdout.")] = False,
) -> None:
    console = Console()
    tracer = JsonlTracer(trace_file, agent_name="agentheal-bench") if trace_file else None
    bench = AgentHealBench(seed=seed)
    report = bench.run(tracer=tracer, categories=category, limit=limit)

    if json_out is not None:
        export_json(report, json_out)
    if md_out is not None:
        export_markdown(report, md_out)

    if as_json:
        typer.echo(export_json(report))
        return

    render_benchmark_report(console, report)
    if json_out is not None:
        console.print(f"Saved JSON report to {json_out}")
    if md_out is not None:
        console.print(f"Saved Markdown report to {md_out}")
    if trace_file is not None:
        console.print(f"Saved JSONL trace to {trace_file}")


def _summarize_events(events: list[TraceEvent], trace_id: str | None) -> TraceSummary:
    tracer = JsonlTracer(keep_in_memory=True)
    for evt in events:
        tracer._events.append(evt)
    return tracer.summarize(trace_id=trace_id)


@app.command(name="replay", help="Replay and inspect a recorded JSONL trace file.")
def replay_command(
    trace_file: Annotated[Path, typer.Argument(help="Path to a JSONL trace file.")],
    trace_id: Annotated[
        str | None,
        typer.Option("--trace-id", help="Filter events to a specific trace ID."),
    ] = None,
    failures_only: Annotated[
        bool,
        typer.Option("--failures-only", help="Show only failure and recovery events."),
    ] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Print JSON replay output.")] = False,
) -> None:
    console = Console()
    if not trace_file.exists():
        console.print(f"[bold red]Trace file not found:[/bold red] {trace_file}")
        raise typer.Exit(code=1)

    all_events = JsonlTracer.load_jsonl(trace_file)
    filtered = [
        evt for evt in all_events if trace_id is None or evt.trace_id == trace_id
    ]
    if not filtered:
        console.print("[bold yellow]No matching trace events found.[/bold yellow]")
        raise typer.Exit(code=1)

    summary = _summarize_events(filtered, trace_id=trace_id)
    display_events = (
        [evt for evt in filtered if evt.kind in FAILURE_EVENT_KINDS]
        if failures_only
        else filtered
    )

    if as_json:
        typer.echo(
            json.dumps(
                {
                    "trace_file": str(trace_file),
                    "summary": summary.to_dict(),
                    "events": [evt.to_dict() for evt in display_events],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return

    render_replay(
        console,
        trace_file=trace_file,
        events=display_events,
        summary=summary,
    )


def _build_dashboard_app(db_path: Path, trace_file: Path | None) -> Any:
    try:
        dashboard_mod = importlib.import_module("agentheal.dashboard.app")
        factory: Callable[..., Any] = dashboard_mod.create_app
        return factory(db_path=db_path, trace_file=trace_file)
    except ModuleNotFoundError:
        fastapi_mod = importlib.import_module("fastapi")
        fallback_app: Any = fastapi_mod.FastAPI(title="AgentHeal API", version=__version__)

        @fallback_app.get("/health")
        def health() -> dict[str, Any]:
            return {
                "status": "ok",
                "version": __version__,
                "db_path": str(db_path),
                "trace_file": str(trace_file) if trace_file is not None else None,
            }

        @fallback_app.get("/api/events")
        def events() -> dict[str, Any]:
            loaded = JsonlTracer.load_jsonl(trace_file) if trace_file else []
            return {
                "count": len(loaded),
                "events": [serialize_value(evt.to_dict()) for evt in loaded],
            }

        return fallback_app


def _launch_uvicorn(asgi_app: Any, host: str, port: int) -> None:
    uvicorn_mod = importlib.import_module("uvicorn")
    uvicorn_mod.run(asgi_app, host=host, port=port)


@app.command(name="serve", help="Start the AgentHeal dashboard backend and trace viewer.")
def serve_command(
    host: Annotated[str, typer.Option("--host", help="Bind host address.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", "-p", help="Bind TCP port.")] = 8000,
    db: Annotated[
        Path,
        typer.Option("--db", help="Path to SQLite trace store database."),
    ] = Path("agentheal.sqlite3"),
    trace_file: Annotated[
        Path | None,
        typer.Option("--trace-file", "-t", help="Optional JSONL trace file to preload."),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Validate configuration and exit without binding port."),
    ] = False,
) -> None:
    console = Console()
    render_server_banner(
        console,
        host=host,
        port=port,
        db_path=db,
        trace_file=trace_file,
        dry_run=dry_run,
    )
    asgi_app = _build_dashboard_app(db, trace_file)
    if dry_run:
        return
    _launch_uvicorn(asgi_app, host, port)
