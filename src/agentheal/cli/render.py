from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from agentheal.bench.metrics import BenchmarkReport
from agentheal.core.tracer import TraceEvent
from agentheal.core.types import EventKind, TraceSummary
from agentheal.recovery.engine import HealingResult

EVENT_STYLE_MAP: dict[EventKind, str] = {
    EventKind.RUN_START: "bold cyan",
    EventKind.RUN_END: "bold cyan",
    EventKind.TOOL_CALL: "blue",
    EventKind.TOOL_RESULT: "green",
    EventKind.FAILURE_DETECTED: "bold red",
    EventKind.RECOVERY_ATTEMPT: "yellow",
    EventKind.RECOVERY_SUCCEEDED: "bold green",
    EventKind.RECOVERY_FAILED: "bold magenta",
}


def format_pct(value: float) -> str:
    return f"{value * 100.0:.2f}%"


def render_run_result(
    console: Console,
    *,
    prompt: str,
    adapter_name: str,
    fault_name: str,
    healing_result: HealingResult,
    trace_file: Path | None = None,
) -> None:
    status_label = (
        "HEALED"
        if healing_result.healed
        else ("SUCCEEDED" if healing_result.succeeded else "ESCALATED")
    )
    status_style = "bold green" if healing_result.succeeded else "bold red"

    header = Text()
    header.append(f"Status: {status_label}\n", style=status_style)
    header.append(f"Prompt: {prompt}\n")
    header.append(f"Adapter: {adapter_name} | Injected Fault: {fault_name}\n")
    header.append(
        f"Final Tool: {healing_result.final_tool_name} | "
        f"Attempts: {healing_result.attempts} | Extra Tokens: {healing_result.extra_tokens}"
    )
    if trace_file is not None:
        header.append(f"\nTrace File: {trace_file}")

    console.print(Panel(header, title="AgentHeal Run", border_style="cyan"))

    if healing_result.detections or healing_result.actions:
        timeline = Table(title="Healing Timeline", show_lines=False)
        timeline.add_column("Step", justify="right", style="dim")
        timeline.add_column("Failure Type", style="red")
        timeline.add_column("Policy", style="yellow")
        timeline.add_column("Decision", style="cyan")
        timeline.add_column("Details")

        step_count = max(len(healing_result.detections), len(healing_result.actions))
        for idx in range(step_count):
            det_str = (
                healing_result.detections[idx].failure_type.value
                if idx < len(healing_result.detections)
                else "-"
            )
            if idx < len(healing_result.actions):
                act = healing_result.actions[idx]
                policy_str = act.policy_name
                decision_str = act.decision.value
                detail_str = act.reason
            else:
                policy_str = "-"
                decision_str = "-"
                detail_str = "-"
            timeline.add_row(str(idx + 1), det_str, policy_str, decision_str, detail_str)
        console.print(timeline)

    output_json = json.dumps(healing_result.value, indent=2, sort_keys=True, default=str)
    console.print(Panel(output_json, title="Final Tool Output", border_style="green"))


def render_benchmark_report(console: Console, report: BenchmarkReport) -> None:
    m = report.metrics
    meta_text = (
        f"Suite: {report.suite_name} | Model: {report.model_name} | "
        f"Seed: {report.seed} | Tasks: {m.total_tasks} "
        f"({m.clean_tasks} clean + {m.fault_injected_tasks} fault-injected)"
    )
    console.print(Panel(meta_text, title="AgentHeal-Bench Summary", border_style="cyan"))

    overall = Table(title="Overall Comparison", show_lines=False)
    overall.add_column("Metric", style="bold")
    overall.add_column("Baseline", justify="right")
    overall.add_column("AgentHeal", justify="right", style="green")
    overall.add_column("Delta", justify="right", style="cyan")

    overall.add_row(
        "Task Success Rate",
        f"{format_pct(m.baseline_success_rate)} ({m.baseline_passed}/{m.total_tasks})",
        f"{format_pct(m.healed_success_rate)} ({m.healed_passed}/{m.total_tasks})",
        f"+{format_pct(m.success_rate_delta)}",
    )
    overall.add_row(
        "Fault Recovery Rate",
        f"0.00% (0/{m.fault_injected_tasks})",
        f"{format_pct(m.recovery_rate)} ({m.faults_recovered}/{m.fault_injected_tasks})",
        f"+{format_pct(m.recovery_rate)}",
    )
    overall.add_row("Escalated Tasks", "-", str(m.escalated_tasks), "-")
    overall.add_row(
        "Total Tokens",
        str(m.total_baseline_tokens),
        str(m.total_healed_tokens),
        f"+{m.total_extra_tokens}",
    )
    overall.add_row("Extra Tokens / Recovery", "-", f"{m.extra_tokens_per_recovery:.2f}", "-")
    overall.add_row(
        "Extra Cost / Recovery (USD)",
        "-",
        f"${m.extra_cost_per_recovery_usd:.6f}",
        f"+${m.total_extra_cost_usd:.6f}",
    )
    console.print(overall)

    cat_table = Table(title="Breakdown by Category", show_lines=False)
    cat_table.add_column("Category", style="bold")
    cat_table.add_column("Tasks", justify="right")
    cat_table.add_column("Baseline", justify="right")
    cat_table.add_column("AgentHeal", justify="right", style="green")
    cat_table.add_column("Recovery", justify="right", style="cyan")
    cat_table.add_column("Escalated", justify="right", style="magenta")
    cat_table.add_column("Avg Extra Tokens", justify="right")

    for cat_name, cat in m.by_category.items():
        rec_text = format_pct(cat.recovery_rate) if cat_name != "clean" else "N/A"
        cat_table.add_row(
            cat_name,
            str(cat.total_tasks),
            f"{cat.baseline_passed}/{cat.total_tasks}",
            f"{cat.healed_passed}/{cat.total_tasks}",
            rec_text,
            str(cat.escalated),
            f"{cat.avg_extra_tokens:.2f}",
        )
    console.print(cat_table)

    if m.policy_invocations:
        pol_table = Table(title="Recovery Policy Invocations", show_lines=False)
        pol_table.add_column("Policy", style="yellow")
        pol_table.add_column("Invocations", justify="right", style="bold")
        for policy_name, count in m.policy_invocations.items():
            pol_table.add_row(policy_name, str(count))
        console.print(pol_table)


def _summarize_event_detail(event: TraceEvent) -> str:
    payload: Mapping[str, Any] = event.payload
    if event.kind is EventKind.FAILURE_DETECTED:
        return str(payload.get("message", ""))
    if event.kind in {
        EventKind.RECOVERY_ATTEMPT,
        EventKind.RECOVERY_SUCCEEDED,
        EventKind.RECOVERY_FAILED,
    }:
        policy = str(payload.get("policy_name", "unknown"))
        return f"policy={policy}"
    if event.kind is EventKind.TOOL_CALL:
        args = payload.get("arguments", {})
        return json.dumps(args, sort_keys=True, default=str)[:80]
    if event.kind is EventKind.TOOL_RESULT:
        if payload.get("error"):
            return f"error={payload.get('error_type')}: {payload.get('error')}"
        return json.dumps(payload.get("result"), sort_keys=True, default=str)[:80]
    if event.kind is EventKind.RUN_END:
        return f"status={payload.get('status', 'ok')}"
    return json.dumps(payload, sort_keys=True, default=str)[:80]


def render_replay(
    console: Console,
    *,
    trace_file: Path,
    events: Sequence[TraceEvent],
    summary: TraceSummary,
) -> None:
    summary_text = (
        f"File: {trace_file}\n"
        f"Trace ID: {summary.trace_id} | Agent: {summary.agent_name}\n"
        f"Events: {summary.total_events} | Tool Calls: {summary.tool_calls} | "
        f"Recoveries: {summary.recoveries_succeeded}/{summary.recoveries_attempted} | "
        f"Tokens: {summary.total_tokens_used} | Duration: {summary.total_duration_ms:.2f}ms"
    )
    console.print(Panel(summary_text, title="AgentHeal Trace Replay", border_style="cyan"))

    table = Table(title="Trace Event Timeline", show_lines=False)
    table.add_column("#", justify="right", style="dim")
    table.add_column("Timestamp", style="dim")
    table.add_column("Kind")
    table.add_column("Tool", style="cyan")
    table.add_column("Failure", style="red")
    table.add_column("Duration (ms)", justify="right")
    table.add_column("Detail")

    for idx, evt in enumerate(events, start=1):
        style = EVENT_STYLE_MAP.get(evt.kind, "white")
        kind_text = Text(evt.kind.value, style=style)
        duration_str = f"{evt.duration_ms:.2f}" if evt.duration_ms is not None else "-"
        failure_str = evt.failure_type.value if evt.failure_type is not None else "-"
        table.add_row(
            str(idx),
            evt.iso_timestamp,
            kind_text,
            evt.tool_name or "-",
            failure_str,
            duration_str,
            _summarize_event_detail(evt),
        )
    console.print(table)


def render_server_banner(
    console: Console,
    *,
    host: str,
    port: int,
    db_path: Path,
    trace_file: Path | None,
    dry_run: bool,
) -> None:
    mode = "dry-run" if dry_run else "live"
    lines = [
        f"URL: http://{host}:{port}",
        f"Mode: {mode}",
        f"SQLite DB: {db_path}",
    ]
    if trace_file is not None:
        lines.append(f"Preload Trace File: {trace_file}")
    console.print(Panel("\n".join(lines), title="AgentHeal Dashboard Server", border_style="cyan"))
