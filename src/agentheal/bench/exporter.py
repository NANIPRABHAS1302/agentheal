from __future__ import annotations

import csv
import io
import json
from dataclasses import fields
from pathlib import Path

from agentheal.bench.metrics import BenchmarkReport, TaskOutcome


def _pct(value: float) -> str:
    return f"{value * 100.0:.2f}%"


def export_csv(report: BenchmarkReport, path: Path | str | None = None) -> str:
    """Write one row per task, keeping list-valued fields as JSON arrays."""
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=[field.name for field in fields(TaskOutcome)])
    writer.writeheader()
    for outcome in report.outcomes:
        writer.writerow(
            {
                key: json.dumps(value) if isinstance(value, list) else value
                for key, value in outcome.to_dict().items()
            }
        )
    content = stream.getvalue()
    if path is not None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8", newline="")
    return content


def export_json(
    report: BenchmarkReport,
    path: Path | str | None = None,
    *,
    include_outcomes: bool = True,
) -> str:
    content = json.dumps(
        report.to_dict(include_outcomes=include_outcomes), indent=2, sort_keys=True
    )
    if path is not None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content + "\n", encoding="utf-8")
    return content


def export_markdown(
    report: BenchmarkReport,
    path: Path | str | None = None,
) -> str:
    m = report.metrics
    lines: list[str] = [
        f"# {report.suite_name} Results",
        "",
        f"- **Model**: `{report.model_name}`",
        f"- **Seed**: `{report.seed}`",
        f"- **Total Tasks**: `{m.total_tasks}` "
        f"(`{m.clean_tasks}` clean + `{m.fault_injected_tasks}` fault-injected)",
        "",
        "## Overall Summary",
        "",
        "| Metric | Baseline | AgentHeal | Delta |",
        "| :--- | ---: | ---: | ---: |",
        (
            f"| Task Success Rate | {_pct(m.baseline_success_rate)} "
            f"({m.baseline_passed}/{m.total_tasks}) "
            f"| {_pct(m.healed_success_rate)} ({m.healed_passed}/{m.total_tasks}) "
            f"| +{_pct(m.success_rate_delta)} |"
        ),
        f"| Fault Recovery Rate | 0.00% (0/{m.fault_injected_tasks}) "
        f"| {_pct(m.recovery_rate)} ({m.faults_recovered}/{m.fault_injected_tasks}) "
        f"| +{_pct(m.recovery_rate)} |",
        f"| Escalated Tasks | - | {m.escalated_tasks} | - |",
        f"| Total Tokens | {m.total_baseline_tokens} | {m.total_healed_tokens} "
        f"| +{m.total_extra_tokens} |",
        f"| Extra Tokens / Recovery | - | {m.extra_tokens_per_recovery:.2f} | - |",
        f"| Total Cost (USD) | ${m.total_baseline_cost_usd:.6f} "
        f"| ${m.total_healed_cost_usd:.6f} | +${m.total_extra_cost_usd:.6f} |",
        f"| Extra Cost / Recovery (USD) | - | ${m.extra_cost_per_recovery_usd:.6f} | - |",
        f"| Mean Latency (ms) | {m.mean_baseline_latency_ms:.3f} "
        f"| {m.mean_healed_latency_ms:.3f} | "
        f"{m.mean_healed_latency_ms - m.mean_baseline_latency_ms:+.3f} |",
        "",
        "## Breakdown by Category",
        "",
        "| Category | Tasks | Baseline Pass | AgentHeal Pass | Recovery Rate "
        "| Escalated | Avg Extra Tokens | Avg Extra Cost (USD) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for cat_name, cat in m.by_category.items():
        recovery_col = _pct(cat.recovery_rate) if cat_name != "clean" else "N/A"
        lines.append(
            f"| `{cat_name}` | {cat.total_tasks} "
            f"| {_pct(cat.baseline_success_rate)} ({cat.baseline_passed}/{cat.total_tasks}) "
            f"| {_pct(cat.healed_success_rate)} ({cat.healed_passed}/{cat.total_tasks}) "
            f"| {recovery_col} | {cat.escalated} "
            f"| {cat.avg_extra_tokens:.2f} | ${cat.avg_extra_cost_usd:.6f} |"
        )

    lines.extend(
        [
            "",
            "## Recovery Policy Invocations",
            "",
            "| Policy | Invocations |",
            "| :--- | ---: |",
        ]
    )
    for policy_name, count in m.policy_invocations.items():
        lines.append(f"| `{policy_name}` | {count} |")

    content = "\n".join(lines) + "\n"
    if path is not None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    return content
