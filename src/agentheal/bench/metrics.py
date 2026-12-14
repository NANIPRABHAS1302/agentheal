from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from agentheal.core.types import FailureType


@dataclass(frozen=True)
class TaskOutcome:
    task_id: str
    category: str
    fault_injected: bool
    expected_failure_type: FailureType | None
    tool_name: str
    baseline_passed: bool
    healed_passed: bool
    healed_recovered: bool
    escalated: bool
    detected_failure_types: tuple[str, ...]
    policies_used: tuple[str, ...]
    baseline_tokens: int
    healed_tokens: int
    extra_tokens: int
    baseline_cost_usd: float
    healed_cost_usd: float
    extra_cost_usd: float
    baseline_latency_ms: float
    healed_latency_ms: float
    attempts: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "category": self.category,
            "fault_injected": self.fault_injected,
            "expected_failure_type": (
                self.expected_failure_type.value
                if self.expected_failure_type is not None
                else None
            ),
            "tool_name": self.tool_name,
            "baseline_passed": self.baseline_passed,
            "healed_passed": self.healed_passed,
            "healed_recovered": self.healed_recovered,
            "escalated": self.escalated,
            "detected_failure_types": list(self.detected_failure_types),
            "policies_used": list(self.policies_used),
            "baseline_tokens": self.baseline_tokens,
            "healed_tokens": self.healed_tokens,
            "extra_tokens": self.extra_tokens,
            "baseline_cost_usd": self.baseline_cost_usd,
            "healed_cost_usd": self.healed_cost_usd,
            "extra_cost_usd": self.extra_cost_usd,
            "baseline_latency_ms": self.baseline_latency_ms,
            "healed_latency_ms": self.healed_latency_ms,
            "attempts": self.attempts,
        }


@dataclass(frozen=True)
class CategoryMetrics:
    category: str
    total_tasks: int
    baseline_passed: int
    baseline_success_rate: float
    healed_passed: int
    healed_success_rate: float
    faults_recovered: int
    recovery_rate: float
    escalated: int
    avg_extra_tokens: float
    avg_extra_cost_usd: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "total_tasks": self.total_tasks,
            "baseline_passed": self.baseline_passed,
            "baseline_success_rate": self.baseline_success_rate,
            "healed_passed": self.healed_passed,
            "healed_success_rate": self.healed_success_rate,
            "faults_recovered": self.faults_recovered,
            "recovery_rate": self.recovery_rate,
            "escalated": self.escalated,
            "avg_extra_tokens": self.avg_extra_tokens,
            "avg_extra_cost_usd": self.avg_extra_cost_usd,
        }


@dataclass(frozen=True)
class BenchmarkMetrics:
    total_tasks: int
    clean_tasks: int
    fault_injected_tasks: int
    baseline_passed: int
    baseline_success_rate: float
    healed_passed: int
    healed_success_rate: float
    success_rate_delta: float
    faults_recovered: int
    recovery_rate: float
    escalated_tasks: int
    total_baseline_tokens: int
    total_healed_tokens: int
    total_extra_tokens: int
    extra_tokens_per_recovery: float
    total_baseline_cost_usd: float
    total_healed_cost_usd: float
    total_extra_cost_usd: float
    extra_cost_per_recovery_usd: float
    mean_baseline_latency_ms: float
    mean_healed_latency_ms: float
    by_category: dict[str, CategoryMetrics]
    policy_invocations: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_tasks": self.total_tasks,
            "clean_tasks": self.clean_tasks,
            "fault_injected_tasks": self.fault_injected_tasks,
            "baseline_passed": self.baseline_passed,
            "baseline_success_rate": self.baseline_success_rate,
            "healed_passed": self.healed_passed,
            "healed_success_rate": self.healed_success_rate,
            "success_rate_delta": self.success_rate_delta,
            "faults_recovered": self.faults_recovered,
            "recovery_rate": self.recovery_rate,
            "escalated_tasks": self.escalated_tasks,
            "total_baseline_tokens": self.total_baseline_tokens,
            "total_healed_tokens": self.total_healed_tokens,
            "total_extra_tokens": self.total_extra_tokens,
            "extra_tokens_per_recovery": self.extra_tokens_per_recovery,
            "total_baseline_cost_usd": self.total_baseline_cost_usd,
            "total_healed_cost_usd": self.total_healed_cost_usd,
            "total_extra_cost_usd": self.total_extra_cost_usd,
            "extra_cost_per_recovery_usd": self.extra_cost_per_recovery_usd,
            "mean_baseline_latency_ms": self.mean_baseline_latency_ms,
            "mean_healed_latency_ms": self.mean_healed_latency_ms,
            "by_category": {k: v.to_dict() for k, v in self.by_category.items()},
            "policy_invocations": dict(self.policy_invocations),
        }


@dataclass(frozen=True)
class BenchmarkReport:
    suite_name: str
    seed: int
    model_name: str
    metrics: BenchmarkMetrics
    outcomes: tuple[TaskOutcome, ...]

    def to_dict(self, *, include_outcomes: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "suite_name": self.suite_name,
            "seed": self.seed,
            "model_name": self.model_name,
            "metrics": self.metrics.to_dict(),
        }
        if include_outcomes:
            payload["outcomes"] = [item.to_dict() for item in self.outcomes]
        return payload


def _safe_ratio(numerator: float, denominator: float) -> float:
    if denominator <= 0.0:
        return 0.0
    return round(numerator / denominator, 6)


def compute_metrics(outcomes: Sequence[TaskOutcome]) -> BenchmarkMetrics:
    total_tasks = len(outcomes)
    clean_tasks = sum(1 for item in outcomes if not item.fault_injected)
    fault_tasks = [item for item in outcomes if item.fault_injected]
    fault_injected_tasks = len(fault_tasks)

    baseline_passed = sum(1 for item in outcomes if item.baseline_passed)
    healed_passed = sum(1 for item in outcomes if item.healed_passed)
    baseline_success_rate = _safe_ratio(baseline_passed, total_tasks)
    healed_success_rate = _safe_ratio(healed_passed, total_tasks)
    success_rate_delta = round(healed_success_rate - baseline_success_rate, 6)

    baseline_failed_faults = [item for item in fault_tasks if not item.baseline_passed]
    faults_recovered = sum(1 for item in outcomes if item.healed_recovered)
    recovery_rate = _safe_ratio(faults_recovered, len(baseline_failed_faults))
    escalated_tasks = sum(1 for item in outcomes if item.escalated)

    total_baseline_tokens = sum(item.baseline_tokens for item in outcomes)
    total_healed_tokens = sum(item.healed_tokens for item in outcomes)
    total_extra_tokens = sum(item.extra_tokens for item in outcomes)
    extra_tokens_per_recovery = (
        round(total_extra_tokens / faults_recovered, 4) if faults_recovered > 0 else 0.0
    )

    total_baseline_cost_usd = round(sum(item.baseline_cost_usd for item in outcomes), 8)
    total_healed_cost_usd = round(sum(item.healed_cost_usd for item in outcomes), 8)
    total_extra_cost_usd = round(sum(item.extra_cost_usd for item in outcomes), 8)
    extra_cost_per_recovery_usd = (
        round(total_extra_cost_usd / faults_recovered, 8) if faults_recovered > 0 else 0.0
    )

    mean_baseline_latency_ms = (
        round(sum(item.baseline_latency_ms for item in outcomes) / total_tasks, 4)
        if total_tasks > 0
        else 0.0
    )
    mean_healed_latency_ms = (
        round(sum(item.healed_latency_ms for item in outcomes) / total_tasks, 4)
        if total_tasks > 0
        else 0.0
    )

    grouped: dict[str, list[TaskOutcome]] = {}
    policy_counts: dict[str, int] = {}
    for item in outcomes:
        grouped.setdefault(item.category, []).append(item)
        for policy_name in item.policies_used:
            policy_counts[policy_name] = policy_counts.get(policy_name, 0) + 1

    ordered_categories = [
        "clean",
        FailureType.SCHEMA_VIOLATION.value,
        FailureType.WRONG_TOOL.value,
        FailureType.BAD_ARGS.value,
        FailureType.TIMEOUT.value,
        FailureType.EMPTY_RESULT.value,
        FailureType.LOOP.value,
    ]
    for extra_cat in sorted(grouped.keys()):
        if extra_cat not in ordered_categories:
            ordered_categories.append(extra_cat)

    by_category: dict[str, CategoryMetrics] = {}
    for cat in ordered_categories:
        cat_items = grouped.get(cat)
        if not cat_items:
            continue
        cat_total = len(cat_items)
        cat_base_pass = sum(1 for item in cat_items if item.baseline_passed)
        cat_heal_pass = sum(1 for item in cat_items if item.healed_passed)
        cat_failed_faults = [
            item for item in cat_items if item.fault_injected and not item.baseline_passed
        ]
        cat_recovered = sum(1 for item in cat_items if item.healed_recovered)
        cat_escalated = sum(1 for item in cat_items if item.escalated)
        cat_avg_extra_tokens = round(
            sum(item.extra_tokens for item in cat_items) / cat_total,
            4,
        )
        cat_avg_extra_cost = round(
            sum(item.extra_cost_usd for item in cat_items) / cat_total,
            8,
        )
        by_category[cat] = CategoryMetrics(
            category=cat,
            total_tasks=cat_total,
            baseline_passed=cat_base_pass,
            baseline_success_rate=_safe_ratio(cat_base_pass, cat_total),
            healed_passed=cat_heal_pass,
            healed_success_rate=_safe_ratio(cat_heal_pass, cat_total),
            faults_recovered=cat_recovered,
            recovery_rate=_safe_ratio(cat_recovered, len(cat_failed_faults)),
            escalated=cat_escalated,
            avg_extra_tokens=cat_avg_extra_tokens,
            avg_extra_cost_usd=cat_avg_extra_cost,
        )

    sorted_policies = dict(sorted(policy_counts.items(), key=lambda pair: (-pair[1], pair[0])))
    return BenchmarkMetrics(
        total_tasks=total_tasks,
        clean_tasks=clean_tasks,
        fault_injected_tasks=fault_injected_tasks,
        baseline_passed=baseline_passed,
        baseline_success_rate=baseline_success_rate,
        healed_passed=healed_passed,
        healed_success_rate=healed_success_rate,
        success_rate_delta=success_rate_delta,
        faults_recovered=faults_recovered,
        recovery_rate=recovery_rate,
        escalated_tasks=escalated_tasks,
        total_baseline_tokens=total_baseline_tokens,
        total_healed_tokens=total_healed_tokens,
        total_extra_tokens=total_extra_tokens,
        extra_tokens_per_recovery=extra_tokens_per_recovery,
        total_baseline_cost_usd=total_baseline_cost_usd,
        total_healed_cost_usd=total_healed_cost_usd,
        total_extra_cost_usd=total_extra_cost_usd,
        extra_cost_per_recovery_usd=extra_cost_per_recovery_usd,
        mean_baseline_latency_ms=mean_baseline_latency_ms,
        mean_healed_latency_ms=mean_healed_latency_ms,
        by_category=by_category,
        policy_invocations=sorted_policies,
    )
