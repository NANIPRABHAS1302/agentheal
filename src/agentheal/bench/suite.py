from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from agentheal.bench.fault_injector import FaultInjector, FaultSpec
from agentheal.bench.metrics import BenchmarkReport, TaskOutcome, compute_metrics
from agentheal.bench.mock_llm import LLMToolCall, MockLLM, MockLLMConfig
from agentheal.core.tracer import JsonlTracer
from agentheal.core.types import FailureType, ToolSpec
from agentheal.recovery.engine import RecoveryEngine
from agentheal.recovery.policies import (
    Escalate,
    FallbackTool,
    RepairArgs,
    Replan,
    RetryBackoff,
)

TAX_RATES: dict[str, float] = {
    "CA": 0.0825,
    "NY": 0.08875,
    "TX": 0.0625,
    "WA": 0.065,
    "FL": 0.06,
}

FX_RATES: dict[str, float] = {
    "USD": 1.0,
    "EUR": 0.92,
    "GBP": 0.79,
    "JPY": 149.5,
    "INR": 83.4,
}

BENCH_FALLBACK_MAP: dict[str, tuple[str, ...]] = {
    "search_docs": ("search_docs_cache",),
    "calculate_tax": ("calculate_tax_offline",),
    "query_orders": ("query_orders_replica",),
    "convert_currency": ("convert_currency_cached",),
    "check_inventory": ("check_inventory_snapshot",),
    "schedule_job": ("schedule_job_queue",),
    "fetch_metrics": ("fetch_metrics_archive",),
}


@dataclass(frozen=True)
class BenchmarkTask:
    task_id: str
    category: str
    prompt: str
    expected_tool: str
    expected_arguments: dict[str, Any]
    fault: FaultSpec
    validator: Callable[[Any], bool]
    isolated_tools: tuple[str, ...] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def _search_docs(
    query: str,
    top_k: int = 5,
    category: str = "guide",
) -> dict[str, Any]:
    if not isinstance(query, str) or not query.strip() or query.strip().startswith("<"):
        raise ValueError("query must be non-empty concrete string")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1 or top_k > 50:
        raise ValueError("top_k must be integer between 1 and 50")
    if category not in {"api", "guide", "faq"}:
        raise ValueError("category must be one of api, guide, faq")
    hits = [f"{category}:{query.strip()}:doc_{idx}" for idx in range(1, min(top_k, 3) + 1)]
    return {"results": hits, "query": query.strip(), "category": category, "source": "primary"}


def _search_docs_cache(
    query: str,
    top_k: int = 5,
    category: str = "guide",
) -> dict[str, Any]:
    base = _search_docs(query=query, top_k=top_k, category=category)
    base["source"] = "cache"
    return base


def _calculate_tax(
    amount: float,
    region: str,
    currency: str = "USD",
) -> dict[str, Any]:
    if (
        isinstance(amount, bool)
        or not isinstance(amount, (int, float))
        or not math.isfinite(float(amount))
        or amount < 0.0
    ):
        raise ValueError("amount must be finite non-negative number")
    if region not in TAX_RATES:
        raise ValueError(f"unsupported region: {region}")
    if currency not in {"USD", "CAD"}:
        raise ValueError(f"unsupported currency: {currency}")
    tax = round(float(amount) * TAX_RATES[region], 2)
    return {
        "amount": float(amount),
        "region": region,
        "currency": currency,
        "tax": tax,
        "total": round(float(amount) + tax, 2),
        "source": "primary",
    }


def _calculate_tax_offline(
    amount: float,
    region: str,
    currency: str = "USD",
) -> dict[str, Any]:
    base = _calculate_tax(amount=amount, region=region, currency=currency)
    base["source"] = "offline"
    return base


def _query_orders(
    customer_id: str,
    status: str = "open",
    limit: int = 10,
) -> dict[str, Any]:
    if not isinstance(customer_id, str) or not customer_id.startswith("CUST-"):
        raise ValueError("customer_id must start with CUST-")
    if status not in {"open", "shipped", "closed"}:
        raise ValueError("invalid order status")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1 or limit > 100:
        raise ValueError("limit out of bounds")
    orders = [
        {"order_id": f"ORD-{customer_id[-3:]}-{idx}", "status": status}
        for idx in range(1, min(limit, 3) + 1)
    ]
    return {"results": orders, "customer_id": customer_id, "source": "primary"}


def _query_orders_replica(
    customer_id: str,
    status: str = "open",
    limit: int = 10,
) -> dict[str, Any]:
    base = _query_orders(customer_id=customer_id, status=status, limit=limit)
    base["source"] = "replica"
    return base


def _convert_currency(
    amount: float,
    from_currency: str,
    to_currency: str,
) -> dict[str, Any]:
    if isinstance(amount, bool) or not isinstance(amount, (int, float)) or amount <= 0.0:
        raise ValueError("amount must be positive")
    if from_currency not in FX_RATES or to_currency not in FX_RATES:
        raise ValueError("unsupported currency code")
    usd_amount = float(amount) / FX_RATES[from_currency]
    converted = round(usd_amount * FX_RATES[to_currency], 2)
    return {
        "converted": converted,
        "from_currency": from_currency,
        "to_currency": to_currency,
        "source": "primary",
    }


def _convert_currency_cached(
    amount: float,
    from_currency: str,
    to_currency: str,
) -> dict[str, Any]:
    base = _convert_currency(
        amount=amount,
        from_currency=from_currency,
        to_currency=to_currency,
    )
    base["source"] = "cache"
    return base


def _check_inventory(
    sku: str,
    warehouse: str = "us-east",
    min_qty: int = 1,
) -> dict[str, Any]:
    if not isinstance(sku, str) or not sku.startswith("SKU-"):
        raise ValueError("sku must start with SKU-")
    if warehouse not in {"us-east", "us-west", "eu-central"}:
        raise ValueError("invalid warehouse")
    if isinstance(min_qty, bool) or not isinstance(min_qty, int) or min_qty < 1:
        raise ValueError("min_qty must be positive integer")
    return {
        "sku": sku,
        "warehouse": warehouse,
        "available": max(min_qty + 5, 10),
        "source": "primary",
    }


def _check_inventory_snapshot(
    sku: str,
    warehouse: str = "us-east",
    min_qty: int = 1,
) -> dict[str, Any]:
    base = _check_inventory(sku=sku, warehouse=warehouse, min_qty=min_qty)
    base["source"] = "snapshot"
    return base


def _schedule_job(
    job_name: str,
    priority: str = "normal",
    retries: int = 2,
) -> dict[str, Any]:
    if not isinstance(job_name, str) or not job_name.strip():
        raise ValueError("job_name must be non-empty")
    if priority not in {"low", "normal", "high"}:
        raise ValueError("invalid priority")
    if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0 or retries > 5:
        raise ValueError("retries must be between 0 and 5")
    return {
        "job_id": f"JOB-{job_name.strip().upper()[:8]}",
        "priority": priority,
        "retries": retries,
        "status": "scheduled",
        "source": "primary",
    }


def _schedule_job_queue(
    job_name: str,
    priority: str = "normal",
    retries: int = 2,
) -> dict[str, Any]:
    base = _schedule_job(job_name=job_name, priority=priority, retries=retries)
    base["source"] = "queue"
    return base


def _fetch_metrics(
    service: str,
    window_minutes: int = 15,
    metric: str = "latency_p99",
) -> dict[str, Any]:
    if not isinstance(service, str) or not service.strip():
        raise ValueError("service required")
    if (
        isinstance(window_minutes, bool)
        or not isinstance(window_minutes, int)
        or window_minutes < 1
        or window_minutes > 1440
    ):
        raise ValueError("window_minutes out of bounds")
    if metric not in {"latency_p99", "error_rate", "throughput"}:
        raise ValueError("unsupported metric")
    return {
        "service": service,
        "metric": metric,
        "window_minutes": window_minutes,
        "value": 42.5,
        "source": "primary",
    }


def _fetch_metrics_archive(
    service: str,
    window_minutes: int = 15,
    metric: str = "latency_p99",
) -> dict[str, Any]:
    base = _fetch_metrics(service=service, window_minutes=window_minutes, metric=metric)
    base["source"] = "archive"
    return base


def _lookup_customer(customer_id: str, tier: str = "standard") -> dict[str, Any]:
    if (
        not isinstance(customer_id, str)
        or not customer_id.startswith("CUST-")
        or customer_id == "CUST-999"
    ):
        raise ValueError("invalid customer_id")
    if tier not in {"standard", "enterprise"}:
        raise ValueError("invalid tier")
    return {"customer_id": customer_id, "tier": tier, "active": True, "source": "primary"}


def build_benchmark_tools() -> tuple[dict[str, Callable[..., Any]], dict[str, ToolSpec]]:
    tools: dict[str, Callable[..., Any]] = {
        "search_docs": _search_docs,
        "search_docs_cache": _search_docs_cache,
        "calculate_tax": _calculate_tax,
        "calculate_tax_offline": _calculate_tax_offline,
        "query_orders": _query_orders,
        "query_orders_replica": _query_orders_replica,
        "convert_currency": _convert_currency,
        "convert_currency_cached": _convert_currency_cached,
        "check_inventory": _check_inventory,
        "check_inventory_snapshot": _check_inventory_snapshot,
        "schedule_job": _schedule_job,
        "schedule_job_queue": _schedule_job_queue,
        "fetch_metrics": _fetch_metrics,
        "fetch_metrics_archive": _fetch_metrics_archive,
        "lookup_customer": _lookup_customer,
    }

    search_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "minLength": 2, "maxLength": 80},
            "top_k": {"type": "integer", "minimum": 1, "maximum": 50},
            "category": {"type": "string", "enum": ["api", "guide", "faq"]},
        },
        "required": ["query"],
        "additionalProperties": False,
    }
    tax_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "amount": {"type": "number", "minimum": 0.0, "maximum": 1000000.0},
            "region": {"type": "string", "enum": ["CA", "NY", "TX", "WA", "FL"]},
            "currency": {"type": "string", "enum": ["USD", "CAD"]},
        },
        "required": ["amount", "region"],
        "additionalProperties": False,
    }
    orders_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "customer_id": {"type": "string", "pattern": r"^CUST-\d{3}$"},
            "status": {"type": "string", "enum": ["open", "shipped", "closed"]},
            "limit": {"type": "integer", "minimum": 1, "maximum": 100},
        },
        "required": ["customer_id"],
        "additionalProperties": False,
    }
    fx_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "amount": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 1000000.0},
            "from_currency": {"type": "string", "enum": ["USD", "EUR", "GBP", "JPY", "INR"]},
            "to_currency": {"type": "string", "enum": ["USD", "EUR", "GBP", "JPY", "INR"]},
        },
        "required": ["amount", "from_currency", "to_currency"],
        "additionalProperties": False,
    }
    inventory_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "sku": {"type": "string", "pattern": r"^SKU-\d{3}$"},
            "warehouse": {"type": "string", "enum": ["us-east", "us-west", "eu-central"]},
            "min_qty": {"type": "integer", "minimum": 1, "maximum": 1000},
        },
        "required": ["sku"],
        "additionalProperties": False,
    }
    job_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "job_name": {"type": "string", "minLength": 2, "maxLength": 40},
            "priority": {"type": "string", "enum": ["low", "normal", "high"]},
            "retries": {"type": "integer", "minimum": 0, "maximum": 5},
        },
        "required": ["job_name"],
        "additionalProperties": False,
    }
    metrics_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "service": {"type": "string", "minLength": 2},
            "window_minutes": {"type": "integer", "minimum": 1, "maximum": 1440},
            "metric": {"type": "string", "enum": ["latency_p99", "error_rate", "throughput"]},
        },
        "required": ["service"],
        "additionalProperties": False,
    }
    customer_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "customer_id": {"type": "string", "pattern": r"^CUST-\d{3}$"},
            "tier": {"type": "string", "enum": ["standard", "enterprise"]},
        },
        "required": ["customer_id"],
        "additionalProperties": False,
    }

    registry: dict[str, ToolSpec] = {
        "search_docs": ToolSpec(
            name="search_docs",
            description="Search engineering documentation articles",
            input_schema=search_schema,
            keywords=("docs", "documentation", "article", "search"),
        ),
        "search_docs_cache": ToolSpec(
            name="search_docs_cache",
            description="Cached documentation search fallback",
            input_schema=search_schema,
            keywords=("cache", "docs"),
        ),
        "calculate_tax": ToolSpec(
            name="calculate_tax",
            description="Calculate regional sales tax for an invoice",
            input_schema=tax_schema,
            keywords=("tax", "invoice", "sales", "region"),
            arg_validators={"region": lambda r: r != "ZZ"},
        ),
        "calculate_tax_offline": ToolSpec(
            name="calculate_tax_offline",
            description="Offline sales tax table fallback",
            input_schema=tax_schema,
            keywords=("tax", "offline"),
        ),
        "query_orders": ToolSpec(
            name="query_orders",
            description="Query customer orders by status",
            input_schema=orders_schema,
            keywords=("orders", "customer", "shipment"),
        ),
        "query_orders_replica": ToolSpec(
            name="query_orders_replica",
            description="Read replica for customer orders",
            input_schema=orders_schema,
            keywords=("orders", "replica"),
        ),
        "convert_currency": ToolSpec(
            name="convert_currency",
            description="Convert monetary amounts across currencies",
            input_schema=fx_schema,
            keywords=("currency", "convert", "exchange", "fx"),
        ),
        "convert_currency_cached": ToolSpec(
            name="convert_currency_cached",
            description="Cached FX currency conversion fallback",
            input_schema=fx_schema,
            keywords=("currency", "cached"),
        ),
        "check_inventory": ToolSpec(
            name="check_inventory",
            description="Check warehouse inventory stock levels",
            input_schema=inventory_schema,
            keywords=("inventory", "stock", "warehouse", "sku"),
        ),
        "check_inventory_snapshot": ToolSpec(
            name="check_inventory_snapshot",
            description="Snapshot inventory lookup fallback",
            input_schema=inventory_schema,
            keywords=("inventory", "snapshot"),
        ),
        "schedule_job": ToolSpec(
            name="schedule_job",
            description="Schedule background batch jobs",
            input_schema=job_schema,
            keywords=("schedule", "batch", "job", "queue"),
        ),
        "schedule_job_queue": ToolSpec(
            name="schedule_job_queue",
            description="Secondary queue for batch jobs",
            input_schema=job_schema,
            keywords=("queue", "job"),
        ),
        "fetch_metrics": ToolSpec(
            name="fetch_metrics",
            description="Fetch live telemetry metrics for a service",
            input_schema=metrics_schema,
            keywords=("metrics", "telemetry", "latency", "throughput"),
        ),
        "fetch_metrics_archive": ToolSpec(
            name="fetch_metrics_archive",
            description="Archive telemetry fallback",
            input_schema=metrics_schema,
            keywords=("metrics", "archive"),
        ),
        "lookup_customer": ToolSpec(
            name="lookup_customer",
            description="Retrieve customer profile details",
            input_schema=customer_schema,
            keywords=("profile", "account", "tier"),
            arg_validators={"customer_id": lambda cid: cid != "CUST-999"},
        ),
    }
    return tools, registry


def _has_non_empty_results(value: Any) -> bool:
    return isinstance(value, Mapping) and bool(value.get("results"))


def _has_key(key: str) -> Callable[[Any], bool]:
    def check(value: Any) -> bool:
        return isinstance(value, Mapping) and key in value and value[key] is not None

    return check


def _loop_query_broadened(original_query: str) -> Callable[[Any], bool]:
    def check(value: Any) -> bool:
        return (
            isinstance(value, Mapping)
            and bool(value.get("results"))
            and value.get("query") != original_query
        )

    return check


def _loop_source_switched(value: Any) -> bool:
    return (
        isinstance(value, Mapping)
        and value.get("source") is not None
        and value.get("source") != "primary"
    )


def build_default_tasks() -> list[BenchmarkTask]:
    tasks: list[BenchmarkTask] = []

    clean_templates: list[tuple[str, str, dict[str, Any], Callable[[Any], bool]]] = [
        (
            "search_docs",
            "search docs for oauth guide",
            {"query": "oauth", "top_k": 3},
            _has_non_empty_results,
        ),
        (
            "calculate_tax",
            "calculate sales tax for CA invoice",
            {"amount": 120.0, "region": "CA"},
            _has_key("total"),
        ),
        (
            "query_orders",
            "query open customer orders",
            {"customer_id": "CUST-101", "status": "open", "limit": 5},
            _has_non_empty_results,
        ),
        (
            "convert_currency",
            "convert currency USD to EUR",
            {"amount": 50.0, "from_currency": "USD", "to_currency": "EUR"},
            _has_key("converted"),
        ),
        (
            "check_inventory",
            "check warehouse inventory stock",
            {"sku": "SKU-201", "warehouse": "us-east", "min_qty": 2},
            _has_key("available"),
        ),
        (
            "schedule_job",
            "schedule nightly backup batch job",
            {"job_name": "backup", "priority": "high", "retries": 2},
            _has_key("job_id"),
        ),
        (
            "fetch_metrics",
            "fetch service latency telemetry metrics",
            {"service": "auth-api", "window_minutes": 30, "metric": "latency_p99"},
            _has_key("value"),
        ),
        (
            "lookup_customer",
            "lookup enterprise customer profile",
            {"customer_id": "CUST-202", "tier": "enterprise"},
            _has_key("active"),
        ),
        (
            "search_docs",
            "search api documentation for webhooks",
            {"query": "webhooks", "top_k": 2, "category": "api"},
            _has_non_empty_results,
        ),
        (
            "calculate_tax",
            "calculate sales tax for NY invoice",
            {"amount": 250.0, "region": "NY"},
            _has_key("total"),
        ),
        (
            "convert_currency",
            "convert currency GBP to JPY",
            {"amount": 80.0, "from_currency": "GBP", "to_currency": "JPY"},
            _has_key("converted"),
        ),
        (
            "check_inventory",
            "check eu-central inventory stock",
            {"sku": "SKU-305", "warehouse": "eu-central", "min_qty": 4},
            _has_key("available"),
        ),
    ]
    for idx, (tool_name, prompt, args, validator) in enumerate(clean_templates, start=1):
        tasks.append(
            BenchmarkTask(
                task_id=f"clean_{idx:03d}",
                category="clean",
                prompt=prompt,
                expected_tool=tool_name,
                expected_arguments=args,
                fault=FaultSpec(failure_type=None),
                validator=validator,
            )
        )

    schema_specs: list[
        tuple[str, str, dict[str, Any], FaultSpec, Callable[[Any], bool], tuple[str, ...] | None]
    ] = [
        (
            "search_docs",
            "search docs oauth",
            {"query": "oauth", "top_k": 5},
            FaultSpec(FailureType.SCHEMA_VIOLATION, "typo_key", corrupt_field="query"),
            _has_non_empty_results,
            None,
        ),
        (
            "search_docs",
            "search docs caching",
            {"query": "caching", "top_k": 8},
            FaultSpec(FailureType.SCHEMA_VIOLATION, "stringified_type", corrupt_field="top_k"),
            _has_non_empty_results,
            None,
        ),
        (
            "search_docs",
            "search docs retries",
            {"query": "retries", "top_k": 4},
            FaultSpec(FailureType.SCHEMA_VIOLATION, "extra_field"),
            _has_non_empty_results,
            None,
        ),
        (
            "search_docs",
            "search docs tracing",
            {"query": "tracing", "top_k": 6},
            FaultSpec(
                FailureType.SCHEMA_VIOLATION, "combined_typo_and_type", corrupt_field="top_k"
            ),
            _has_non_empty_results,
            None,
        ),
        (
            "calculate_tax",
            "calculate tax CA",
            {"amount": 100.0, "region": "CA"},
            FaultSpec(FailureType.SCHEMA_VIOLATION, "stringified_type", corrupt_field="amount"),
            _has_key("total"),
            None,
        ),
        (
            "calculate_tax",
            "calculate tax NY",
            {"amount": 200.0, "region": "NY"},
            FaultSpec(FailureType.SCHEMA_VIOLATION, "typo_key", corrupt_field="region"),
            _has_key("total"),
            None,
        ),
        (
            "calculate_tax",
            "calculate tax TX",
            {"amount": 75.5, "region": "TX"},
            FaultSpec(FailureType.SCHEMA_VIOLATION, "extra_field"),
            _has_key("total"),
            None,
        ),
        (
            "query_orders",
            "query orders CUST-110",
            {"customer_id": "CUST-110", "limit": 5},
            FaultSpec(FailureType.SCHEMA_VIOLATION, "stringified_type", corrupt_field="limit"),
            _has_non_empty_results,
            None,
        ),
        (
            "query_orders",
            "query orders CUST-111",
            {"customer_id": "CUST-111", "limit": 12},
            FaultSpec(FailureType.SCHEMA_VIOLATION, "typo_key", corrupt_field="customer_id"),
            _has_non_empty_results,
            None,
        ),
        (
            "query_orders",
            "query orders CUST-112",
            {"customer_id": "CUST-112", "limit": 7},
            FaultSpec(
                FailureType.SCHEMA_VIOLATION, "combined_typo_and_type", corrupt_field="limit"
            ),
            _has_non_empty_results,
            None,
        ),
        (
            "convert_currency",
            "convert USD to EUR",
            {"amount": 40.0, "from_currency": "USD", "to_currency": "EUR"},
            FaultSpec(FailureType.SCHEMA_VIOLATION, "stringified_type", corrupt_field="amount"),
            _has_key("converted"),
            None,
        ),
        (
            "convert_currency",
            "convert EUR to GBP",
            {"amount": 95.0, "from_currency": "EUR", "to_currency": "GBP"},
            FaultSpec(FailureType.SCHEMA_VIOLATION, "extra_field"),
            _has_key("converted"),
            None,
        ),
        (
            "check_inventory",
            "check inventory SKU-401",
            {"sku": "SKU-401", "min_qty": 3},
            FaultSpec(FailureType.SCHEMA_VIOLATION, "stringified_type", corrupt_field="min_qty"),
            _has_key("available"),
            None,
        ),
        (
            "check_inventory",
            "check inventory SKU-402",
            {"sku": "SKU-402", "warehouse": "us-west", "min_qty": 2},
            FaultSpec(FailureType.SCHEMA_VIOLATION, "typo_key", corrupt_field="warehouse"),
            _has_key("available"),
            None,
        ),
        (
            "schedule_job",
            "schedule job etl_sync",
            {"job_name": "etl_sync", "retries": 3},
            FaultSpec(FailureType.SCHEMA_VIOLATION, "stringified_type", corrupt_field="retries"),
            _has_key("job_id"),
            None,
        ),
        (
            "schedule_job",
            "schedule job index_build",
            {"job_name": "index_build", "priority": "high"},
            FaultSpec(FailureType.SCHEMA_VIOLATION, "extra_field"),
            _has_key("job_id"),
            None,
        ),
        (
            "fetch_metrics",
            "fetch metrics billing",
            {"service": "billing", "window_minutes": 60},
            FaultSpec(
                FailureType.SCHEMA_VIOLATION, "stringified_type", corrupt_field="window_minutes"
            ),
            _has_key("value"),
            None,
        ),
        (
            "fetch_metrics",
            "fetch metrics search",
            {"service": "search", "window_minutes": 15},
            FaultSpec(FailureType.SCHEMA_VIOLATION, "typo_key", corrupt_field="service"),
            _has_key("value"),
            None,
        ),
        (
            "lookup_customer",
            "lookup customer missing id",
            {"customer_id": "CUST-501"},
            FaultSpec(
                FailureType.SCHEMA_VIOLATION,
                "missing_required",
                corrupt_field="customer_id",
                unrecoverable=True,
            ),
            _has_key("active"),
            ("lookup_customer",),
        ),
        (
            "lookup_customer",
            "lookup customer missing id enterprise",
            {"customer_id": "CUST-502", "tier": "enterprise"},
            FaultSpec(
                FailureType.SCHEMA_VIOLATION,
                "missing_required",
                corrupt_field="customer_id",
                unrecoverable=True,
            ),
            _has_key("active"),
            ("lookup_customer",),
        ),
    ]
    for idx, (tool_name, prompt, args, fault, validator, iso) in enumerate(schema_specs, start=1):
        tasks.append(
            BenchmarkTask(
                task_id=f"schema_{idx:03d}",
                category=FailureType.SCHEMA_VIOLATION.value,
                prompt=prompt,
                expected_tool=tool_name,
                expected_arguments=args,
                fault=fault,
                validator=validator,
                isolated_tools=iso,
            )
        )

    wrong_tool_specs: list[
        tuple[str, str, dict[str, Any], FaultSpec, Callable[[Any], bool], tuple[str, ...] | None]
    ] = [
        (
            "search_docs",
            "search documentation for oauth",
            {"query": "oauth", "top_k": 3},
            FaultSpec(FailureType.WRONG_TOOL, "typo", wrong_tool_name="serach_docs"),
            _has_non_empty_results,
            None,
        ),
        (
            "search_docs",
            "search docs articles for grpc",
            {"query": "grpc", "top_k": 4},
            FaultSpec(FailureType.WRONG_TOOL, "typo", wrong_tool_name="search_doc"),
            _has_non_empty_results,
            None,
        ),
        (
            "calculate_tax",
            "calculate regional invoice sales tax",
            {"amount": 150.0, "region": "CA"},
            FaultSpec(FailureType.WRONG_TOOL, "typo", wrong_tool_name="calcualte_tax"),
            _has_key("total"),
            None,
        ),
        (
            "calculate_tax",
            "calculate regional sales tax invoice",
            {"amount": 85.0, "region": "NY"},
            FaultSpec(FailureType.WRONG_TOOL, "typo", wrong_tool_name="calculate_txa"),
            _has_key("total"),
            None,
        ),
        (
            "query_orders",
            "query customer orders shipment",
            {"customer_id": "CUST-201", "status": "open"},
            FaultSpec(FailureType.WRONG_TOOL, "typo", wrong_tool_name="qurey_orders"),
            _has_non_empty_results,
            None,
        ),
        (
            "query_orders",
            "query customer orders list",
            {"customer_id": "CUST-202", "status": "shipped"},
            FaultSpec(FailureType.WRONG_TOOL, "typo", wrong_tool_name="query_order"),
            _has_non_empty_results,
            None,
        ),
        (
            "convert_currency",
            "convert exchange currency fx USD to EUR",
            {"amount": 60.0, "from_currency": "USD", "to_currency": "EUR"},
            FaultSpec(FailureType.WRONG_TOOL, "typo", wrong_tool_name="convret_currency"),
            _has_key("converted"),
            None,
        ),
        (
            "convert_currency",
            "convert currency exchange GBP to USD",
            {"amount": 45.0, "from_currency": "GBP", "to_currency": "USD"},
            FaultSpec(FailureType.WRONG_TOOL, "typo", wrong_tool_name="convert_curreny"),
            _has_key("converted"),
            None,
        ),
        (
            "check_inventory",
            "check warehouse inventory sku stock",
            {"sku": "SKU-301", "warehouse": "us-east"},
            FaultSpec(FailureType.WRONG_TOOL, "typo", wrong_tool_name="chekc_inventory"),
            _has_key("available"),
            None,
        ),
        (
            "check_inventory",
            "check inventory warehouse stock",
            {"sku": "SKU-302", "warehouse": "us-west"},
            FaultSpec(FailureType.WRONG_TOOL, "typo", wrong_tool_name="check_inventroy"),
            _has_key("available"),
            None,
        ),
        (
            "schedule_job",
            "schedule batch background job",
            {"job_name": "cleanup", "priority": "normal"},
            FaultSpec(FailureType.WRONG_TOOL, "typo", wrong_tool_name="schedlue_job"),
            _has_key("job_id"),
            None,
        ),
        (
            "schedule_job",
            "schedule batch job queue",
            {"job_name": "digest", "priority": "high"},
            FaultSpec(FailureType.WRONG_TOOL, "typo", wrong_tool_name="schedule_jbo"),
            _has_key("job_id"),
            None,
        ),
        (
            "fetch_metrics",
            "fetch service telemetry latency metrics",
            {"service": "gateway", "metric": "latency_p99"},
            FaultSpec(FailureType.WRONG_TOOL, "typo", wrong_tool_name="fecth_metrics"),
            _has_key("value"),
            None,
        ),
        (
            "fetch_metrics",
            "fetch throughput telemetry metrics",
            {"service": "worker", "metric": "throughput"},
            FaultSpec(FailureType.WRONG_TOOL, "typo", wrong_tool_name="fetch_metrcis"),
            _has_key("value"),
            None,
        ),
        (
            "lookup_customer",
            "lookup customer account profile tier",
            {"customer_id": "CUST-301", "tier": "enterprise"},
            FaultSpec(FailureType.WRONG_TOOL, "typo", wrong_tool_name="looukup_customer"),
            _has_key("active"),
            None,
        ),
        (
            "calculate_tax",
            "calculate regional sales tax invoice",
            {"amount": 300.0, "region": "TX"},
            FaultSpec(FailureType.WRONG_TOOL, "intent_mismatch", wrong_tool_name="lookup_customer"),
            _has_key("total"),
            ("calculate_tax", "lookup_customer"),
        ),
        (
            "search_docs",
            "search documentation article manual",
            {"query": "tls", "top_k": 3},
            FaultSpec(FailureType.WRONG_TOOL, "intent_mismatch", wrong_tool_name="schedule_job"),
            _has_non_empty_results,
            ("search_docs", "schedule_job"),
        ),
        (
            "convert_currency",
            "convert currency exchange fx rate",
            {"amount": 120.0, "from_currency": "USD", "to_currency": "JPY"},
            FaultSpec(FailureType.WRONG_TOOL, "intent_mismatch", wrong_tool_name="fetch_metrics"),
            _has_key("converted"),
            ("convert_currency", "fetch_metrics"),
        ),
        (
            "lookup_customer",
            "arbitrary request alpha",
            {"customer_id": "CUST-309"},
            FaultSpec(
                FailureType.WRONG_TOOL,
                "unmapped",
                wrong_tool_name="zzz_unknown_omega",
                unrecoverable=True,
            ),
            _has_key("active"),
            ("schedule_job",),
        ),
        (
            "lookup_customer",
            "arbitrary request beta",
            {"customer_id": "CUST-310"},
            FaultSpec(
                FailureType.WRONG_TOOL,
                "unmapped",
                wrong_tool_name="qqq_nonexistent_xyz",
                unrecoverable=True,
            ),
            _has_key("active"),
            ("schedule_job",),
        ),
    ]
    for idx, (tool_name, prompt, args, fault, validator, iso) in enumerate(
        wrong_tool_specs, start=1
    ):
        tasks.append(
            BenchmarkTask(
                task_id=f"wrong_tool_{idx:03d}",
                category=FailureType.WRONG_TOOL.value,
                prompt=prompt,
                expected_tool=tool_name,
                expected_arguments=args,
                fault=fault,
                validator=validator,
                isolated_tools=iso,
            )
        )

    bad_args_specs: list[
        tuple[str, str, dict[str, Any], FaultSpec, Callable[[Any], bool], tuple[str, ...] | None]
    ] = [
        (
            "search_docs",
            "search docs observability",
            {"query": "observability", "top_k": 5},
            FaultSpec(FailureType.BAD_ARGS, "below_min", corrupt_field="top_k", corrupt_value=-3),
            _has_non_empty_results,
            None,
        ),
        (
            "search_docs",
            "search docs pipelines",
            {"query": "pipelines", "top_k": 5},
            FaultSpec(FailureType.BAD_ARGS, "above_max", corrupt_field="top_k", corrupt_value=500),
            _has_non_empty_results,
            None,
        ),
        (
            "search_docs",
            "search docs schemas",
            {"query": "schemas", "category": "api"},
            FaultSpec(
                FailureType.BAD_ARGS, "enum_case", corrupt_field="category", corrupt_value="API"
            ),
            _has_non_empty_results,
            None,
        ),
        (
            "search_docs",
            "search docs retry policy",
            {"query": "retry policy", "top_k": 3},
            FaultSpec(
                FailureType.BAD_ARGS, "placeholder", corrupt_field="query", corrupt_value="<TODO>"
            ),
            _has_non_empty_results,
            None,
        ),
        (
            "search_docs",
            "search docs rate limiting",
            {"query": "rate limiting", "top_k": 3},
            FaultSpec(FailureType.BAD_ARGS, "blank", corrupt_field="query", corrupt_value="   "),
            _has_non_empty_results,
            None,
        ),
        (
            "calculate_tax",
            "calculate tax amount",
            {"amount": 90.0, "region": "CA"},
            FaultSpec(
                FailureType.BAD_ARGS, "negative", corrupt_field="amount", corrupt_value=-25.0
            ),
            _has_key("total"),
            None,
        ),
        (
            "calculate_tax",
            "calculate tax region typo",
            {"amount": 110.0, "region": "NY"},
            FaultSpec(
                FailureType.BAD_ARGS, "enum_case", corrupt_field="region", corrupt_value="ny"
            ),
            _has_key("total"),
            None,
        ),
        (
            "calculate_tax",
            "calculate tax nan",
            {"amount": 50.0, "region": "TX"},
            FaultSpec(
                FailureType.BAD_ARGS, "nan", corrupt_field="amount", corrupt_value=float("nan")
            ),
            _has_key("total"),
            None,
        ),
        (
            "query_orders",
            "query orders negative limit",
            {"customer_id": "CUST-401", "limit": 5},
            FaultSpec(FailureType.BAD_ARGS, "below_min", corrupt_field="limit", corrupt_value=0),
            _has_non_empty_results,
            None,
        ),
        (
            "query_orders",
            "query orders bad enum",
            {"customer_id": "CUST-402", "status": "shipped"},
            FaultSpec(
                FailureType.BAD_ARGS, "enum_case", corrupt_field="status", corrupt_value="SHIPPED"
            ),
            _has_non_empty_results,
            None,
        ),
        (
            "query_orders",
            "query orders huge limit",
            {"customer_id": "CUST-403", "limit": 10},
            FaultSpec(FailureType.BAD_ARGS, "above_max", corrupt_field="limit", corrupt_value=9999),
            _has_non_empty_results,
            None,
        ),
        (
            "convert_currency",
            "convert currency zero amount",
            {"amount": 20.0, "from_currency": "USD", "to_currency": "EUR"},
            FaultSpec(
                FailureType.BAD_ARGS, "exclusive_min", corrupt_field="amount", corrupt_value=0.0
            ),
            _has_key("converted"),
            None,
        ),
        (
            "convert_currency",
            "convert currency lower code",
            {"amount": 75.0, "from_currency": "USD", "to_currency": "EUR"},
            FaultSpec(
                FailureType.BAD_ARGS, "enum_case", corrupt_field="to_currency", corrupt_value="eur"
            ),
            _has_key("converted"),
            None,
        ),
        (
            "check_inventory",
            "check inventory negative qty",
            {"sku": "SKU-501", "min_qty": 2},
            FaultSpec(FailureType.BAD_ARGS, "below_min", corrupt_field="min_qty", corrupt_value=-4),
            _has_key("available"),
            None,
        ),
        (
            "check_inventory",
            "check inventory enum typo",
            {"sku": "SKU-502", "warehouse": "us-east"},
            FaultSpec(
                FailureType.BAD_ARGS, "enum_typo", corrupt_field="warehouse", corrupt_value="us-eas"
            ),
            _has_key("available"),
            None,
        ),
        (
            "schedule_job",
            "schedule job excessive retries",
            {"job_name": "vacuum", "retries": 2},
            FaultSpec(FailureType.BAD_ARGS, "above_max", corrupt_field="retries", corrupt_value=42),
            _has_key("job_id"),
            None,
        ),
        (
            "schedule_job",
            "schedule job bad priority",
            {"job_name": "rollup", "priority": "high"},
            FaultSpec(
                FailureType.BAD_ARGS, "enum_case", corrupt_field="priority", corrupt_value="HIGH"
            ),
            _has_key("job_id"),
            None,
        ),
        (
            "fetch_metrics",
            "fetch metrics bad window",
            {"service": "ingest", "window_minutes": 15},
            FaultSpec(
                FailureType.BAD_ARGS,
                "above_max",
                corrupt_field="window_minutes",
                corrupt_value=50000,
            ),
            _has_key("value"),
            None,
        ),
        (
            "lookup_customer",
            "lookup banned customer",
            {"customer_id": "CUST-999"},
            FaultSpec(
                FailureType.BAD_ARGS,
                "validator_reject",
                corrupt_field="customer_id",
                corrupt_value="CUST-999",
                unrecoverable=True,
            ),
            _has_key("active"),
            ("lookup_customer",),
        ),
        (
            "lookup_customer",
            "lookup invalid pattern id",
            {"customer_id": "CUST-100"},
            FaultSpec(
                FailureType.BAD_ARGS,
                "pattern_fail",
                corrupt_field="customer_id",
                corrupt_value="INVALID-ID",
                unrecoverable=True,
            ),
            _has_key("active"),
            ("lookup_customer",),
        ),
    ]
    for idx, (tool_name, prompt, args, fault, validator, iso) in enumerate(bad_args_specs, start=1):
        tasks.append(
            BenchmarkTask(
                task_id=f"bad_args_{idx:03d}",
                category=FailureType.BAD_ARGS.value,
                prompt=prompt,
                expected_tool=tool_name,
                expected_arguments=args,
                fault=fault,
                validator=validator,
                isolated_tools=iso,
            )
        )

    timeout_templates: list[tuple[str, str, dict[str, Any], FaultSpec, Callable[[Any], bool]]] = [
        (
            "search_docs",
            "search docs latency",
            {"query": "latency", "top_k": 3},
            FaultSpec(FailureType.TIMEOUT, "transient_1", transient_failures=1),
            _has_non_empty_results,
        ),
        (
            "calculate_tax",
            "calculate tax WA",
            {"amount": 210.0, "region": "WA"},
            FaultSpec(FailureType.TIMEOUT, "transient_1", transient_failures=1),
            _has_key("total"),
        ),
        (
            "query_orders",
            "query orders CUST-601",
            {"customer_id": "CUST-601", "limit": 5},
            FaultSpec(FailureType.TIMEOUT, "transient_1", transient_failures=1),
            _has_non_empty_results,
        ),
        (
            "convert_currency",
            "convert USD to INR",
            {"amount": 100.0, "from_currency": "USD", "to_currency": "INR"},
            FaultSpec(FailureType.TIMEOUT, "transient_1", transient_failures=1),
            _has_key("converted"),
        ),
        (
            "check_inventory",
            "check inventory SKU-601",
            {"sku": "SKU-601", "warehouse": "us-east"},
            FaultSpec(FailureType.TIMEOUT, "transient_1", transient_failures=1),
            _has_key("available"),
        ),
        (
            "schedule_job",
            "schedule job archive",
            {"job_name": "archive", "priority": "low"},
            FaultSpec(FailureType.TIMEOUT, "transient_1", transient_failures=1),
            _has_key("job_id"),
        ),
        (
            "fetch_metrics",
            "fetch metrics checkout",
            {"service": "checkout", "window_minutes": 10},
            FaultSpec(FailureType.TIMEOUT, "transient_1", transient_failures=1),
            _has_key("value"),
        ),
        (
            "lookup_customer",
            "lookup customer CUST-602",
            {"customer_id": "CUST-602"},
            FaultSpec(FailureType.TIMEOUT, "transient_1", transient_failures=1),
            _has_key("active"),
        ),
        (
            "search_docs",
            "search docs backoff",
            {"query": "backoff", "top_k": 4},
            FaultSpec(FailureType.TIMEOUT, "transient_2", transient_failures=2),
            _has_non_empty_results,
        ),
        (
            "calculate_tax",
            "calculate tax FL",
            {"amount": 330.0, "region": "FL"},
            FaultSpec(FailureType.TIMEOUT, "transient_2", transient_failures=2),
            _has_key("total"),
        ),
        (
            "query_orders",
            "query orders CUST-603",
            {"customer_id": "CUST-603", "limit": 3},
            FaultSpec(FailureType.TIMEOUT, "transient_2", transient_failures=2),
            _has_non_empty_results,
        ),
        (
            "convert_currency",
            "convert EUR to USD",
            {"amount": 55.0, "from_currency": "EUR", "to_currency": "USD"},
            FaultSpec(FailureType.TIMEOUT, "transient_2", transient_failures=2),
            _has_key("converted"),
        ),
        (
            "search_docs",
            "search docs primary outage",
            {"query": "outage", "top_k": 3},
            FaultSpec(FailureType.TIMEOUT, "primary_down", transient_failures=10),
            _has_non_empty_results,
        ),
        (
            "calculate_tax",
            "calculate tax primary outage",
            {"amount": 175.0, "region": "CA"},
            FaultSpec(FailureType.TIMEOUT, "primary_down", transient_failures=10),
            _has_key("total"),
        ),
        (
            "query_orders",
            "query orders primary outage",
            {"customer_id": "CUST-604", "limit": 4},
            FaultSpec(FailureType.TIMEOUT, "primary_down", transient_failures=10),
            _has_non_empty_results,
        ),
        (
            "convert_currency",
            "convert fx primary outage",
            {"amount": 90.0, "from_currency": "GBP", "to_currency": "EUR"},
            FaultSpec(FailureType.TIMEOUT, "primary_down", transient_failures=10),
            _has_key("converted"),
        ),
        (
            "check_inventory",
            "check inventory primary outage",
            {"sku": "SKU-605", "warehouse": "us-west"},
            FaultSpec(FailureType.TIMEOUT, "primary_down", transient_failures=10),
            _has_key("available"),
        ),
        (
            "fetch_metrics",
            "fetch metrics primary outage",
            {"service": "payments", "window_minutes": 5},
            FaultSpec(FailureType.TIMEOUT, "primary_down", transient_failures=10),
            _has_key("value"),
        ),
        (
            "search_docs",
            "search docs total outage",
            {"query": "blackout", "top_k": 2},
            FaultSpec(
                FailureType.TIMEOUT,
                "total_outage",
                transient_failures=10,
                fail_fallbacks=True,
                unrecoverable=True,
            ),
            _has_non_empty_results,
        ),
        (
            "fetch_metrics",
            "fetch metrics total outage",
            {"service": "core-db", "window_minutes": 5},
            FaultSpec(
                FailureType.TIMEOUT,
                "total_outage",
                transient_failures=10,
                fail_fallbacks=True,
                unrecoverable=True,
            ),
            _has_key("value"),
        ),
    ]
    for idx, (tool_name, prompt, args, fault, validator) in enumerate(timeout_templates, start=1):
        tasks.append(
            BenchmarkTask(
                task_id=f"timeout_{idx:03d}",
                category=FailureType.TIMEOUT.value,
                prompt=prompt,
                expected_tool=tool_name,
                expected_arguments=args,
                fault=fault,
                validator=validator,
            )
        )

    empty_templates: list[
        tuple[str, str, dict[str, Any], FaultSpec, Callable[[Any], bool], tuple[str, ...] | None]
    ] = [
        (
            "search_docs",
            "search docs transient empty 1",
            {"query": "telemetry", "top_k": 3},
            FaultSpec(FailureType.EMPTY_RESULT, "transient_empty", transient_failures=1),
            _has_non_empty_results,
            None,
        ),
        (
            "search_docs",
            "search docs transient empty 2",
            {"query": "adapters", "top_k": 4},
            FaultSpec(FailureType.EMPTY_RESULT, "null_result", transient_failures=1),
            _has_non_empty_results,
            None,
        ),
        (
            "query_orders",
            "query orders transient empty",
            {"customer_id": "CUST-701", "limit": 5},
            FaultSpec(FailureType.EMPTY_RESULT, "transient_empty", transient_failures=1),
            _has_non_empty_results,
            None,
        ),
        (
            "query_orders",
            "query orders null empty",
            {"customer_id": "CUST-702", "limit": 5},
            FaultSpec(FailureType.EMPTY_RESULT, "null_result", transient_failures=2),
            _has_non_empty_results,
            None,
        ),
        (
            "check_inventory",
            "check inventory transient empty",
            {"sku": "SKU-701", "warehouse": "us-east"},
            FaultSpec(FailureType.EMPTY_RESULT, "null_result", transient_failures=1),
            _has_key("available"),
            None,
        ),
        (
            "fetch_metrics",
            "fetch metrics transient empty",
            {"service": "edge", "window_minutes": 15},
            FaultSpec(FailureType.EMPTY_RESULT, "null_result", transient_failures=1),
            _has_key("value"),
            None,
        ),
        (
            "search_docs",
            "search docs fallback empty 1",
            {"query": "fallback", "top_k": 3},
            FaultSpec(FailureType.EMPTY_RESULT, "primary_empty", transient_failures=10),
            _has_non_empty_results,
            None,
        ),
        (
            "search_docs",
            "search docs fallback empty 2",
            {"query": "recovery", "top_k": 3},
            FaultSpec(FailureType.EMPTY_RESULT, "primary_empty", transient_failures=10),
            _has_non_empty_results,
            None,
        ),
        (
            "query_orders",
            "query orders replica fallback",
            {"customer_id": "CUST-703", "limit": 4},
            FaultSpec(FailureType.EMPTY_RESULT, "primary_empty", transient_failures=10),
            _has_non_empty_results,
            None,
        ),
        (
            "query_orders",
            "query orders replica fallback 2",
            {"customer_id": "CUST-704", "limit": 6},
            FaultSpec(FailureType.EMPTY_RESULT, "primary_empty", transient_failures=10),
            _has_non_empty_results,
            None,
        ),
        (
            "convert_currency",
            "convert currency cache fallback",
            {"amount": 120.0, "from_currency": "USD", "to_currency": "EUR"},
            FaultSpec(FailureType.EMPTY_RESULT, "null_result", transient_failures=10),
            _has_key("converted"),
            None,
        ),
        (
            "check_inventory",
            "check inventory snapshot fallback",
            {"sku": "SKU-702", "warehouse": "eu-central"},
            FaultSpec(FailureType.EMPTY_RESULT, "null_result", transient_failures=10),
            _has_key("available"),
            None,
        ),
        (
            "schedule_job",
            "schedule job queue fallback",
            {"job_name": "reconcile", "priority": "normal"},
            FaultSpec(FailureType.EMPTY_RESULT, "null_result", transient_failures=10),
            _has_key("job_id"),
            None,
        ),
        (
            "fetch_metrics",
            "fetch metrics archive fallback",
            {"service": "router", "window_minutes": 30},
            FaultSpec(FailureType.EMPTY_RESULT, "null_result", transient_failures=10),
            _has_key("value"),
            None,
        ),
        (
            "search_docs",
            "search docs narrow query 1",
            {"query": "kubernetes pod autoscaling", "top_k": 3},
            FaultSpec(FailureType.EMPTY_RESULT, "narrow_query", transient_failures=10),
            _has_non_empty_results,
            ("search_docs",),
        ),
        (
            "search_docs",
            "search docs narrow query 2",
            {"query": "distributed consensus raft", "top_k": 3},
            FaultSpec(FailureType.EMPTY_RESULT, "narrow_query", transient_failures=10),
            _has_non_empty_results,
            ("search_docs",),
        ),
        (
            "search_docs",
            "search docs narrow query 3",
            {"query": "zero trust authentication", "top_k": 3},
            FaultSpec(FailureType.EMPTY_RESULT, "narrow_query", transient_failures=10),
            _has_non_empty_results,
            ("search_docs",),
        ),
        (
            "search_docs",
            "search docs narrow query 4",
            {"query": "vector index quantization", "top_k": 3},
            FaultSpec(FailureType.EMPTY_RESULT, "narrow_query", transient_failures=10),
            _has_non_empty_results,
            ("search_docs",),
        ),
        (
            "lookup_customer",
            "lookup nonexistent customer 1",
            {"customer_id": "CUST-798"},
            FaultSpec(
                FailureType.EMPTY_RESULT,
                "null_result",
                transient_failures=10,
                fail_fallbacks=True,
                unrecoverable=True,
            ),
            _has_key("active"),
            ("lookup_customer",),
        ),
        (
            "lookup_customer",
            "lookup nonexistent customer 2",
            {"customer_id": "CUST-799"},
            FaultSpec(
                FailureType.EMPTY_RESULT,
                "null_result",
                transient_failures=10,
                fail_fallbacks=True,
                unrecoverable=True,
            ),
            _has_key("active"),
            ("lookup_customer",),
        ),
    ]
    for idx, (tool_name, prompt, args, fault, validator, iso) in enumerate(
        empty_templates, start=1
    ):
        tasks.append(
            BenchmarkTask(
                task_id=f"empty_{idx:03d}",
                category=FailureType.EMPTY_RESULT.value,
                prompt=prompt,
                expected_tool=tool_name,
                expected_arguments=args,
                fault=fault,
                validator=validator,
                isolated_tools=iso,
            )
        )

    loop_queries = [
        "distributed trace sampling",
        "grpc deadline propagation",
        "circuit breaker thresholds",
        "token bucket limiter",
        "schema evolution migration",
        "idempotent webhook delivery",
        "dead letter queue",
        "connection pool exhaustion",
        "cache stampede mitigation",
        "canary rollout rollback",
    ]
    for idx, q_text in enumerate(loop_queries, start=1):
        tasks.append(
            BenchmarkTask(
                task_id=f"loop_{idx:03d}",
                category=FailureType.LOOP.value,
                prompt=f"search docs for {q_text}",
                expected_tool="search_docs",
                expected_arguments={"query": q_text, "top_k": 3},
                fault=FaultSpec(FailureType.LOOP, "identical_repeat", prior_loop_repeats=2),
                validator=_loop_query_broadened(q_text),
                isolated_tools=("search_docs",),
            )
        )

    loop_switch_specs: list[tuple[str, str, dict[str, Any], FaultSpec, tuple[str, ...]]] = [
        (
            "calculate_tax",
            "calculate tax loop switch CA",
            {"amount": 100.0, "region": "CA"},
            FaultSpec(FailureType.LOOP, "identical_repeat", prior_loop_repeats=2),
            ("calculate_tax", "calculate_tax_offline"),
        ),
        (
            "calculate_tax",
            "calculate tax loop switch NY",
            {"amount": 200.0, "region": "NY"},
            FaultSpec(FailureType.LOOP, "alternating_cycle", wrong_tool_name="check_inventory"),
            ("calculate_tax", "calculate_tax_offline"),
        ),
        (
            "query_orders",
            "query orders loop switch 1",
            {"customer_id": "CUST-801"},
            FaultSpec(FailureType.LOOP, "identical_repeat", prior_loop_repeats=2),
            ("query_orders", "query_orders_replica"),
        ),
        (
            "query_orders",
            "query orders loop switch 2",
            {"customer_id": "CUST-802"},
            FaultSpec(FailureType.LOOP, "alternating_cycle", wrong_tool_name="check_inventory"),
            ("query_orders", "query_orders_replica"),
        ),
        (
            "convert_currency",
            "convert currency loop switch",
            {"amount": 80.0, "from_currency": "USD", "to_currency": "EUR"},
            FaultSpec(FailureType.LOOP, "identical_repeat", prior_loop_repeats=2),
            ("convert_currency", "convert_currency_cached"),
        ),
        (
            "check_inventory",
            "check inventory loop switch",
            {"sku": "SKU-801"},
            FaultSpec(FailureType.LOOP, "identical_repeat", prior_loop_repeats=2),
            ("check_inventory", "check_inventory_snapshot"),
        ),
        (
            "schedule_job",
            "schedule job loop switch",
            {"job_name": "sync_idx"},
            FaultSpec(FailureType.LOOP, "identical_repeat", prior_loop_repeats=2),
            ("schedule_job", "schedule_job_queue"),
        ),
        (
            "fetch_metrics",
            "fetch metrics loop switch",
            {"service": "edge-gw"},
            FaultSpec(FailureType.LOOP, "alternating_cycle", wrong_tool_name="check_inventory"),
            ("fetch_metrics", "fetch_metrics_archive"),
        ),
    ]
    for offset, (tool_name, prompt, args, fault, iso) in enumerate(loop_switch_specs, start=11):
        tasks.append(
            BenchmarkTask(
                task_id=f"loop_{offset:03d}",
                category=FailureType.LOOP.value,
                prompt=prompt,
                expected_tool=tool_name,
                expected_arguments=args,
                fault=fault,
                validator=_loop_source_switched,
                isolated_tools=iso,
            )
        )

    for offset, cid in ((19, "CUST-898"), (20, "CUST-899")):
        tasks.append(
            BenchmarkTask(
                task_id=f"loop_{offset:03d}",
                category=FailureType.LOOP.value,
                prompt=f"lookup deadlocked customer {cid}",
                expected_tool="lookup_customer",
                expected_arguments={"customer_id": cid},
                fault=FaultSpec(
                    FailureType.LOOP,
                    "deadlock",
                    prior_loop_repeats=2,
                    unrecoverable=True,
                ),
                validator=_loop_source_switched,
                isolated_tools=("lookup_customer",),
            )
        )

    return tasks


class AgentHealBench:
    def __init__(
        self,
        *,
        tasks: Sequence[BenchmarkTask] | None = None,
        llm_config: MockLLMConfig | None = None,
        seed: int = 42,
        suite_name: str = "AgentHeal-Bench v1",
    ) -> None:
        self._tasks: tuple[BenchmarkTask, ...] = (
            tuple(tasks) if tasks is not None else tuple(build_default_tasks())
        )
        self._seed = seed
        self._suite_name = suite_name
        self._llm_config = llm_config if llm_config is not None else MockLLMConfig(seed=seed)

    @property
    def tasks(self) -> tuple[BenchmarkTask, ...]:
        return self._tasks

    def _run_baseline(
        self,
        task: BenchmarkTask,
        tools: Mapping[str, Callable[..., Any]],
        injected_tool: str,
        injected_args: Mapping[str, Any],
    ) -> tuple[bool, float]:
        start_perf = time.perf_counter()
        passed = False
        try:
            if injected_tool in tools:
                result = tools[injected_tool](**injected_args)
                passed = bool(task.validator(result))
        except Exception:
            passed = False
        elapsed_ms = round((time.perf_counter() - start_perf) * 1000.0, 4)
        return passed, elapsed_ms

    def run(
        self,
        *,
        tracer: JsonlTracer | None = None,
        categories: Sequence[str] | None = None,
        limit: int | None = None,
    ) -> BenchmarkReport:
        all_tools, all_registry = build_benchmark_tools()
        injector = FaultInjector(seed=self._seed)

        selected_tasks = list(self._tasks)
        if categories is not None:
            allowed_cats = {cat.lower() for cat in categories}
            selected_tasks = [t for t in selected_tasks if t.category.lower() in allowed_cats]
        if limit is not None:
            selected_tasks = selected_tasks[:limit]

        scripted = {
            task.task_id: LLMToolCall(
                tool_name=task.expected_tool,
                arguments=dict(task.expected_arguments),
                reasoning=f"Plan for {task.task_id}",
            )
            for task in selected_tasks
        }
        mock_llm = MockLLM(config=self._llm_config, scripted_plans=scripted)

        outcomes: list[TaskOutcome] = []
        for task in selected_tasks:
            if task.isolated_tools is not None:
                task_tools = {k: all_tools[k] for k in task.isolated_tools if k in all_tools}
                task_registry = {
                    k: all_registry[k] for k in task.isolated_tools if k in all_registry
                }
            else:
                task_tools = dict(all_tools)
                task_registry = dict(all_registry)

            llm_resp = mock_llm.propose_tool_call(
                task.prompt,
                task_registry,
                task_id=task.task_id,
            )
            injected = injector.inject_call(
                llm_resp.tool_call.tool_name,
                llm_resp.tool_call.arguments,
                task.fault,
            )

            baseline_tools = injector.wrap_tools(task_tools, task.expected_tool, task.fault)
            baseline_passed, baseline_ms = self._run_baseline(
                task,
                baseline_tools,
                injected.tool_name,
                injected.arguments,
            )

            healed_tools = injector.wrap_tools(task_tools, task.expected_tool, task.fault)
            engine = RecoveryEngine(
                policies=[
                    RepairArgs(aliases={"q": "query", "lim": "limit", "amt": "amount"}),
                    RetryBackoff(max_retries=2, base_delay_seconds=0.0),
                    FallbackTool(fallback_map=BENCH_FALLBACK_MAP),
                    Replan(planner=mock_llm.replan_from_failure, max_replans=2),
                    Escalate(raise_error=False, fallback_value=None),
                ],
                tracer=tracer,
                registry=task_registry,
                tools=healed_tools,
                max_recovery_attempts=4,
                sleep_fn=lambda _delay: None,
            )

            heal_start = time.perf_counter()
            if tracer is not None:
                with tracer.trace_run(
                    agent_name=f"bench:{task.task_id}",
                    payload={"task_id": task.task_id, "category": task.category},
                ) as run_ctx:
                    healing_res = engine.execute(
                        injected.tool_name,
                        injected.arguments,
                        intent=task.prompt,
                        history=injected.prior_history,
                        trace_id=run_ctx.trace_id,
                        parent_span_id=run_ctx.span_id,
                        metadata={"task_id": task.task_id, **injected.metadata},
                    )
            else:
                healing_res = engine.execute(
                    injected.tool_name,
                    injected.arguments,
                    intent=task.prompt,
                    history=injected.prior_history,
                    metadata={"task_id": task.task_id, **injected.metadata},
                )
            healed_ms = round((time.perf_counter() - heal_start) * 1000.0, 4)

            healed_passed = bool(healing_res.succeeded and task.validator(healing_res.value))
            fault_injected = task.fault.failure_type is not None
            healed_recovered = bool(fault_injected and not baseline_passed and healed_passed)

            extra_tokens = healing_res.extra_tokens
            extra_prompt_tokens = int(extra_tokens * 0.75)
            extra_completion_tokens = extra_tokens - extra_prompt_tokens
            extra_cost = self._llm_config.compute_cost_usd(
                extra_prompt_tokens,
                extra_completion_tokens,
            )
            healed_tokens = llm_resp.total_tokens + extra_tokens
            healed_cost = round(llm_resp.cost_usd + extra_cost, 8)

            outcomes.append(
                TaskOutcome(
                    task_id=task.task_id,
                    category=task.category,
                    fault_injected=fault_injected,
                    expected_failure_type=task.fault.failure_type,
                    tool_name=task.expected_tool,
                    baseline_passed=baseline_passed,
                    healed_passed=healed_passed,
                    healed_recovered=healed_recovered,
                    escalated=healing_res.escalated,
                    detected_failure_types=tuple(
                        d.failure_type.value for d in healing_res.detections
                    ),
                    policies_used=tuple(a.policy_name for a in healing_res.actions),
                    baseline_tokens=llm_resp.total_tokens,
                    healed_tokens=healed_tokens,
                    extra_tokens=extra_tokens,
                    baseline_cost_usd=llm_resp.cost_usd,
                    healed_cost_usd=healed_cost,
                    extra_cost_usd=extra_cost,
                    baseline_latency_ms=baseline_ms,
                    healed_latency_ms=healed_ms,
                    attempts=healing_res.attempts,
                )
            )

        metrics = compute_metrics(outcomes)
        return BenchmarkReport(
            suite_name=self._suite_name,
            seed=self._seed,
            model_name=self._llm_config.model_name,
            metrics=metrics,
            outcomes=tuple(outcomes),
        )
