from __future__ import annotations

from typing import Any

import pytest

from agentheal.core import FailureDetection, FailureType, Severity, ToolCallRecord, ToolSpec
from agentheal.recovery import (
    Escalate,
    FallbackTool,
    RecoveryContext,
    RecoveryDecision,
    RecoveryStrategy,
    RepairArgs,
    Replan,
    RetryBackoff,
)


def _search_spec() -> ToolSpec:
    return ToolSpec(
        name="search_docs",
        input_schema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "minLength": 1, "maxLength": 20},
                "limit": {"type": "integer", "minimum": 1, "maximum": 50},
                "ratio": {"type": "number", "exclusiveMinimum": 0.0, "exclusiveMaximum": 1.0},
                "strict": {"type": "boolean"},
                "mode": {"type": "string", "enum": ["fast", "deep", "hybrid"]},
                "tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "uniqueItems": True,
                    "maxItems": 2,
                },
                "filters": {"type": "object"},
                "opt_count": {"type": ["integer", "null"]},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    )


def _make_detection(
    failure_type: FailureType,
    tool_name: str = "search_docs",
    details: dict[str, Any] | None = None,
) -> FailureDetection:
    return FailureDetection(
        failure_type=failure_type,
        detector_name="TestDetector",
        tool_name=tool_name,
        call_id="call_test_1",
        message=f"Simulated {failure_type.value}",
        severity=Severity.HIGH,
        details=details or {},
    )


def test_repair_args_aliases_typos_coercion_and_constraints() -> None:
    spec = _search_spec()
    policy = RepairArgs(
        defaults={"query": "default query"},
        aliases={"lim": "limit"},
    )

    rec = ToolCallRecord(
        tool_name="search_docs",
        arguments={
            "qurey": "  oauth2 authentication token guide  ",
            "lim": "25.0",
            "ratio": "1.0",
            "strict": "true",
            "mode": "HYBRD",
            "tags": "auth, auth, security, extra",
            "filters": '{"env":"prod"}',
            "opt_count": "7",
            "unknown_extra": 999,
        },
    )
    ctx = RecoveryContext(
        record=rec,
        detection=_make_detection(FailureType.SCHEMA_VIOLATION),
        registry={"search_docs": spec},
    )
    action = policy.recover(ctx)
    assert action.decision is RecoveryDecision.RETRY_WITH_ARGS
    assert action.strategy is RecoveryStrategy.REPAIR_ARGS
    assert action.arguments is not None
    assert action.arguments["query"] == "oauth2 authenticatio"
    assert action.arguments["limit"] == 25
    assert action.arguments["ratio"] < 1.0
    assert action.arguments["strict"] is True
    assert action.arguments["mode"] == "hybrid"
    assert action.arguments["tags"] == ["auth", "security"]
    assert action.arguments["filters"] == {"env": "prod"}
    assert action.arguments["opt_count"] == 7
    assert "unknown_extra" not in action.arguments
    assert action.to_dict()["strategy"] == "repair_args"


def test_repair_args_defaults_bounds_non_finite_and_skip() -> None:
    spec = _search_spec()
    policy = RepairArgs(
        custom_repairer=lambda _ctx, args: (
            {**args, "limit": 10} if args.get("limit") == 999 else None
        )
    )

    missing_rec = ToolCallRecord(
        tool_name="search_docs",
        arguments={"limit": -5, "ratio": float("nan")},
        intent="oauth login",
    )
    ctx = RecoveryContext(
        record=missing_rec,
        detection=_make_detection(FailureType.BAD_ARGS),
        registry={"search_docs": spec},
    )
    action = policy.recover(ctx)
    assert action.decision is RecoveryDecision.RETRY_WITH_ARGS
    assert action.arguments is not None
    assert action.arguments["query"] == "oauth login"
    assert action.arguments["limit"] == 1
    assert action.arguments["ratio"] > 0.0

    placeholder_rec = ToolCallRecord(
        tool_name="search_docs",
        arguments={"query": "<TODO>", "limit": 999},
        intent="fallback intent",
    )
    placeholder_ctx = RecoveryContext(
        record=placeholder_rec,
        detection=_make_detection(FailureType.BAD_ARGS),
        registry={"search_docs": spec},
    )
    placeholder_action = policy.recover(placeholder_ctx)
    assert placeholder_action.arguments is not None
    assert placeholder_action.arguments["query"] == "fallback intent"
    assert placeholder_action.arguments["limit"] == 50

    unhandled_ctx = RecoveryContext(
        record=ToolCallRecord(tool_name="search_docs", arguments={"query": "ok"}),
        detection=_make_detection(FailureType.TIMEOUT),
        registry={"search_docs": spec},
    )
    assert policy.recover(unhandled_ctx).decision is RecoveryDecision.SKIP

    no_change_ctx = RecoveryContext(
        record=ToolCallRecord(tool_name="search_docs", arguments={"query": "ok", "limit": 5}),
        detection=_make_detection(FailureType.BAD_ARGS),
        registry={"search_docs": spec},
    )
    assert policy.recover(no_change_ctx).decision is RecoveryDecision.SKIP


def test_retry_backoff_schedule_jitter_and_exhaustion() -> None:
    with pytest.raises(ValueError, match="max_retries"):
        RetryBackoff(max_retries=0)
    with pytest.raises(ValueError, match="base_delay_seconds"):
        RetryBackoff(base_delay_seconds=-1.0)
    with pytest.raises(ValueError, match="backoff_factor"):
        RetryBackoff(backoff_factor=0.5)

    policy = RetryBackoff(
        max_retries=2,
        base_delay_seconds=0.1,
        backoff_factor=2.0,
        max_delay_seconds=0.15,
    )
    rec = ToolCallRecord(tool_name="api_call", arguments={"id": 1})

    ctx1 = RecoveryContext(
        record=rec,
        detection=_make_detection(FailureType.TIMEOUT, "api_call"),
        metadata={"retry_backoff_count": 0},
    )
    act1 = policy.recover(ctx1)
    assert act1.decision is RecoveryDecision.RETRY_WITH_ARGS
    assert act1.delay_seconds == 0.1

    ctx2 = RecoveryContext(
        record=rec,
        detection=_make_detection(FailureType.TIMEOUT, "api_call"),
        metadata={"retry_backoff_count": 1},
    )
    act2 = policy.recover(ctx2)
    assert act2.decision is RecoveryDecision.RETRY_WITH_ARGS
    assert act2.delay_seconds == 0.15

    ctx3 = RecoveryContext(
        record=rec,
        detection=_make_detection(FailureType.TIMEOUT, "api_call"),
        metadata={"retry_backoff_count": 2},
    )
    assert policy.recover(ctx3).decision is RecoveryDecision.SKIP

    jitter_policy = RetryBackoff(base_delay_seconds=0.2, jitter_ratio=0.5)
    d_a = jitter_policy.compute_delay(1, "call_fixed")
    d_b = jitter_policy.compute_delay(1, "call_fixed")
    assert d_a == d_b
    assert 0.2 <= d_a <= 0.3


def test_fallback_tool_map_suggestions_and_arg_adapters() -> None:
    backup_spec = ToolSpec(
        name="backup_search",
        input_schema={
            "type": "object",
            "properties": {"q": {"type": "string"}},
            "required": ["q"],
            "additionalProperties": False,
        },
    )
    policy = FallbackTool(
        fallback_map={"primary_search": ["backup_search", "cache_search"]},
        arg_adapters={
            ("primary_search", "backup_search"): lambda args: {"q": args.get("query", "")}
        },
    )
    rec = ToolCallRecord(tool_name="primary_search", arguments={"query": "agents", "limit": 5})
    ctx = RecoveryContext(
        record=rec,
        detection=_make_detection(FailureType.TIMEOUT, "primary_search"),
        registry={"backup_search": backup_spec, "cache_search": ToolSpec(name="cache_search")},
    )
    act = policy.recover(ctx)
    assert act.decision is RecoveryDecision.SWITCH_TOOL
    assert act.tool_name == "backup_search"
    assert act.arguments == {"q": "agents"}

    ctx_second = RecoveryContext(
        record=rec,
        detection=_make_detection(FailureType.TIMEOUT, "primary_search"),
        registry={"backup_search": backup_spec, "cache_search": ToolSpec(name="cache_search")},
        metadata={"attempted_tools": ("primary_search", "backup_search")},
    )
    act_second = policy.recover(ctx_second)
    assert act_second.tool_name == "cache_search"

    wrong_tool_ctx = RecoveryContext(
        record=ToolCallRecord(tool_name="serach_docs", arguments={"query": "x", "extra": 1}),
        detection=_make_detection(
            FailureType.WRONG_TOOL,
            "serach_docs",
            details={"suggested_tools": ["search_docs"]},
        ),
        registry={"search_docs": _search_spec()},
    )
    suggested_act = policy.recover(wrong_tool_ctx)
    assert suggested_act.decision is RecoveryDecision.SWITCH_TOOL
    assert suggested_act.tool_name == "search_docs"
    assert suggested_act.arguments == {"query": "x"}

    exhausted_ctx = RecoveryContext(
        record=rec,
        detection=_make_detection(FailureType.TIMEOUT, "primary_search"),
        registry={"backup_search": backup_spec},
        metadata={"attempted_tools": ("primary_search", "backup_search")},
    )
    assert policy.recover(exhausted_ctx).decision is RecoveryDecision.SKIP


def test_replan_custom_and_deterministic_strategies() -> None:
    with pytest.raises(ValueError, match="max_replans"):
        Replan(max_replans=0)

    custom_policy = Replan(
        planner=lambda ctx: ("alt_tool", {"query": f"broad:{ctx.record.arguments.get('query')}"}),
        max_replans=2,
    )
    rec = ToolCallRecord(tool_name="search_docs", arguments={"query": "rare phrase"})
    ctx = RecoveryContext(
        record=rec,
        detection=_make_detection(FailureType.LOOP),
        history=(rec,),
        metadata={"replan_count": 0},
    )
    act = custom_policy.recover(ctx)
    assert act.decision is RecoveryDecision.REPLAN
    assert act.tool_name == "alt_tool"
    assert act.arguments == {"query": "broad:rare phrase"}

    det_policy = Replan(max_replans=2)
    empty_rec = ToolCallRecord(
        tool_name="search_docs",
        arguments={"query": "strict multi word query"},
    )
    empty_ctx = RecoveryContext(
        record=empty_rec,
        detection=_make_detection(FailureType.EMPTY_RESULT),
        registry={"search_docs": _search_spec()},
    )
    broadened = det_policy.recover(empty_ctx)
    assert broadened.decision is RecoveryDecision.REPLAN
    assert broadened.arguments == {"query": "strict multi word"}

    exhausted_ctx = RecoveryContext(
        record=empty_rec,
        detection=_make_detection(FailureType.EMPTY_RESULT),
        metadata={"replan_count": 2},
    )
    assert det_policy.recover(exhausted_ctx).decision is RecoveryDecision.SKIP


def test_escalate_handles_all_failure_types() -> None:
    policy = Escalate(raise_error=False, fallback_value={"status": "degraded"})
    for failure_type in FailureType:
        ctx = RecoveryContext(
            record=ToolCallRecord(tool_name="any_tool"),
            detection=_make_detection(failure_type, "any_tool"),
            attempt=3,
        )
        assert policy.can_handle(ctx)
        action = policy.recover(ctx)
        assert action.decision is RecoveryDecision.ESCALATE
        assert action.details["failure_type"] == failure_type.value


def test_repair_args_normalizes_valid_slash_dates_and_skips_impossible_dates() -> None:
    spec = ToolSpec(
        name="schedule_report",
        input_schema={
            "type": "object",
            "properties": {
                "start_date": {"type": "string", "format": "date"},
                "end_date": {"type": "string", "format": "date"},
                "bad_date": {"type": "string", "format": "date"},
                "plain_text": {"type": "string"},
            },
            "required": ["start_date", "end_date"],
            "additionalProperties": False,
        },
    )
    policy = RepairArgs()
    rec = ToolCallRecord(
        tool_name="schedule_report",
        arguments={
            "start_date": " 04/05/2026 ",
            "end_date": "2026/11/9",
            "bad_date": "02/30/2026",
            "plain_text": "04/05/2026",
        },
    )
    ctx = RecoveryContext(
        record=rec,
        detection=_make_detection(FailureType.SCHEMA_VIOLATION, "schedule_report"),
        registry={"schedule_report": spec},
    )
    action = policy.recover(ctx)
    assert action.decision is RecoveryDecision.RETRY_WITH_ARGS
    assert action.arguments == {
        "start_date": "2026-04-05",
        "end_date": "2026-11-09",
        "bad_date": "02/30/2026",
        "plain_text": "04/05/2026",
    }
