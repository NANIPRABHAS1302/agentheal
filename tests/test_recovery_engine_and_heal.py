from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Literal

import pytest

from agentheal.core import EventKind, FailureType, JsonlTracer, ToolCallRecord, ToolSpec
from agentheal.recovery import (
    Escalate,
    EscalationError,
    FallbackTool,
    HealingResult,
    RecoveryEngine,
    RepairArgs,
    Replan,
    RetryBackoff,
    heal,
)


def test_engine_heals_schema_violation_and_traces_recovery(tmp_path: Path) -> None:
    tracer = JsonlTracer(tmp_path / "heal.jsonl", agent_name="repair-agent")

    def search_docs(query: str, limit: int = 5) -> dict[str, Any]:
        return {"query": query, "limit": limit, "hits": [f"doc:{query}"]}

    engine = RecoveryEngine(
        policies=[RepairArgs(), Escalate()],
        tracer=tracer,
        max_recovery_attempts=3,
    )
    engine.register_tool(search_docs)

    with tracer.trace_run() as run_ctx:
        result = engine.execute(
            "search_docs",
            {"qurey": "oauth", "limit": "10", "bogus": 1},
            trace_id=run_ctx.trace_id,
            parent_span_id=run_ctx.span_id,
        )

    assert result.succeeded is True
    assert result.healed is True
    assert result.attempts == 2
    assert result.final_arguments == {"query": "oauth", "limit": 10}
    assert result.value == {"query": "oauth", "limit": 10, "hits": ["doc:oauth"]}
    assert result.detections[0].failure_type is FailureType.SCHEMA_VIOLATION
    assert result.extra_tokens == 12
    assert result.to_dict()["healed"] is True

    summary = tracer.summarize(run_ctx.trace_id)
    assert summary.failures_by_type == {"schema_violation": 1}
    assert summary.recoveries_attempted == 1
    assert summary.recoveries_succeeded == 1
    assert summary.recoveries_failed == 0


def test_engine_heals_timeout_with_retry_backoff_without_false_loop() -> None:
    sleep_delays: list[float] = []
    call_counter = {"count": 0}

    def flaky_fetch(resource_id: str) -> dict[str, str]:
        call_counter["count"] += 1
        if call_counter["count"] < 3:
            raise TimeoutError("upstream gateway timed out")
        return {"id": resource_id, "status": "ok"}

    engine = RecoveryEngine(
        policies=[
            RetryBackoff(max_retries=3, base_delay_seconds=0.1, backoff_factor=2.0),
            Escalate(),
        ],
        max_recovery_attempts=3,
        sleep_fn=sleep_delays.append,
    )
    engine.register_tool(flaky_fetch)

    result = engine.execute("flaky_fetch", {"resource_id": "item-9"})
    assert result.succeeded is True
    assert result.healed is True
    assert result.attempts == 3
    assert result.value == {"id": "item-9", "status": "ok"}
    assert sleep_delays == [0.1, 0.2]
    assert all(d.failure_type is FailureType.TIMEOUT for d in result.detections)


def test_engine_heals_wrong_tool_via_fallback_tool() -> None:
    def calculate_tax(amount: float, region: str) -> dict[str, Any]:
        return {"amount": amount, "region": region, "total": round(amount * 1.1, 2)}

    engine = RecoveryEngine(
        policies=[RepairArgs(), FallbackTool(), Escalate()],
        max_recovery_attempts=3,
    )
    engine.register_tool(calculate_tax)

    result = engine.execute("calcualte_tax", {"amount": 100.0, "region": "CA"})
    assert result.succeeded is True
    assert result.healed is True
    assert result.final_tool_name == "calculate_tax"
    assert result.value == {"amount": 100.0, "region": "CA", "total": 110.0}
    assert result.detections[0].failure_type is FailureType.WRONG_TOOL


def test_engine_heals_empty_result_by_cascading_retry_to_fallback() -> None:
    def primary_search(query: str) -> dict[str, Any]:
        return {"results": [], "query": query}

    def backup_search(query: str) -> dict[str, Any]:
        return {"results": [f"cached:{query}"], "query": query}

    engine = RecoveryEngine(
        policies=[
            RetryBackoff(max_retries=1, base_delay_seconds=0.0),
            FallbackTool(fallback_map={"primary_search": "backup_search"}),
            Escalate(),
        ],
        max_recovery_attempts=3,
        sleep_fn=lambda _d: None,
    )
    engine.register_tool(primary_search)
    engine.register_tool(backup_search)

    result = engine.execute("primary_search", {"query": "vector index"})
    assert result.succeeded is True
    assert result.healed is True
    assert result.final_tool_name == "backup_search"
    assert result.value == {"results": ["cached:vector index"], "query": "vector index"}


def test_engine_heals_loop_via_replan() -> None:
    def query_index(query: str) -> dict[str, Any]:
        if query == "exact rare phrase":
            return {"results": [f"hit:{query}"]}
        return {"results": [f"broad_hit:{query}"]}

    engine = RecoveryEngine(
        policies=[Replan(max_replans=2), Escalate()],
        max_recovery_attempts=3,
    )
    engine.register_tool(query_index)

    prior_calls = [
        ToolCallRecord(tool_name="query_index", arguments={"query": "exact rare phrase"}),
        ToolCallRecord(tool_name="query_index", arguments={"query": "exact rare phrase"}),
    ]
    result = engine.execute(
        "query_index",
        {"query": "exact rare phrase"},
        history=prior_calls,
    )
    assert result.succeeded is True
    assert result.healed is True
    assert result.detections[0].failure_type is FailureType.LOOP
    assert result.final_arguments == {"query": "exact rare"}
    assert result.value == {"results": ["broad_hit:exact rare"]}


def test_engine_escalation_modes_and_unhandled_exceptions(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="non-negative"):
        RecoveryEngine(max_recovery_attempts=-1)

    def always_timeout(endpoint: str) -> str:
        raise TimeoutError(f"timeout on {endpoint}")

    tracer = JsonlTracer(tmp_path / "esc.jsonl")
    raising_engine = RecoveryEngine(
        policies=[RetryBackoff(max_retries=1, base_delay_seconds=0.0), Escalate(raise_error=True)],
        tracer=tracer,
        max_recovery_attempts=2,
        sleep_fn=lambda _d: None,
    )
    raising_engine.register_tool(always_timeout)

    with pytest.raises(EscalationError) as exc_info:
        raising_engine.execute("always_timeout", {"endpoint": "/v2"})
    assert exc_info.value.detection.failure_type is FailureType.TIMEOUT
    assert exc_info.value.attempts == 2
    assert len(tracer.read_events(kind=EventKind.RECOVERY_FAILED)) >= 1

    soft_engine = RecoveryEngine(
        policies=[Escalate(raise_error=False, fallback_value={"degraded": True})],
        max_recovery_attempts=1,
    )
    soft_engine.register_tool(always_timeout)
    soft_res = soft_engine.execute("always_timeout", {"endpoint": "/v2"})
    assert soft_res.succeeded is False
    assert soft_res.escalated is True
    assert soft_res.value == {"degraded": True}

    callback_engine = RecoveryEngine(
        policies=[
            Escalate(
                on_escalate=lambda ctx: {
                    "escalated_tool": ctx.record.tool_name,
                    "failure": ctx.detection.failure_type.value,
                }
            )
        ],
        max_recovery_attempts=1,
    )
    callback_engine.register_tool(always_timeout)
    cb_res = callback_engine.execute("always_timeout", {"endpoint": "/v2"})
    assert cb_res.escalated is True
    assert cb_res.value == {"escalated_tool": "always_timeout", "failure": "timeout"}

    def forbidden_tool(resource: str) -> str:
        raise PermissionError(f"denied: {resource}")

    fatal_engine = RecoveryEngine()
    fatal_engine.register_tool(forbidden_tool)
    with pytest.raises(PermissionError, match="denied: secret"):
        fatal_engine.execute("forbidden_tool", {"resource": "secret"})


def test_heal_decorator_bare_and_parameterized_flows(tmp_path: Path) -> None:
    @heal
    def add_numbers(a: int, b: int = 1) -> int:
        return a + b

    assert add_numbers("4", "6") == 10
    assert add_numbers.last_result is not None
    assert add_numbers.last_result.healed is True
    assert len(add_numbers.history) == 1
    add_numbers.reset_history()
    assert add_numbers.history == []
    assert add_numbers.last_result is None

    tracer = JsonlTracer(tmp_path / "decorated.jsonl")

    def backup_lookup(query: str, mode: Literal["fast", "full"] = "fast") -> dict[str, Any]:
        return {"source": "backup", "query": query, "mode": mode}

    @heal(
        policies=[
            RepairArgs(),
            RetryBackoff(max_retries=1, base_delay_seconds=0.0),
            FallbackTool(),
            Escalate(),
        ],
        tracer=tracer,
        fallbacks=[backup_lookup],
        sleep_fn=lambda _d: None,
        return_healing_result=True,
    )
    def primary_lookup(query: str, mode: Literal["fast", "full"] = "fast") -> dict[str, Any]:
        del query, mode
        return {"results": []}

    healing_out: Any = primary_lookup(qurey="agentheal", mode="FAST", ignored_extra=True)
    assert isinstance(healing_out, HealingResult)
    assert healing_out.succeeded is True
    assert healing_out.healed is True
    assert healing_out.final_tool_name == "backup_lookup"
    assert healing_out.value == {"source": "backup", "query": "agentheal", "mode": "fast"}
    assert len(tracer.read_events(kind=EventKind.RECOVERY_SUCCEEDED)) == 1


def test_heal_decorator_mapping_fallbacks_and_loop_break() -> None:
    calls = {"n": 0}

    def secondary_search(query: str) -> dict[str, Any]:
        return {"results": [f"secondary:{query}"]}

    spec = ToolSpec(
        name="search_articles",
        input_schema={
            "type": "object",
            "properties": {"query": {"type": "string", "minLength": 1}},
            "required": ["query"],
            "additionalProperties": False,
        },
    )

    @heal(
        policies=[Replan(max_replans=2), Escalate()],
        tool_spec=spec,
        fallbacks={"search_articles": secondary_search},
        max_attempts=3,
    )
    def search_articles(query: str) -> dict[str, Any]:
        calls["n"] += 1
        return {"results": [f"primary:{query}"]}

    first = search_articles(query="deep learning systems")
    second = search_articles(query="deep learning systems")
    third = search_articles(query="deep learning systems")
    assert first == {"results": ["primary:deep learning systems"]}
    assert second == {"results": ["primary:deep learning systems"]}
    assert third == {"results": ["primary:deep learning"]}
    assert search_articles.last_result is not None
    assert search_articles.last_result.healed is True
    assert search_articles.last_result.detections[0].failure_type is FailureType.LOOP


@pytest.mark.asyncio
async def test_async_heal_recovers_schema_timeout_and_empty_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded_delays: list[float] = []

    async def fake_async_sleep(delay: float) -> None:
        recorded_delays.append(delay)

    monkeypatch.setattr(asyncio, "sleep", fake_async_sleep)

    @heal
    async def async_lookup(query: str, limit: int = 5) -> dict[str, Any]:
        return {"query": query, "limit": limit}

    repaired = await async_lookup(qurey="async agents", limit="7", extra_field=True)
    assert repaired == {"query": "async agents", "limit": 7}
    assert async_lookup.last_result is not None
    assert async_lookup.last_result.healed is True
    assert async_lookup.last_result.detections[0].failure_type is FailureType.SCHEMA_VIOLATION

    attempts = {"count": 0}

    @heal(
        policies=[
            RetryBackoff(max_retries=2, base_delay_seconds=0.05, backoff_factor=2.0),
            Escalate(),
        ],
        max_attempts=3,
    )
    async def async_flaky_fetch(resource_id: str) -> dict[str, str]:
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise TimeoutError("async upstream timed out")
        return {"id": resource_id, "status": "ok"}

    timeout_out = await async_flaky_fetch(resource_id="res-1")
    assert timeout_out == {"id": "res-1", "status": "ok"}
    assert async_flaky_fetch.last_result is not None
    assert async_flaky_fetch.last_result.healed is True
    assert async_flaky_fetch.last_result.attempts == 3
    assert recorded_delays == [0.05, 0.1]
    assert all(
        d.failure_type is FailureType.TIMEOUT for d in async_flaky_fetch.last_result.detections
    )

    async def async_backup(query: str) -> dict[str, Any]:
        return {"results": [f"backup:{query}"], "query": query}

    @heal(
        policies=[
            RetryBackoff(max_retries=1, base_delay_seconds=0.01),
            FallbackTool(),
            Escalate(),
        ],
        fallbacks=[async_backup],
        max_attempts=3,
    )
    async def async_primary_search(query: str) -> dict[str, Any]:
        return {"results": [], "query": query}

    empty_out = await async_primary_search(query="semantic search")
    assert empty_out == {"results": ["backup:semantic search"], "query": "semantic search"}
    assert async_primary_search.last_result is not None
    assert async_primary_search.last_result.healed is True
    assert async_primary_search.last_result.final_tool_name == "async_backup"
    assert any(
        d.failure_type is FailureType.EMPTY_RESULT
        for d in async_primary_search.last_result.detections
    )


@pytest.mark.asyncio
async def test_engine_execute_async_direct() -> None:
    async def async_calc(amount: float) -> dict[str, float]:
        return {"total": round(amount * 1.2, 2)}

    engine = RecoveryEngine(policies=[RepairArgs(), Escalate()], max_recovery_attempts=2)
    engine.register_tool(async_calc)

    result = await engine.execute_async("async_calc", {"amnt": "50.0"})
    assert result.succeeded is True
    assert result.healed is True
    assert result.final_arguments == {"amount": 50.0}
    assert result.value == {"total": 60.0}
