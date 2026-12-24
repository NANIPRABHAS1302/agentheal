from __future__ import annotations

import csv
import io
import json
from dataclasses import fields, replace
from pathlib import Path
from typing import Any

import pytest

from agentheal.bench import (
    AgentHealBench,
    FaultInjector,
    FaultSpec,
    LLMToolCall,
    MockLLM,
    MockLLMConfig,
    TaskOutcome,
    build_benchmark_tools,
    build_default_tasks,
    compute_metrics,
    estimate_tokens,
    export_csv,
    export_json,
    export_markdown,
)
from agentheal.core import FailureDetection, FailureType, JsonlTracer, ToolCallRecord
from agentheal.recovery import RecoveryContext


def test_mock_llm_determinism_routing_and_replan() -> None:
    _tools, registry = build_benchmark_tools()
    cfg = MockLLMConfig(seed=99)
    llm_a = MockLLM(config=cfg)
    llm_b = MockLLM(config=cfg)

    resp_a = llm_a.propose_tool_call("calculate regional sales tax invoice", registry)
    resp_b = llm_b.propose_tool_call("calculate regional sales tax invoice", registry)
    assert resp_a == resp_b
    assert resp_a.tool_call.tool_name == "calculate_tax"
    assert resp_a.total_tokens > 0
    assert resp_a.cost_usd > 0.0
    assert resp_a.to_dict()["model_name"] == cfg.model_name
    assert estimate_tokens("") == 0

    llm_a.register_plan(
        "task_x",
        LLMToolCall(tool_name="search_docs", arguments={"query": "grpc"}, reasoning="scripted"),
    )
    scripted_resp = llm_a.propose_tool_call("ignored prompt", registry, task_id="task_x")
    assert scripted_resp.tool_call.tool_name == "search_docs"
    assert llm_a.calls_made == 2
    assert llm_a.total_tokens > 0
    assert llm_a.total_cost_usd > 0.0

    llm_a.register_replan_override("task_override", "search_docs_cache", {"query": "cached"})
    det = FailureDetection(
        failure_type=FailureType.LOOP,
        detector_name="LoopDetector",
        tool_name="search_docs",
        call_id="c1",
        message="Loop detected",
    )
    ctx_override = RecoveryContext(
        record=ToolCallRecord(
            tool_name="search_docs",
            arguments={"query": "a b c"},
            metadata={"task_id": "task_override"},
        ),
        detection=det,
    )
    assert llm_a.replan_from_failure(ctx_override) == ("search_docs_cache", {"query": "cached"})

    ctx_loop = RecoveryContext(
        record=ToolCallRecord(
            tool_name="search_docs", arguments={"query": "distributed trace sampling"}
        ),
        detection=det,
    )
    assert llm_a.replan_from_failure(ctx_loop) == ("search_docs", {"query": "distributed trace"})

    ctx_deadlock = RecoveryContext(
        record=ToolCallRecord(
            tool_name="search_docs",
            arguments={"query": "a b"},
            metadata={"deadlock_replan": True},
        ),
        detection=det,
    )
    assert llm_a.replan_from_failure(ctx_deadlock) is None

    llm_a.reset_usage()
    assert llm_a.calls_made == 0
    assert llm_a.total_tokens == 0
    assert llm_a.total_cost_usd == 0.0


def test_fault_injector_all_modes() -> None:
    injector = FaultInjector(seed=7)
    assert injector.seed == 7
    tools, _registry = build_benchmark_tools()

    clean = injector.inject_call("search_docs", {"query": "oauth"}, FaultSpec(None))
    assert clean.tool_name == "search_docs"
    assert clean.arguments == {"query": "oauth"}

    typo_fault = FaultSpec(FailureType.SCHEMA_VIOLATION, "typo_key", corrupt_field="query")
    typo_call = injector.inject_call("search_docs", {"query": "oauth"}, typo_fault)
    assert "query" not in typo_call.arguments
    assert typo_fault.to_dict()["failure_type"] == "schema_violation"

    wrong_call = injector.inject_call(
        "search_docs",
        {"query": "oauth"},
        FaultSpec(FailureType.WRONG_TOOL),
    )
    assert wrong_call.tool_name != "search_docs"

    bad_call = injector.inject_call(
        "search_docs",
        {"query": "oauth", "top_k": 5},
        FaultSpec(FailureType.BAD_ARGS, corrupt_field="top_k", corrupt_value=-2),
    )
    assert bad_call.arguments["top_k"] == -2

    loop_call = injector.inject_call(
        "search_docs",
        {"query": "oauth"},
        FaultSpec(FailureType.LOOP, "alternating_cycle", wrong_tool_name="check_inventory"),
    )
    assert len(loop_call.prior_history) == 3

    timeout_tools = injector.wrap_tools(
        tools,
        "search_docs",
        FaultSpec(FailureType.TIMEOUT, transient_failures=1),
    )
    with pytest.raises(TimeoutError):
        timeout_tools["search_docs"](query="oauth")
    assert timeout_tools["search_docs"](query="oauth")["results"]

    empty_tools = injector.wrap_tools(
        tools,
        "search_docs",
        FaultSpec(FailureType.EMPTY_RESULT, "narrow_query", transient_failures=5),
    )
    narrow_res: dict[str, Any] = empty_tools["search_docs"](query="one two three")
    assert narrow_res["results"] == []
    broad_res: dict[str, Any] = empty_tools["search_docs"](query="one two")
    assert len(broad_res["results"]) > 0


def test_agentheal_bench_full_suite_determinism_and_exports(tmp_path: Path) -> None:
    default_tasks = build_default_tasks()
    assert len(default_tasks) >= 100
    assert len(default_tasks) == 132

    bench = AgentHealBench(seed=42)
    report_a = bench.run()
    report_b = bench.run()

    m = report_a.metrics
    assert m.total_tasks == 132
    assert m.clean_tasks == 12
    assert m.fault_injected_tasks == 120
    assert m.baseline_passed == 12
    assert m.healed_passed == report_b.metrics.healed_passed
    assert m.recovery_rate == report_b.metrics.recovery_rate
    assert m.total_extra_tokens == report_b.metrics.total_extra_tokens
    assert m.total_extra_cost_usd == report_b.metrics.total_extra_cost_usd
    assert m.policy_invocations == report_b.metrics.policy_invocations

    assert m.by_category["clean"].baseline_success_rate == 1.0
    assert m.by_category["clean"].healed_success_rate == 1.0
    assert m.by_category["clean"].avg_extra_tokens == 0.0

    for failure_type in FailureType:
        cat_metrics = m.by_category[failure_type.value]
        assert cat_metrics.total_tasks == 20
        assert cat_metrics.baseline_passed == 0
        assert cat_metrics.healed_passed >= 15
        assert cat_metrics.escalated >= 1
        assert 0.75 <= cat_metrics.recovery_rate < 1.0

    assert m.healed_success_rate > m.baseline_success_rate
    assert m.extra_tokens_per_recovery > 0.0
    assert m.extra_cost_per_recovery_usd > 0.0

    json_path = tmp_path / "bench_results.json"
    md_path = tmp_path / "bench_results.md"
    json_str = export_json(report_a, json_path)
    md_str = export_markdown(report_a, md_path)

    parsed = json.loads(json_str)
    assert parsed["suite_name"] == "AgentHeal-Bench v1"
    assert len(parsed["outcomes"]) == 132
    assert json_path.exists()
    assert md_path.exists()
    assert "## Overall Summary" in md_str
    assert "## Breakdown by Category" in md_str
    assert "<!--" not in md_str


def test_bench_filtering_tracing_and_empty_metrics(tmp_path: Path) -> None:
    empty_metrics = compute_metrics([])
    assert empty_metrics.total_tasks == 0
    assert empty_metrics.recovery_rate == 0.0
    assert empty_metrics.extra_tokens_per_recovery == 0.0

    tracer = JsonlTracer(tmp_path / "bench_trace.jsonl", agent_name="bench-runner")
    bench = AgentHealBench(seed=42)
    subset = bench.run(tracer=tracer, categories=["timeout", "loop"], limit=6)
    assert subset.metrics.total_tasks == 6
    assert len(JsonlTracer.load_jsonl(tmp_path / "bench_trace.jsonl")) > 0


def test_csv_export_preserves_fields_and_empty_header(tmp_path: Path) -> None:
    report = AgentHealBench(seed=42).run(limit=1)
    outcome = replace(report.outcomes[0], tool_name='sample, "quoted"', policies_used=("a,b", "c"))
    path = tmp_path / "results" / "tasks.csv"
    content = export_csv(replace(report, outcomes=(outcome,)), path)
    assert path.read_bytes() == content.encode("utf-8")
    reader = csv.DictReader(io.StringIO(content))
    assert reader.fieldnames == [field.name for field in fields(TaskOutcome)]
    (row,) = reader
    assert row["tool_name"] == outcome.tool_name
    assert json.loads(row["policies_used"]) == ["a,b", "c"]
    assert export_csv(replace(report, outcomes=())) == content.splitlines(keepends=True)[0]
