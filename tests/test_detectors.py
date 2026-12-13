from __future__ import annotations

from typing import Any

import pytest

from agentheal.core import (
    BadArgsDetector,
    DetectorSuite,
    EmptyResultDetector,
    FailureType,
    LoopDetector,
    SchemaViolationDetector,
    TimeoutDetector,
    ToolCallRecord,
    ToolSpec,
    WrongToolDetector,
)


def _sample_registry() -> dict[str, ToolSpec]:
    return {
        "search_docs": ToolSpec(
            name="search_docs",
            description="Search technical documentation articles by keyword query",
            input_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "minLength": 2},
                    "top_k": {"type": "integer", "minimum": 1, "maximum": 50},
                    "category": {"type": "string", "enum": ["api", "guide", "faq"]},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
            output_schema={
                "type": "object",
                "properties": {
                    "hits": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["hits"],
            },
            timeout_seconds=1.5,
            keywords=("documentation", "search", "article", "manual"),
        ),
        "calculate_tax": ToolSpec(
            name="calculate_tax",
            description="Compute regional sales tax and total invoice amount",
            input_schema={
                "type": "object",
                "properties": {
                    "amount": {"type": "number", "minimum": 0.0},
                    "region": {"type": "string", "pattern": r"^[A-Z]{2}$"},
                },
                "required": ["amount", "region"],
                "additionalProperties": False,
            },
            keywords=("tax", "invoice", "calculate", "price"),
            arg_validators={"region": lambda code: code != "ZZ"},
        ),
        "clear_cache": ToolSpec(
            name="clear_cache",
            description="Purge ephemeral cache entries",
            input_schema={"type": "object", "properties": {}, "additionalProperties": False},
            allow_empty_result=True,
            keywords=("cache", "purge"),
        ),
    }


def test_wrong_tool_detector() -> None:
    registry = _sample_registry()
    detector = WrongToolDetector()

    ok_record = ToolCallRecord(tool_name="search_docs", arguments={"query": "oauth"})
    assert detector.detect(ok_record, registry=registry) is None

    typo_record = ToolCallRecord(tool_name="serach_docs", arguments={"query": "oauth"})
    typo_finding = detector.detect(typo_record, registry=registry)
    assert typo_finding is not None
    assert typo_finding.failure_type is FailureType.WRONG_TOOL
    assert typo_finding.details["reason"] == "unregistered_tool"
    assert typo_finding.details["suggested_tools"][0] == "search_docs"

    expected_mismatch = ToolCallRecord(
        tool_name="search_docs",
        arguments={"query": "tax"},
        metadata={"expected_tool": "calculate_tax"},
    )
    exp_finding = detector.detect(expected_mismatch, registry=registry)
    assert exp_finding is not None
    assert exp_finding.details["reason"] == "expected_tool_mismatch"
    assert exp_finding.details["suggested_tools"] == ["calculate_tax"]

    intent_mismatch = ToolCallRecord(
        tool_name="clear_cache",
        arguments={},
        intent="calculate regional invoice tax price",
    )
    intent_finding = detector.detect(intent_mismatch, registry=registry)
    assert intent_finding is not None
    assert intent_finding.failure_type is FailureType.WRONG_TOOL
    assert intent_finding.details["reason"] == "intent_capability_mismatch"
    assert "calculate_tax" in intent_finding.details["suggested_tools"]


def test_schema_violation_detector() -> None:
    registry = _sample_registry()
    detector = SchemaViolationDetector()

    valid = ToolCallRecord(
        tool_name="search_docs",
        arguments={"query": "auth", "top_k": 5},
        result={"hits": ["doc1"]},
    )
    assert detector.detect(valid, registry=registry) is None

    bad_input = ToolCallRecord(
        tool_name="search_docs",
        arguments={"top_k": "five", "unexpected": True},
    )
    in_finding = detector.detect(bad_input, registry=registry)
    assert in_finding is not None
    assert in_finding.failure_type is FailureType.SCHEMA_VIOLATION
    assert in_finding.details["target"] == "input"
    assert in_finding.details["missing_required"] == ["query"]
    assert in_finding.details["unexpected_fields"] == ["unexpected"]
    assert in_finding.details["type_errors"][0]["field"] == "top_k"

    bad_output = ToolCallRecord(
        tool_name="search_docs",
        arguments={"query": "auth"},
        result={"hits": "not-a-list"},
    )
    out_finding = detector.detect(bad_output, registry=registry)
    assert out_finding is not None
    assert out_finding.failure_type is FailureType.SCHEMA_VIOLATION
    assert out_finding.details["target"] == "output"

    runtime_sig_err = ToolCallRecord(
        tool_name="unregistered_fn",
        arguments={"wrong": 1},
        error="unregistered_fn() got an unexpected keyword argument 'wrong'",
        error_type="TypeError",
    )
    sig_finding = detector.detect(runtime_sig_err)
    assert sig_finding is not None
    assert sig_finding.details["reason"] == "signature_type_error"

    runtime_json_err = ToolCallRecord(
        tool_name="unregistered_fn",
        arguments={},
        error="Expecting property name enclosed in double quotes",
        error_type="JSONDecodeError",
    )
    json_finding = detector.detect(runtime_json_err)
    assert json_finding is not None
    assert json_finding.details["reason"] == "runtime_schema_error"


def test_bad_args_detector_and_schema_orthogonality() -> None:
    registry = _sample_registry()
    bad_args_detector = BadArgsDetector()
    schema_detector = SchemaViolationDetector()

    valid = ToolCallRecord(
        tool_name="calculate_tax",
        arguments={"amount": 99.95, "region": "CA"},
        result=108.20,
    )
    assert bad_args_detector.detect(valid, registry=registry) is None

    domain_bad = ToolCallRecord(
        tool_name="calculate_tax",
        arguments={"amount": -10.0, "region": "ZZ"},
    )
    finding = bad_args_detector.detect(domain_bad, registry=registry)
    assert finding is not None
    assert finding.failure_type is FailureType.BAD_ARGS
    assert set(finding.details["invalid_fields"]) == {"amount", "region"}

    wrong_type_only = ToolCallRecord(
        tool_name="search_docs",
        arguments={"query": "valid query", "category": 123},
    )
    assert schema_detector.detect(wrong_type_only, registry=registry) is not None
    assert bad_args_detector.detect(wrong_type_only, registry=registry) is None

    runtime_val_err = ToolCallRecord(
        tool_name="divide",
        arguments={"a": 10, "b": 0},
        error="division by zero",
        error_type="ZeroDivisionError",
    )
    rt_finding = bad_args_detector.detect(runtime_val_err)
    assert rt_finding is not None
    assert rt_finding.failure_type is FailureType.BAD_ARGS
    assert rt_finding.details["reason"] == "runtime_argument_error"


def test_timeout_detector() -> None:
    registry = _sample_registry()
    detector = TimeoutDetector(default_timeout_ms=2000.0)

    fast = ToolCallRecord(tool_name="search_docs", arguments={"query": "ok"}, duration_ms=120.0)
    assert detector.detect(fast, registry=registry) is None

    over_spec_budget = ToolCallRecord(
        tool_name="search_docs",
        arguments={"query": "slow"},
        duration_ms=1600.0,
    )
    budget_finding = detector.detect(over_spec_budget, registry=registry)
    assert budget_finding is not None
    assert budget_finding.failure_type is FailureType.TIMEOUT
    assert budget_finding.details["reason"] == "duration_exceeded_budget"
    assert budget_finding.details["timeout_ms"] == 1500.0

    explicit_flag = ToolCallRecord(tool_name="ping", timed_out=True, duration_ms=50.0)
    flag_finding = detector.detect(explicit_flag)
    assert flag_finding is not None
    assert flag_finding.details["reason"] == "explicit_timeout_flag"

    exc_timeout = ToolCallRecord(
        tool_name="ping",
        error="Upstream socket timed out",
        error_type="ConnectTimeout",
    )
    exc_finding = detector.detect(exc_timeout)
    assert exc_finding is not None
    assert exc_finding.details["reason"] == "timeout_exception"

    msg_timeout = ToolCallRecord(
        tool_name="ping",
        error="Upstream deadline exceeded while awaiting headers",
        error_type="RuntimeError",
    )
    msg_finding = detector.detect(msg_timeout)
    assert msg_finding is not None
    assert msg_finding.details["reason"] == "timeout_error_message"


def test_empty_result_detector() -> None:
    registry = _sample_registry()
    detector = EmptyResultDetector()

    for non_empty in (0, False, "hello", [1], {"count": 0}, {"valid": False}):
        rec = ToolCallRecord(tool_name="metric", result=non_empty)
        assert detector.detect(rec) is None

    allowed_empty = ToolCallRecord(tool_name="clear_cache", arguments={}, result=None)
    assert detector.detect(allowed_empty, registry=registry) is None

    errored = ToolCallRecord(tool_name="metric", result=None, error="boom", error_type="IOError")
    assert detector.detect(errored) is None

    empty_cases: list[tuple[Any, str]] = [
        (None, "null_result"),
        ("   \n\t ", "empty_string"),
        (b"", "empty_bytes"),
        ([], "empty_collection"),
        ({}, "empty_object"),
        ({"results": [], "total": 0, "status": "ok"}, "empty_result_container"),
        ({"data": None, "message": "no rows"}, "empty_result_container"),
    ]
    for payload, expected_reason in empty_cases:
        rec = ToolCallRecord(tool_name="query_db", result=payload)
        finding = detector.detect(rec)
        assert finding is not None
        assert finding.failure_type is FailureType.EMPTY_RESULT
        assert finding.details["reason"] == expected_reason


def test_loop_detector() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        LoopDetector(max_identical_calls=1)
    with pytest.raises(ValueError, match="at least 2"):
        LoopDetector(min_cycle_repetitions=1)

    detector = LoopDetector(max_identical_calls=3, max_failure_streak=4)

    c1 = ToolCallRecord(tool_name="lookup", arguments={"id": 1}, result="a")
    c2 = ToolCallRecord(tool_name="lookup", arguments={"id": 1}, result="a")
    c3 = ToolCallRecord(tool_name="lookup", arguments={"id": 1}, result="a")
    assert detector.detect(c2, history=[c1]) is None

    rep_finding = detector.detect(c3, history=[c1, c2])
    assert rep_finding is not None
    assert rep_finding.failure_type is FailureType.LOOP
    assert rep_finding.details["reason"] == "identical_call_repeat"
    assert rep_finding.details["repeat_count"] == 3

    dedup_finding = detector.detect(c3, history=[c1, c2, c3])
    assert dedup_finding is not None
    assert dedup_finding.details["repeat_count"] == 3

    a1 = ToolCallRecord(tool_name="step_a", arguments={"k": 1}, result="x")
    b1 = ToolCallRecord(tool_name="step_b", arguments={"k": 2}, result="y")
    a2 = ToolCallRecord(tool_name="step_a", arguments={"k": 1}, result="x")
    b2 = ToolCallRecord(tool_name="step_b", arguments={"k": 2}, result="y")
    cycle_finding = detector.detect(b2, history=[a1, b1, a2])
    assert cycle_finding is not None
    assert cycle_finding.failure_type is FailureType.LOOP
    assert cycle_finding.details["reason"] == "alternating_cycle"
    assert cycle_finding.details["cycle_period"] == 2

    failures = [
        ToolCallRecord(tool_name="flaky", arguments={"attempt_key": idx}, error="500")
        for idx in range(4)
    ]
    streak_finding = detector.detect(failures[-1], history=failures[:-1])
    assert streak_finding is not None
    assert streak_finding.details["reason"] == "consecutive_failure_streak"
    assert streak_finding.details["streak_count"] == 4


def test_detector_suite_priority_and_multi_detection() -> None:
    registry = _sample_registry()
    suite = DetectorSuite()
    assert len(suite.detectors) == 6

    prior_1 = ToolCallRecord(
        tool_name="search_docs",
        arguments={"query": "rare topic"},
        result={"hits": []},
    )
    prior_2 = ToolCallRecord(
        tool_name="search_docs",
        arguments={"query": "rare topic"},
        result={"hits": []},
    )
    current = ToolCallRecord(
        tool_name="search_docs",
        arguments={"query": "rare topic"},
        result={"results": []},
    )
    all_findings = suite.detect_all(current, history=[prior_1, prior_2], registry=registry)
    found_types = [f.failure_type for f in all_findings]
    assert FailureType.SCHEMA_VIOLATION in found_types
    assert FailureType.EMPTY_RESULT in found_types
    assert FailureType.LOOP in found_types

    first = suite.detect_first(current, history=[prior_1, prior_2], registry=registry)
    assert first is not None
    assert first.failure_type is FailureType.SCHEMA_VIOLATION
