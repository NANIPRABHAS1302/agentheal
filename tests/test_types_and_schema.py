from __future__ import annotations

from typing import Any, Literal

from agentheal.core import (
    FailureDetection,
    FailureType,
    Severity,
    ToolCallRecord,
    ToolSpec,
    canonical_json,
    serialize_value,
    validate_argument_constraints,
    validate_schema_structure,
)


class CustomPayload:
    def __init__(self, label: str) -> None:
        self.label = label

    def to_dict(self) -> dict[str, str]:
        return {"label": self.label}


class OpaqueItem:
    def __repr__(self) -> str:
        return "OpaqueItem()"


def sample_tool(
    query: str,
    limit: int = 10,
    sort: Literal["asc", "desc"] = "asc",
    tags: list[str] | None = None,
) -> dict[str, Any]:
    return {"query": query, "limit": limit, "sort": sort, "tags": tags}


def flexible_tool(
    name: str,
    weight: float = 1.0,
    enabled: bool = True,
    raw_items: list[Any] | None = None,
    meta: dict[str, Any] | None = None,
    **extra: Any,
) -> dict[str, Any]:
    return {
        "name": name,
        "weight": weight,
        "enabled": enabled,
        "raw_items": raw_items,
        "meta": meta,
        **extra,
    }


def test_failure_type_enum_values() -> None:
    expected = {
        "schema_violation",
        "wrong_tool",
        "bad_args",
        "timeout",
        "empty_result",
        "loop",
    }
    actual = {member.value for member in FailureType}
    assert actual == expected
    assert isinstance(FailureType.SCHEMA_VIOLATION, str)
    assert FailureType.SCHEMA_VIOLATION.value == "schema_violation"
    assert FailureType.LOOP.value == "loop"


def test_serialize_value_and_canonical_json() -> None:
    payload = {
        "b": [1, True, float("nan"), float("inf"), float("-inf")],
        "a": {3, 1, 2},
        "enum": FailureType.TIMEOUT,
        "custom": CustomPayload("ok"),
        "opaque": OpaqueItem(),
    }
    serialized = serialize_value(payload)
    assert serialized["b"] == [1, True, "NaN", "Infinity", "-Infinity"]
    assert serialized["a"] == [1, 2, 3]
    assert serialized["enum"] == "timeout"
    assert serialized["custom"] == {"label": "ok"}
    assert serialized["opaque"] == "OpaqueItem()"

    first = canonical_json({"x": 1, "y": 2})
    second = canonical_json({"y": 2, "x": 1})
    assert first == second == '{"x":1,"y":2}'


def test_tool_spec_from_callable_inference() -> None:
    spec = ToolSpec.from_callable(
        sample_tool,
        description="Search items",
        timeout_seconds=2.5,
        keywords=("search", "query"),
    )
    assert spec.name == "sample_tool"
    assert spec.timeout_seconds == 2.5
    schema = spec.input_schema
    assert schema["type"] == "object"
    assert schema["required"] == ["query"]
    assert schema["additionalProperties"] is False
    assert schema["properties"]["query"] == {"type": "string"}
    assert schema["properties"]["limit"] == {"type": "integer"}
    assert schema["properties"]["sort"] == {"type": "string", "enum": ["asc", "desc"]}
    assert schema["properties"]["tags"] == {
        "anyOf": [{"type": "array", "items": {"type": "string"}}, {"type": "null"}]
    }
    as_dict = spec.to_dict()
    assert as_dict["name"] == "sample_tool"
    assert as_dict["keywords"] == ["search", "query"]

    flex_spec = ToolSpec.from_callable(flexible_tool)
    assert flex_spec.input_schema["additionalProperties"] is True


def test_tool_call_record_and_failure_detection_roundtrip() -> None:
    rec_a = ToolCallRecord(
        tool_name="fetch_user",
        arguments={"user_id": 42, "active": True},
        intent="get user profile",
        result={"id": 42},
        duration_ms=12.5,
        timeout_ms=100.0,
        tokens_used=18,
        metadata={"env": "test"},
    )
    rec_b = ToolCallRecord(
        tool_name="fetch_user",
        arguments={"active": True, "user_id": 42},
    )
    assert rec_a.signature_key() == rec_b.signature_key()

    restored = ToolCallRecord.from_dict(rec_a.to_dict())
    assert restored.call_id == rec_a.call_id
    assert restored.tool_name == "fetch_user"
    assert restored.arguments == {"user_id": 42, "active": True}
    assert restored.timeout_ms == 100.0
    assert restored.tokens_used == 18

    det = FailureDetection(
        failure_type=FailureType.BAD_ARGS,
        detector_name="BadArgsDetector",
        tool_name="fetch_user",
        call_id=rec_a.call_id,
        message="Invalid user_id",
        severity=Severity.HIGH,
        details={"field": "user_id"},
    )
    restored_det = FailureDetection.from_dict(det.to_dict())
    assert restored_det == det


def test_validate_schema_structure_comprehensive() -> None:
    assert validate_schema_structure({"any": 1}, {}).is_valid

    schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "count": {"type": "integer"},
            "ratio": {"type": "number"},
            "flag": {"type": "boolean"},
            "note": {"type": ["string", "null"]},
            "items": {"type": "array", "items": {"type": "integer"}},
            "nested": {
                "type": "object",
                "properties": {"code": {"type": "string"}},
                "required": ["code"],
                "additionalProperties": False,
            },
        },
        "required": ["count", "nested"],
        "additionalProperties": False,
    }

    valid = validate_schema_structure(
        {
            "count": 3,
            "ratio": 0.5,
            "flag": False,
            "note": None,
            "items": [1, 2],
            "nested": {"code": "A1"},
        },
        schema,
    )
    assert valid.is_valid

    invalid = validate_schema_structure(
        {
            "count": True,
            "ratio": False,
            "extra": "nope",
            "items": [1, "bad"],
            "nested": {"wrong": 1},
        },
        schema,
    )
    assert not invalid.is_valid
    assert "nested.code" in invalid.missing_required
    assert "extra" in invalid.unexpected_fields
    assert "nested.wrong" in invalid.unexpected_fields
    error_fields = {err["field"] for err in invalid.type_errors}
    assert "count" in error_fields
    assert "ratio" in error_fields
    assert "$[1]" not in error_fields
    assert "items[1]" in error_fields


def test_validate_argument_constraints_comprehensive() -> None:
    schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "age": {"type": "integer", "minimum": 0, "maximum": 120},
            "score": {"type": "number", "exclusiveMinimum": 0.0, "exclusiveMaximum": 1.0},
            "email": {"type": "string", "format": "email"},
            "website": {"type": "string", "format": "url"},
            "birth_date": {"type": "string", "format": "date"},
            "token_id": {"type": "string", "format": "uuid"},
            "code": {"type": "string", "pattern": r"^[A-Z]{3}$", "minLength": 3, "maxLength": 3},
            "mode": {"type": "integer", "enum": [1, 2]},
            "tags": {"type": "array", "minItems": 1, "maxItems": 2, "uniqueItems": True},
            "title": {"type": "string"},
            "api_key": {"type": "string"},
        },
        "required": ["title"],
    }

    violations = validate_argument_constraints(
        {
            "age": -1,
            "score": 1.0,
            "email": "invalid-email",
            "website": "ftp://example.com",
            "birth_date": "2026-02-30",
            "token_id": "not-a-uuid",
            "code": "ab",
            "mode": 3,
            "tags": ["dup", "dup", "extra"],
            "title": "   ",
            "api_key": "<TODO>",
        },
        schema=schema,
        validators={
            "age": lambda v: v >= 18,
            "code": lambda _v: (_ for _ in ()).throw(RuntimeError("boom")),
        },
    )
    reasons = {(v["field"], v["reason"]) for v in violations}
    assert ("age", "below_minimum") in reasons
    assert ("age", "custom_validator_failed") in reasons
    assert ("score", "not_below_exclusive_maximum") in reasons
    assert ("email", "invalid_format") in reasons
    assert ("website", "invalid_format") in reasons
    assert ("birth_date", "invalid_format") in reasons
    assert ("token_id", "invalid_format") in reasons
    assert ("code", "too_short") in reasons
    assert ("code", "pattern_mismatch") in reasons
    assert ("code", "custom_validator_exception") in reasons
    assert ("mode", "invalid_enum_value") in reasons
    assert ("tags", "too_many_items") in reasons
    assert ("tags", "duplicate_items") in reasons
    assert ("title", "blank_string") in reasons
    assert ("api_key", "placeholder_value") in reasons

    bool_vs_int_enum = validate_argument_constraints(
        {"flag_or_num": True},
        schema={"type": "object", "properties": {"flag_or_num": {"enum": [1, 2]}}},
    )
    assert len(bool_vs_int_enum) == 1
    assert bool_vs_int_enum[0]["reason"] == "invalid_enum_value"


def test_nested_constraints_anyof_and_non_finite() -> None:
    anyof_schema: dict[str, Any] = {
        "anyOf": [{"type": "integer"}, {"type": "string"}],
    }
    assert validate_schema_structure(42, anyof_schema).is_valid
    assert validate_schema_structure("ok", anyof_schema).is_valid
    failed_anyof = validate_schema_structure([1, 2], anyof_schema)
    assert not failed_anyof.is_valid
    assert failed_anyof.type_errors[0]["expected"] == "anyOf"

    union_failed = validate_schema_structure(123, {"type": ["string", "null"]})
    assert not union_failed.is_valid

    nested_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "val": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 5.0},
            "label": {"type": "string", "maxLength": 4, "format": "non_empty"},
            "arr": {"type": "array", "minItems": 2, "items": {"type": "number"}},
            "cfg": {
                "type": "object",
                "properties": {"secret": {"type": "string"}},
                "required": ["secret"],
            },
        },
    }
    issues = validate_argument_constraints(
        {
            "val": 10.0,
            "label": "toolong",
            "arr": [float("nan")],
            "cfg": {"secret": "{{unexpanded_var}}"},
        },
        schema=nested_schema,
    )
    found = {(item["field"], item["reason"]) for item in issues}
    assert ("val", "above_maximum") in found
    assert ("label", "too_long") in found
    assert ("arr", "too_few_items") in found
    assert ("arr[0]", "non_finite_number") in found
    assert ("cfg.secret", "placeholder_value") in found

    excl_min_issues = validate_argument_constraints(
        {"val": 0.0, "label": "   "},
        schema=nested_schema,
    )
    excl_reasons = {(item["field"], item["reason"]) for item in excl_min_issues}
    assert ("val", "not_above_exclusive_minimum") in excl_reasons
    assert ("label", "invalid_format") in excl_reasons


def test_datetime_and_ipv4_format_validation() -> None:
    from agentheal.core import BadArgsDetector, ToolCallRecord, ToolSpec

    schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "created_at": {"type": "string", "format": "date-time"},
            "ip": {"type": "string", "format": "ipv4"},
        },
        "required": ["created_at", "ip"],
    }
    valid = validate_argument_constraints(
        {"created_at": "2026-03-15T10:30:00Z", "ip": "192.168.1.10"},
        schema=schema,
    )
    assert valid == []

    invalid = validate_argument_constraints(
        {"created_at": "2026-03-15", "ip": "999.0.0.1"},
        schema=schema,
    )
    reasons = {(v["field"], v["reason"]) for v in invalid}
    assert ("created_at", "invalid_format") in reasons
    assert ("ip", "invalid_format") in reasons

    detector = BadArgsDetector()
    spec = ToolSpec(name="log_event", input_schema=schema)
    detection = detector.detect(
        ToolCallRecord(
            tool_name="log_event",
            arguments={"created_at": "not-a-timestamp", "ip": "::1"},
        ),
        registry={"log_event": spec},
    )
    assert detection is not None
    violations = detection.details.get("violations", [])
    det_reasons = {(v["field"], v["reason"]) for v in violations}
    assert ("created_at", "invalid_format") in det_reasons
    assert ("ip", "invalid_format") in det_reasons
