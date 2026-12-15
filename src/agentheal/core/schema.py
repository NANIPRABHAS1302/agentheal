from __future__ import annotations

import datetime
import inspect
import ipaddress
import math
import re
import types
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints
from urllib.parse import urlparse

from agentheal.core.types import canonical_json, serialize_value

EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
PLACEHOLDER_EXACT = frozenset(
    {
        "<todo>",
        "<placeholder>",
        "<insert_here>",
        "your_api_key",
        "insert_here",
        "tbd",
        "todo",
    }
)
PLACEHOLDER_PATTERNS = (
    re.compile(r"^<[a-zA-Z0-9_\-\s]+>$"),
    re.compile(r"^\{\{\s*[a-zA-Z0-9_.\-]+\s*\}\}$"),
)


@dataclass(frozen=True)
class SchemaValidationResult:
    is_valid: bool
    missing_required: list[str]
    unexpected_fields: list[str]
    type_errors: list[dict[str, Any]]


def python_type_name(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, (list, tuple)):
        return "array"
    if isinstance(value, Mapping):
        return "object"
    return type(value).__name__


def matches_json_type(value: Any, expected_type: str) -> bool:
    if expected_type == "any":
        return True
    if expected_type == "null":
        return value is None
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "array":
        return isinstance(value, (list, tuple))
    if expected_type == "object":
        return isinstance(value, Mapping)
    return True


def validate_schema_structure(
    value: Any,
    schema: Mapping[str, Any],
    path: str = "$",
) -> SchemaValidationResult:
    if not schema:
        return SchemaValidationResult(
            is_valid=True,
            missing_required=[],
            unexpected_fields=[],
            type_errors=[],
        )

    missing_required: list[str] = []
    unexpected_fields: list[str] = []
    type_errors: list[dict[str, Any]] = []

    any_of = schema.get("anyOf")
    if isinstance(any_of, Sequence) and not isinstance(any_of, (str, bytes)):
        sub_results = [
            validate_schema_structure(value, sub, path=path)
            for sub in any_of
            if isinstance(sub, Mapping)
        ]
        if any(res.is_valid for res in sub_results):
            return SchemaValidationResult(
                is_valid=True,
                missing_required=[],
                unexpected_fields=[],
                type_errors=[],
            )
        type_errors.append(
            {
                "field": path,
                "expected": "anyOf",
                "actual": python_type_name(value),
                "value": serialize_value(value),
            }
        )
        return SchemaValidationResult(
            is_valid=False,
            missing_required=missing_required,
            unexpected_fields=unexpected_fields,
            type_errors=type_errors,
        )

    expected_spec = schema.get("type")
    if isinstance(expected_spec, str):
        if not matches_json_type(value, expected_spec):
            type_errors.append(
                {
                    "field": path,
                    "expected": expected_spec,
                    "actual": python_type_name(value),
                    "value": serialize_value(value),
                }
            )
            return SchemaValidationResult(
                is_valid=False,
                missing_required=missing_required,
                unexpected_fields=unexpected_fields,
                type_errors=type_errors,
            )
    elif isinstance(expected_spec, Sequence) and not isinstance(expected_spec, (str, bytes)):
        allowed_types = [str(item) for item in expected_spec]
        if not any(matches_json_type(value, item) for item in allowed_types):
            type_errors.append(
                {
                    "field": path,
                    "expected": allowed_types,
                    "actual": python_type_name(value),
                    "value": serialize_value(value),
                }
            )
            return SchemaValidationResult(
                is_valid=False,
                missing_required=missing_required,
                unexpected_fields=unexpected_fields,
                type_errors=type_errors,
            )

    if isinstance(value, Mapping):
        raw_required = schema.get("required")
        if isinstance(raw_required, Sequence) and not isinstance(raw_required, (str, bytes)):
            for req_field in raw_required:
                req_name = str(req_field)
                if req_name not in value:
                    qualified = req_name if path == "$" else f"{path}.{req_name}"
                    missing_required.append(qualified)

        raw_props = schema.get("properties")
        props_map: Mapping[str, Any] = raw_props if isinstance(raw_props, Mapping) else {}

        if schema.get("additionalProperties") is False and isinstance(raw_props, Mapping):
            for actual_key in value:
                key_str = str(actual_key)
                if key_str not in props_map:
                    qualified = key_str if path == "$" else f"{path}.{key_str}"
                    unexpected_fields.append(qualified)

        for prop_name, prop_schema in props_map.items():
            if prop_name in value and isinstance(prop_schema, Mapping):
                child_path = str(prop_name) if path == "$" else f"{path}.{prop_name}"
                child_res = validate_schema_structure(
                    value[prop_name],
                    prop_schema,
                    path=child_path,
                )
                missing_required.extend(child_res.missing_required)
                unexpected_fields.extend(child_res.unexpected_fields)
                type_errors.extend(child_res.type_errors)

    if isinstance(value, (list, tuple)):
        items_schema = schema.get("items")
        if isinstance(items_schema, Mapping):
            for idx, elem in enumerate(value):
                child_res = validate_schema_structure(
                    elem,
                    items_schema,
                    path=f"{path}[{idx}]",
                )
                missing_required.extend(child_res.missing_required)
                unexpected_fields.extend(child_res.unexpected_fields)
                type_errors.extend(child_res.type_errors)

    is_valid = not (missing_required or unexpected_fields or type_errors)
    return SchemaValidationResult(
        is_valid=is_valid,
        missing_required=missing_required,
        unexpected_fields=unexpected_fields,
        type_errors=type_errors,
    )


def _enum_contains(allowed_values: Sequence[Any], candidate: Any) -> bool:
    for allowed in allowed_values:
        if isinstance(candidate, bool) != isinstance(allowed, bool):
            continue
        if candidate == allowed:
            return True
    return False


def _is_valid_format(value: str, fmt: str) -> bool:
    if fmt == "email":
        return EMAIL_PATTERN.match(value) is not None
    if fmt in {"uri", "url"}:
        parsed = urlparse(value)
        return parsed.scheme in {"http", "https"} and bool(parsed.netloc)
    if fmt == "date":
        try:
            datetime.date.fromisoformat(value)
            return len(value) == 10
        except ValueError:
            return False
    if fmt == "date-time":
        if "T" not in value and "t" not in value and " " not in value:
            return False
        try:
            datetime.datetime.fromisoformat(value)
            return True
        except ValueError:
            return False
    if fmt == "ipv4":
        try:
            ipaddress.IPv4Address(value)
            return True
        except ValueError:
            return False
    if fmt == "uuid":
        try:
            uuid.UUID(value)
            return True
        except ValueError:
            return False
    if fmt == "non_empty":
        return bool(value.strip())
    return True


def _is_placeholder_string(value: str) -> bool:
    stripped = value.strip()
    if not stripped:
        return False
    if stripped.lower() in PLACEHOLDER_EXACT:
        return True
    return any(pattern.match(stripped) is not None for pattern in PLACEHOLDER_PATTERNS)


def _validate_value_constraints(
    value: Any,
    prop_schema: Mapping[str, Any],
    field_path: str,
    *,
    is_required: bool,
    reject_blank_strings: bool,
    reject_placeholders: bool,
) -> list[dict[str, Any]]:
    violations: list[dict[str, Any]] = []

    if isinstance(value, float) and not math.isfinite(value):
        violations.append(
            {
                "field": field_path,
                "reason": "non_finite_number",
                "value": serialize_value(value),
            }
        )
        return violations

    expected_spec = prop_schema.get("type")
    if isinstance(expected_spec, str) and not matches_json_type(value, expected_spec):
        return violations
    if (
        isinstance(expected_spec, Sequence)
        and not isinstance(expected_spec, (str, bytes))
        and not any(matches_json_type(value, str(item)) for item in expected_spec)
    ):
        return violations

    raw_enum = prop_schema.get("enum")
    if (
        isinstance(raw_enum, Sequence)
        and not isinstance(raw_enum, (str, bytes))
        and not _enum_contains(raw_enum, value)
    ):
        violations.append(
            {
                "field": field_path,
                "reason": "invalid_enum_value",
                "allowed": serialize_value(list(raw_enum)),
                "value": serialize_value(value),
            }
        )

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        minimum = prop_schema.get("minimum")
        if isinstance(minimum, (int, float)) and value < minimum:
            violations.append(
                {
                    "field": field_path,
                    "reason": "below_minimum",
                    "minimum": minimum,
                    "value": value,
                }
            )
        maximum = prop_schema.get("maximum")
        if isinstance(maximum, (int, float)) and value > maximum:
            violations.append(
                {
                    "field": field_path,
                    "reason": "above_maximum",
                    "maximum": maximum,
                    "value": value,
                }
            )
        exclusive_min = prop_schema.get("exclusiveMinimum")
        if isinstance(exclusive_min, (int, float)) and value <= exclusive_min:
            violations.append(
                {
                    "field": field_path,
                    "reason": "not_above_exclusive_minimum",
                    "exclusiveMinimum": exclusive_min,
                    "value": value,
                }
            )
        exclusive_max = prop_schema.get("exclusiveMaximum")
        if isinstance(exclusive_max, (int, float)) and value >= exclusive_max:
            violations.append(
                {
                    "field": field_path,
                    "reason": "not_below_exclusive_maximum",
                    "exclusiveMaximum": exclusive_max,
                    "value": value,
                }
            )

    if isinstance(value, str):
        min_len = prop_schema.get("minLength")
        if isinstance(min_len, int) and len(value) < min_len:
            violations.append(
                {
                    "field": field_path,
                    "reason": "too_short",
                    "minLength": min_len,
                    "actual_length": len(value),
                }
            )
        max_len = prop_schema.get("maxLength")
        if isinstance(max_len, int) and len(value) > max_len:
            violations.append(
                {
                    "field": field_path,
                    "reason": "too_long",
                    "maxLength": max_len,
                    "actual_length": len(value),
                }
            )
        pattern = prop_schema.get("pattern")
        if isinstance(pattern, str) and re.search(pattern, value) is None:
            violations.append(
                {
                    "field": field_path,
                    "reason": "pattern_mismatch",
                    "pattern": pattern,
                    "value": value,
                }
            )
        fmt = prop_schema.get("format")
        if isinstance(fmt, str) and not _is_valid_format(value, fmt):
            violations.append(
                {
                    "field": field_path,
                    "reason": "invalid_format",
                    "format": fmt,
                    "value": value,
                }
            )
        allows_blank = prop_schema.get("allowBlank") is True or min_len == 0
        if (
            reject_blank_strings
            and not allows_blank
            and value.strip() == ""
            and (is_required or len(value) > 0)
        ):
            violations.append(
                {
                    "field": field_path,
                    "reason": "blank_string",
                    "value": value,
                }
            )
        if (
            reject_placeholders
            and prop_schema.get("allowPlaceholders") is not True
            and _is_placeholder_string(value)
        ):
            violations.append(
                {
                    "field": field_path,
                    "reason": "placeholder_value",
                    "value": value,
                }
            )

    if isinstance(value, (list, tuple)):
        min_items = prop_schema.get("minItems")
        if isinstance(min_items, int) and len(value) < min_items:
            violations.append(
                {
                    "field": field_path,
                    "reason": "too_few_items",
                    "minItems": min_items,
                    "actual_items": len(value),
                }
            )
        max_items = prop_schema.get("maxItems")
        if isinstance(max_items, int) and len(value) > max_items:
            violations.append(
                {
                    "field": field_path,
                    "reason": "too_many_items",
                    "maxItems": max_items,
                    "actual_items": len(value),
                }
            )
        if prop_schema.get("uniqueItems") is True:
            seen_keys = {canonical_json(item) for item in value}
            if len(seen_keys) != len(value):
                violations.append(
                    {
                        "field": field_path,
                        "reason": "duplicate_items",
                    }
                )
        items_schema = prop_schema.get("items")
        elem_schema: Mapping[str, Any] = items_schema if isinstance(items_schema, Mapping) else {}
        for idx, elem in enumerate(value):
            violations.extend(
                _validate_value_constraints(
                    elem,
                    elem_schema,
                    f"{field_path}[{idx}]",
                    is_required=False,
                    reject_blank_strings=reject_blank_strings,
                    reject_placeholders=reject_placeholders,
                )
            )

    if isinstance(value, Mapping):
        nested_props = prop_schema.get("properties")
        nested_map: Mapping[str, Any] = nested_props if isinstance(nested_props, Mapping) else {}
        nested_req_raw = prop_schema.get("required")
        nested_req = (
            {str(item) for item in nested_req_raw}
            if isinstance(nested_req_raw, Sequence) and not isinstance(nested_req_raw, (str, bytes))
            else set()
        )
        for child_key, child_val in value.items():
            key_str = str(child_key)
            child_schema_raw = nested_map.get(key_str)
            child_schema: Mapping[str, Any] = (
                child_schema_raw if isinstance(child_schema_raw, Mapping) else {}
            )
            violations.extend(
                _validate_value_constraints(
                    child_val,
                    child_schema,
                    f"{field_path}.{key_str}",
                    is_required=key_str in nested_req,
                    reject_blank_strings=reject_blank_strings,
                    reject_placeholders=reject_placeholders,
                )
            )

    return violations


def validate_argument_constraints(
    arguments: Mapping[str, Any],
    schema: Mapping[str, Any] | None = None,
    validators: Mapping[str, Callable[[Any], bool]] | None = None,
    *,
    reject_blank_strings: bool = True,
    reject_placeholders: bool = True,
) -> list[dict[str, Any]]:
    effective_schema: Mapping[str, Any] = schema or {}
    raw_props = effective_schema.get("properties")
    props_map: Mapping[str, Any] = raw_props if isinstance(raw_props, Mapping) else {}
    raw_req = effective_schema.get("required")
    required_set = (
        {str(item) for item in raw_req}
        if isinstance(raw_req, Sequence) and not isinstance(raw_req, (str, bytes))
        else set()
    )

    violations: list[dict[str, Any]] = []
    for arg_name, arg_value in arguments.items():
        prop_raw = props_map.get(arg_name)
        prop_schema: Mapping[str, Any] = prop_raw if isinstance(prop_raw, Mapping) else {}
        violations.extend(
            _validate_value_constraints(
                arg_value,
                prop_schema,
                arg_name,
                is_required=arg_name in required_set,
                reject_blank_strings=reject_blank_strings,
                reject_placeholders=reject_placeholders,
            )
        )

    if validators:
        for arg_name, validator_fn in validators.items():
            if arg_name in arguments:
                try:
                    passed = bool(validator_fn(arguments[arg_name]))
                except Exception as exc:
                    violations.append(
                        {
                            "field": arg_name,
                            "reason": "custom_validator_exception",
                            "error": str(exc),
                            "value": serialize_value(arguments[arg_name]),
                        }
                    )
                    continue
                if not passed:
                    violations.append(
                        {
                            "field": arg_name,
                            "reason": "custom_validator_failed",
                            "value": serialize_value(arguments[arg_name]),
                        }
                    )

    return violations


def annotation_to_json_schema(annotation: Any) -> dict[str, Any]:
    if annotation is inspect.Parameter.empty or annotation is Any:
        return {}
    if annotation is None or annotation is types.NoneType:
        return {"type": "null"}
    if annotation is bool or annotation == "bool":
        return {"type": "boolean"}
    if annotation is int or annotation == "int":
        return {"type": "integer"}
    if annotation is float or annotation == "float":
        return {"type": "number"}
    if annotation is str or annotation == "str":
        return {"type": "string"}
    if annotation is list or annotation == "list":
        return {"type": "array"}
    if annotation is dict or annotation == "dict":
        return {"type": "object"}

    origin = get_origin(annotation)
    args = get_args(annotation)

    if origin is Literal:
        literal_vals = list(args)
        val_types = {python_type_name(val) for val in literal_vals}
        result: dict[str, Any] = {"enum": literal_vals}
        if len(val_types) == 1:
            result["type"] = next(iter(val_types))
        return result

    if origin in {list, tuple, Sequence}:
        if args:
            return {"type": "array", "items": annotation_to_json_schema(args[0])}
        return {"type": "array"}

    if origin in {dict, Mapping}:
        return {"type": "object"}

    if origin in {Union, types.UnionType}:
        sub_schemas = [annotation_to_json_schema(arg) for arg in args]
        if all(set(sub.keys()) == {"type"} and isinstance(sub["type"], str) for sub in sub_schemas):
            ordered_types: list[str] = []
            for sub in sub_schemas:
                type_str = str(sub["type"])
                if type_str not in ordered_types:
                    ordered_types.append(type_str)
            return {"type": ordered_types}
        return {"anyOf": sub_schemas}

    return {}


def infer_schema_from_callable(fn: Callable[..., Any]) -> dict[str, Any]:
    sig = inspect.signature(fn)
    try:
        hints = get_type_hints(fn)
    except Exception:
        hints = {}

    properties: dict[str, Any] = {}
    required: list[str] = []
    has_var_keyword = False

    for idx, (param_name, param) in enumerate(sig.parameters.items()):
        if idx == 0 and param_name in {"self", "cls"}:
            continue
        if param.kind is inspect.Parameter.VAR_POSITIONAL:
            continue
        if param.kind is inspect.Parameter.VAR_KEYWORD:
            has_var_keyword = True
            continue

        resolved_ann = hints.get(param_name, param.annotation)
        properties[param_name] = annotation_to_json_schema(resolved_ann)
        if param.default is inspect.Parameter.empty:
            required.append(param_name)

    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": has_var_keyword,
    }
