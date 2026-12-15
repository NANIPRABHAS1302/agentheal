from __future__ import annotations

import datetime
import difflib
import hashlib
import json
import math
import re
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, ClassVar

from agentheal.core.schema import matches_json_type
from agentheal.core.types import (
    FailureDetection,
    FailureType,
    ToolCallRecord,
    ToolSpec,
    canonical_json,
    serialize_value,
)

INTENT_FILL_FIELD_NAMES = frozenset({"query", "prompt", "text", "question", "input", "search"})
QUERY_BROADEN_KEYS = frozenset({"query", "q", "search", "keyword", "keywords"})
PLACEHOLDER_CHECK_PATTERN = re.compile(r"^(<[a-zA-Z0-9_\-\s]+>|\{\{\s*[a-zA-Z0-9_.\-]+\s*\}\})$")
PLACEHOLDER_TOKENS = frozenset(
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
SLASH_MDY_PATTERN = re.compile(r"^(\d{1,2})/(\d{1,2})/(\d{4})$")
SLASH_YMD_PATTERN = re.compile(r"^(\d{4})/(\d{1,2})/(\d{1,2})$")


def _normalize_slash_date(value: str) -> str | None:
    mdy_match = SLASH_MDY_PATTERN.match(value)
    if mdy_match is not None:
        month, day, year = (int(group) for group in mdy_match.groups())
    else:
        ymd_match = SLASH_YMD_PATTERN.match(value)
        if ymd_match is None:
            return None
        year, month, day = (int(group) for group in ymd_match.groups())
    try:
        return datetime.date(year, month, day).isoformat()
    except ValueError:
        return None


class RecoveryStrategy(str, Enum):
    REPAIR_ARGS = "repair_args"
    RETRY_BACKOFF = "retry_backoff"
    FALLBACK_TOOL = "fallback_tool"
    REPLAN = "replan"
    ESCALATE = "escalate"


class RecoveryDecision(str, Enum):
    RETRY_WITH_ARGS = "retry_with_args"
    SWITCH_TOOL = "switch_tool"
    REPLAN = "replan"
    ESCALATE = "escalate"
    SKIP = "skip"


class EscalationError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        detection: FailureDetection,
        attempts: int,
        history: Sequence[ToolCallRecord] = (),
        payload: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.detection = detection
        self.attempts = attempts
        self.history: tuple[ToolCallRecord, ...] = tuple(history)
        self.payload: dict[str, Any] = dict(payload) if payload else {}


@dataclass
class RecoveryContext:
    record: ToolCallRecord
    detection: FailureDetection
    attempt: int = 1
    history: tuple[ToolCallRecord, ...] = ()
    registry: Mapping[str, ToolSpec] = field(default_factory=dict)
    tools: Mapping[str, Callable[..., Any]] = field(default_factory=dict)
    default_values: Mapping[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RecoveryAction:
    policy_name: str
    strategy: RecoveryStrategy
    decision: RecoveryDecision
    tool_name: str | None = None
    arguments: dict[str, Any] | None = None
    delay_seconds: float = 0.0
    extra_tokens: int = 0
    reason: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_name": self.policy_name,
            "strategy": self.strategy.value,
            "decision": self.decision.value,
            "tool_name": self.tool_name,
            "arguments": serialize_value(self.arguments),
            "delay_seconds": self.delay_seconds,
            "extra_tokens": self.extra_tokens,
            "reason": self.reason,
            "details": serialize_value(self.details),
        }


class RecoveryPolicy(ABC):
    strategy: ClassVar[RecoveryStrategy]
    handled_failures: ClassVar[frozenset[FailureType]]

    @property
    def name(self) -> str:
        return type(self).__name__

    def can_handle(self, context: RecoveryContext) -> bool:
        return context.detection.failure_type in self.handled_failures

    @abstractmethod
    def recover(self, context: RecoveryContext) -> RecoveryAction:
        raise NotImplementedError


def _coerce_value(value: Any, expected_type: str) -> tuple[bool, Any]:
    if matches_json_type(value, expected_type):
        return True, value

    if expected_type == "integer":
        if isinstance(value, bool):
            return False, value
        if isinstance(value, float) and math.isfinite(value) and value.is_integer():
            return True, int(value)
        if isinstance(value, str):
            stripped = value.strip()
            if stripped:
                try:
                    return True, int(stripped)
                except ValueError:
                    try:
                        as_float = float(stripped)
                        if math.isfinite(as_float) and as_float.is_integer():
                            return True, int(as_float)
                    except ValueError:
                        return False, value
        return False, value

    if expected_type == "number":
        if isinstance(value, bool):
            return False, value
        if isinstance(value, str):
            stripped = value.strip()
            try:
                parsed_float = float(stripped)
                if math.isfinite(parsed_float):
                    return True, parsed_float
            except ValueError:
                return False, value
        return False, value

    if expected_type == "boolean":
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in {"true", "1", "yes", "on"}:
                return True, True
            if lowered in {"false", "0", "no", "off"}:
                return True, False
        if isinstance(value, int) and value in {0, 1}:
            return True, bool(value)
        return False, value

    if expected_type == "string":
        if value is None:
            return False, value
        if isinstance(value, bool):
            return True, "true" if value else "false"
        if isinstance(value, (int, float)):
            return True, str(value)
        return False, value

    if expected_type == "array":
        if isinstance(value, str):
            stripped = value.strip()
            if stripped.startswith("["):
                try:
                    parsed: Any = json.loads(stripped)
                    if isinstance(parsed, list):
                        return True, parsed
                except ValueError:
                    pass
            if "," in stripped:
                return True, [part.strip() for part in stripped.split(",") if part.strip()]
            if stripped:
                return True, [stripped]
        elif value is not None:
            return True, [value]
        return False, value

    if expected_type == "object":
        if isinstance(value, str):
            stripped = value.strip()
            if stripped.startswith("{"):
                try:
                    parsed_obj: Any = json.loads(stripped)
                    if isinstance(parsed_obj, dict):
                        return True, parsed_obj
                except ValueError:
                    return False, value
        return False, value

    return False, value


def _is_placeholder(value: str) -> bool:
    stripped = value.strip()
    if not stripped:
        return False
    if stripped.lower() in PLACEHOLDER_TOKENS:
        return True
    return PLACEHOLDER_CHECK_PATTERN.match(stripped) is not None


class RepairArgs(RecoveryPolicy):
    strategy: ClassVar[RecoveryStrategy] = RecoveryStrategy.REPAIR_ARGS
    handled_failures: ClassVar[frozenset[FailureType]] = frozenset(
        {FailureType.SCHEMA_VIOLATION, FailureType.BAD_ARGS}
    )

    def __init__(
        self,
        *,
        defaults: Mapping[str, Any] | None = None,
        aliases: Mapping[str, str] | None = None,
        coerce_types: bool = True,
        strip_unexpected: bool = True,
        clamp_bounds: bool = True,
        fuzzy_key_threshold: float = 0.72,
        token_overhead: int = 12,
        custom_repairer: Callable[[RecoveryContext, dict[str, Any]], dict[str, Any] | None]
        | None = None,
    ) -> None:
        self._defaults = dict(defaults) if defaults else {}
        self._aliases = dict(aliases) if aliases else {}
        self._coerce_types = coerce_types
        self._strip_unexpected = strip_unexpected
        self._clamp_bounds = clamp_bounds
        self._fuzzy_key_threshold = fuzzy_key_threshold
        self._token_overhead = token_overhead
        self._custom_repairer = custom_repairer

    def _resolve_default(
        self,
        field_name: str,
        prop_schema: Mapping[str, Any],
        context: RecoveryContext,
    ) -> tuple[bool, Any]:
        if field_name in self._defaults:
            return True, self._defaults[field_name]
        if field_name in context.default_values:
            return True, context.default_values[field_name]
        if "default" in prop_schema:
            return True, prop_schema["default"]
        raw_enum = prop_schema.get("enum")
        if isinstance(raw_enum, Sequence) and not isinstance(raw_enum, (str, bytes)) and raw_enum:
            return True, raw_enum[0]
        if (
            prop_schema.get("type") == "string"
            and field_name.lower() in INTENT_FILL_FIELD_NAMES
            and context.record.intent.strip()
        ):
            return True, context.record.intent.strip()
        return False, None

    def _repair_field_value(
        self,
        field_name: str,
        value: Any,
        prop_schema: Mapping[str, Any],
        context: RecoveryContext,
        changes: list[str],
    ) -> Any:
        updated = value

        expected_type = prop_schema.get("type")
        if self._coerce_types:
            if isinstance(expected_type, str) and not matches_json_type(updated, expected_type):
                ok, coerced = _coerce_value(updated, expected_type)
                if ok:
                    updated = coerced
                    changes.append(f"coerced:{field_name}->{expected_type}")
            elif isinstance(expected_type, Sequence) and not isinstance(
                expected_type, (str, bytes)
            ):
                type_names = [str(item) for item in expected_type]
                if not any(matches_json_type(updated, item) for item in type_names):
                    for candidate_type in type_names:
                        if candidate_type == "null":
                            continue
                        ok, coerced = _coerce_value(updated, candidate_type)
                        if ok:
                            updated = coerced
                            changes.append(f"coerced:{field_name}->{candidate_type}")
                            break

        if isinstance(updated, float) and not math.isfinite(updated):
            has_def, def_val = self._resolve_default(field_name, prop_schema, context)
            if has_def and isinstance(def_val, (int, float)):
                updated = def_val
            elif isinstance(prop_schema.get("minimum"), (int, float)):
                updated = float(prop_schema["minimum"])
            else:
                updated = 0.0
            changes.append(f"replaced_non_finite:{field_name}")

        if isinstance(updated, str):
            trimmed = updated.strip()
            if trimmed != updated and trimmed:
                updated = trimmed
                changes.append(f"trimmed:{field_name}")
            elif trimmed == "" or _is_placeholder(updated):
                has_def, def_val = self._resolve_default(field_name, prop_schema, context)
                if has_def and isinstance(def_val, str) and def_val.strip():
                    updated = def_val
                    changes.append(f"filled_invalid_string:{field_name}")

            if prop_schema.get("format") == "date":
                normalized_date = _normalize_slash_date(updated)
                if normalized_date is not None and normalized_date != updated:
                    updated = normalized_date
                    changes.append(f"normalized_date:{field_name}")

            max_len = prop_schema.get("maxLength")
            if isinstance(max_len, int) and len(updated) > max_len:
                updated = updated[:max_len]
                changes.append(f"truncated:{field_name}")

        raw_enum = prop_schema.get("enum")
        has_enum = (
            isinstance(raw_enum, Sequence)
            and not isinstance(raw_enum, (str, bytes))
            and bool(raw_enum)
        )
        if has_enum and isinstance(raw_enum, Sequence):
            enum_mismatch = updated not in raw_enum or any(
                isinstance(updated, bool) != isinstance(item, bool)
                for item in raw_enum
                if updated == item
            )
            if enum_mismatch:
                matched_enum: Any = None
                if isinstance(updated, str):
                    str_choices = [item for item in raw_enum if isinstance(item, str)]
                    lower_map = {item.lower(): item for item in str_choices}
                    if updated.lower() in lower_map:
                        matched_enum = lower_map[updated.lower()]
                    else:
                        close = difflib.get_close_matches(
                            updated.lower(),
                            list(lower_map.keys()),
                            n=1,
                            cutoff=0.5,
                        )
                        if close:
                            matched_enum = lower_map[close[0]]
                if matched_enum is None:
                    matched_enum = raw_enum[0]
                updated = matched_enum
                changes.append(f"snapped_enum:{field_name}")

        if (
            self._clamp_bounds
            and isinstance(updated, (int, float))
            and not isinstance(updated, bool)
        ):
            minimum = prop_schema.get("minimum")
            if isinstance(minimum, (int, float)) and updated < minimum:
                updated = int(minimum) if expected_type == "integer" else minimum
                changes.append(f"clamped_min:{field_name}")
            maximum = prop_schema.get("maximum")
            if isinstance(maximum, (int, float)) and updated > maximum:
                updated = int(maximum) if expected_type == "integer" else maximum
                changes.append(f"clamped_max:{field_name}")
            excl_min = prop_schema.get("exclusiveMinimum")
            if isinstance(excl_min, (int, float)) and updated <= excl_min:
                step = 1 if expected_type == "integer" else 0.001
                updated = int(excl_min + step) if expected_type == "integer" else excl_min + step
                changes.append(f"clamped_exclusive_min:{field_name}")
            excl_max = prop_schema.get("exclusiveMaximum")
            if isinstance(excl_max, (int, float)) and updated >= excl_max:
                step = 1 if expected_type == "integer" else 0.001
                updated = int(excl_max - step) if expected_type == "integer" else excl_max - step
                changes.append(f"clamped_exclusive_max:{field_name}")

        if isinstance(updated, list):
            if prop_schema.get("uniqueItems") is True:
                deduped: list[Any] = []
                seen_keys: set[str] = set()
                for item in updated:
                    key = canonical_json(item)
                    if key not in seen_keys:
                        seen_keys.add(key)
                        deduped.append(item)
                if len(deduped) != len(updated):
                    updated = deduped
                    changes.append(f"deduplicated:{field_name}")
            max_items = prop_schema.get("maxItems")
            if isinstance(max_items, int) and len(updated) > max_items:
                updated = updated[:max_items]
                changes.append(f"truncated_items:{field_name}")
            items_schema = prop_schema.get("items")
            if isinstance(items_schema, Mapping):
                repaired_items = [
                    self._repair_field_value(
                        f"{field_name}[{idx}]",
                        item,
                        items_schema,
                        context,
                        changes,
                    )
                    for idx, item in enumerate(updated)
                ]
                updated = repaired_items

        return updated

    def recover(self, context: RecoveryContext) -> RecoveryAction:
        if not self.can_handle(context):
            return RecoveryAction(
                policy_name=self.name,
                strategy=self.strategy,
                decision=RecoveryDecision.SKIP,
                reason="Failure type not handled by RepairArgs",
            )

        raw_args: Any = context.record.arguments
        if not isinstance(raw_args, Mapping):
            return RecoveryAction(
                policy_name=self.name,
                strategy=self.strategy,
                decision=RecoveryDecision.SKIP,
                reason="Arguments are not a mapping and cannot be repaired",
            )

        repaired: dict[str, Any] = dict(raw_args)
        changes: list[str] = []

        spec = context.registry.get(context.record.tool_name)
        input_schema: Mapping[str, Any] = spec.input_schema if spec is not None else {}
        raw_props = input_schema.get("properties")
        props_map: Mapping[str, Any] = raw_props if isinstance(raw_props, Mapping) else {}
        raw_required = input_schema.get("required")
        required_fields = (
            [str(item) for item in raw_required]
            if isinstance(raw_required, Sequence) and not isinstance(raw_required, (str, bytes))
            else []
        )

        for src_key, target_key in self._aliases.items():
            if src_key in repaired and target_key not in repaired:
                repaired[target_key] = repaired.pop(src_key)
                changes.append(f"aliased:{src_key}->{target_key}")

        if props_map:
            unknown_keys = [key for key in list(repaired.keys()) if key not in props_map]
            missing_props = [key for key in props_map if key not in repaired]
            for unknown_key in unknown_keys:
                best_matches = difflib.get_close_matches(
                    unknown_key,
                    missing_props,
                    n=1,
                    cutoff=self._fuzzy_key_threshold,
                )
                if best_matches:
                    matched_target = best_matches[0]
                    repaired[matched_target] = repaired.pop(unknown_key)
                    missing_props.remove(matched_target)
                    changes.append(f"renamed_typo:{unknown_key}->{matched_target}")

            if self._strip_unexpected and input_schema.get("additionalProperties") is False:
                for extra_key in [key for key in list(repaired.keys()) if key not in props_map]:
                    repaired.pop(extra_key)
                    changes.append(f"stripped_unexpected:{extra_key}")

        for req_field in required_fields:
            if req_field not in repaired:
                prop_raw = props_map.get(req_field)
                prop_schema: Mapping[str, Any] = prop_raw if isinstance(prop_raw, Mapping) else {}
                has_def, def_val = self._resolve_default(req_field, prop_schema, context)
                if has_def:
                    repaired[req_field] = def_val
                    changes.append(f"filled_required:{req_field}")

        for key in list(repaired.keys()):
            prop_raw = props_map.get(key)
            prop_schema = prop_raw if isinstance(prop_raw, Mapping) else {}
            repaired[key] = self._repair_field_value(
                key,
                repaired[key],
                prop_schema,
                context,
                changes,
            )

        if self._custom_repairer is not None:
            custom_out = self._custom_repairer(context, dict(repaired))
            if custom_out is not None and canonical_json(custom_out) != canonical_json(repaired):
                repaired = dict(custom_out)
                changes.append("custom_repairer_applied")

        if canonical_json(repaired) == canonical_json(raw_args):
            return RecoveryAction(
                policy_name=self.name,
                strategy=self.strategy,
                decision=RecoveryDecision.SKIP,
                reason="No deterministic argument repairs available",
            )

        return RecoveryAction(
            policy_name=self.name,
            strategy=self.strategy,
            decision=RecoveryDecision.RETRY_WITH_ARGS,
            tool_name=context.record.tool_name,
            arguments=repaired,
            extra_tokens=self._token_overhead,
            reason=f"Repaired arguments for '{context.record.tool_name}' ({', '.join(changes)})",
            details={"changes": changes},
        )


class RetryBackoff(RecoveryPolicy):
    strategy: ClassVar[RecoveryStrategy] = RecoveryStrategy.RETRY_BACKOFF
    handled_failures: ClassVar[frozenset[FailureType]] = frozenset(
        {FailureType.TIMEOUT, FailureType.EMPTY_RESULT}
    )

    def __init__(
        self,
        *,
        max_retries: int = 3,
        base_delay_seconds: float = 0.05,
        backoff_factor: float = 2.0,
        max_delay_seconds: float = 5.0,
        jitter_ratio: float = 0.0,
        handled_failure_types: Sequence[FailureType] | None = None,
    ) -> None:
        if max_retries < 1:
            raise ValueError("max_retries must be at least 1")
        if base_delay_seconds < 0.0:
            raise ValueError("base_delay_seconds must be non-negative")
        if backoff_factor < 1.0:
            raise ValueError("backoff_factor must be at least 1.0")
        self._max_retries = max_retries
        self._base_delay_seconds = base_delay_seconds
        self._backoff_factor = backoff_factor
        self._max_delay_seconds = max_delay_seconds
        self._jitter_ratio = jitter_ratio
        self._failure_types = (
            frozenset(handled_failure_types)
            if handled_failure_types is not None
            else self.handled_failures
        )

    def can_handle(self, context: RecoveryContext) -> bool:
        return context.detection.failure_type in self._failure_types

    def compute_delay(self, retry_index: int, call_id: str) -> float:
        raw_delay = self._base_delay_seconds * (self._backoff_factor ** (retry_index - 1))
        bounded = min(self._max_delay_seconds, raw_delay)
        if self._jitter_ratio <= 0.0 or bounded == 0.0:
            return round(bounded, 6)
        digest = hashlib.sha256(f"{call_id}:{retry_index}".encode()).digest()
        unit = int.from_bytes(digest[:4], "big") / float(0xFFFFFFFF)
        jitter = bounded * self._jitter_ratio * unit
        return round(min(self._max_delay_seconds, bounded + jitter), 6)

    def recover(self, context: RecoveryContext) -> RecoveryAction:
        if not self.can_handle(context):
            return RecoveryAction(
                policy_name=self.name,
                strategy=self.strategy,
                decision=RecoveryDecision.SKIP,
                reason="Failure type not handled by RetryBackoff",
            )

        retry_count = int(context.metadata.get("retry_backoff_count", 0)) + 1
        if retry_count > self._max_retries:
            return RecoveryAction(
                policy_name=self.name,
                strategy=self.strategy,
                decision=RecoveryDecision.SKIP,
                reason=f"RetryBackoff exhausted ({self._max_retries} retries)",
            )

        delay = self.compute_delay(retry_count, context.record.call_id)
        return RecoveryAction(
            policy_name=self.name,
            strategy=self.strategy,
            decision=RecoveryDecision.RETRY_WITH_ARGS,
            tool_name=context.record.tool_name,
            arguments=dict(context.record.arguments),
            delay_seconds=delay,
            extra_tokens=0,
            reason=(
                f"Retrying '{context.record.tool_name}' after {delay:.4f}s "
                f"(retry {retry_count}/{self._max_retries})"
            ),
            details={
                "retry_index": retry_count,
                "max_retries": self._max_retries,
                "delay_seconds": delay,
            },
        )


class FallbackTool(RecoveryPolicy):
    strategy: ClassVar[RecoveryStrategy] = RecoveryStrategy.FALLBACK_TOOL
    handled_failures: ClassVar[frozenset[FailureType]] = frozenset(
        {
            FailureType.WRONG_TOOL,
            FailureType.TIMEOUT,
            FailureType.EMPTY_RESULT,
            FailureType.SCHEMA_VIOLATION,
            FailureType.BAD_ARGS,
        }
    )

    def __init__(
        self,
        *,
        fallback_map: Mapping[str, str | Sequence[str]] | None = None,
        arg_adapters: Mapping[tuple[str, str], Callable[[dict[str, Any]], dict[str, Any]]]
        | None = None,
        use_detector_suggestions: bool = True,
        token_overhead: int = 16,
    ) -> None:
        normalized: dict[str, tuple[str, ...]] = {}
        if fallback_map:
            for source, targets in fallback_map.items():
                if isinstance(targets, str):
                    normalized[source] = (targets,)
                else:
                    normalized[source] = tuple(str(item) for item in targets)
        self._fallback_map = normalized
        self._arg_adapters = dict(arg_adapters) if arg_adapters else {}
        self._use_detector_suggestions = use_detector_suggestions
        self._token_overhead = token_overhead

    def _collect_candidates(self, context: RecoveryContext) -> list[str]:
        candidates: list[str] = []
        source_tool = context.record.tool_name
        if source_tool in self._fallback_map:
            candidates.extend(self._fallback_map[source_tool])
        if self._use_detector_suggestions:
            suggested = context.detection.details.get("suggested_tools")
            if isinstance(suggested, Sequence) and not isinstance(suggested, (str, bytes)):
                for item in suggested:
                    name = str(item)
                    if name not in candidates:
                        candidates.append(name)
        return candidates

    def _adapt_arguments(
        self,
        source_tool: str,
        target_tool: str,
        arguments: Mapping[str, Any],
        registry: Mapping[str, ToolSpec],
    ) -> dict[str, Any]:
        adapted = dict(arguments)
        adapter_fn = self._arg_adapters.get((source_tool, target_tool))
        if adapter_fn is not None:
            return dict(adapter_fn(adapted))
        target_spec = registry.get(target_tool)
        if target_spec is not None and target_spec.input_schema:
            raw_props = target_spec.input_schema.get("properties")
            if (
                isinstance(raw_props, Mapping)
                and target_spec.input_schema.get("additionalProperties") is False
            ):
                adapted = {k: v for k, v in adapted.items() if k in raw_props}
        return adapted

    def recover(self, context: RecoveryContext) -> RecoveryAction:
        if not self.can_handle(context):
            return RecoveryAction(
                policy_name=self.name,
                strategy=self.strategy,
                decision=RecoveryDecision.SKIP,
                reason="Failure type not handled by FallbackTool",
            )

        attempted_raw = context.metadata.get("attempted_tools", ())
        attempted_tools = {str(item) for item in attempted_raw}
        attempted_tools.add(context.record.tool_name)

        available_names = set(context.tools.keys()) | set(context.registry.keys())
        candidates = self._collect_candidates(context)

        selected: str | None = None
        for candidate in candidates:
            if candidate in attempted_tools:
                continue
            if available_names and candidate not in available_names:
                continue
            selected = candidate
            break

        if selected is None:
            return RecoveryAction(
                policy_name=self.name,
                strategy=self.strategy,
                decision=RecoveryDecision.SKIP,
                reason=f"No untried fallback tool available for '{context.record.tool_name}'",
            )

        adapted_args = self._adapt_arguments(
            context.record.tool_name,
            selected,
            context.record.arguments,
            context.registry,
        )
        return RecoveryAction(
            policy_name=self.name,
            strategy=self.strategy,
            decision=RecoveryDecision.SWITCH_TOOL,
            tool_name=selected,
            arguments=adapted_args,
            extra_tokens=self._token_overhead,
            reason=f"Switching from '{context.record.tool_name}' to fallback tool '{selected}'",
            details={
                "from_tool": context.record.tool_name,
                "to_tool": selected,
            },
        )


class Replan(RecoveryPolicy):
    strategy: ClassVar[RecoveryStrategy] = RecoveryStrategy.REPLAN
    handled_failures: ClassVar[frozenset[FailureType]] = frozenset(
        {
            FailureType.LOOP,
            FailureType.WRONG_TOOL,
            FailureType.EMPTY_RESULT,
            FailureType.BAD_ARGS,
            FailureType.TIMEOUT,
        }
    )

    def __init__(
        self,
        *,
        planner: Callable[[RecoveryContext], tuple[str, dict[str, Any]] | None] | None = None,
        max_replans: int = 2,
        token_overhead: int = 48,
    ) -> None:
        if max_replans < 1:
            raise ValueError("max_replans must be at least 1")
        self._planner = planner
        self._max_replans = max_replans
        self._token_overhead = token_overhead

    def _seen_signatures(self, context: RecoveryContext) -> set[str]:
        signatures = {item.signature_key() for item in context.history}
        signatures.add(context.record.signature_key())
        return signatures

    def _deterministic_replan(
        self,
        context: RecoveryContext,
        seen_signatures: set[str],
    ) -> tuple[str, dict[str, Any], str] | None:
        attempted_raw = context.metadata.get("attempted_tools", ())
        attempted_tools = {str(item) for item in attempted_raw}
        attempted_tools.add(context.record.tool_name)

        suggested = context.detection.details.get("suggested_tools")
        if isinstance(suggested, Sequence) and not isinstance(suggested, (str, bytes)):
            available = set(context.tools.keys()) | set(context.registry.keys())
            for item in suggested:
                cand = str(item)
                if cand not in attempted_tools and (not available or cand in available):
                    return cand, dict(context.record.arguments), "suggested_tool_replan"

        if context.detection.failure_type in {FailureType.EMPTY_RESULT, FailureType.LOOP}:
            mutated = dict(context.record.arguments)
            changed = False
            for key, val in list(mutated.items()):
                if key.lower() in QUERY_BROADEN_KEYS and isinstance(val, str):
                    words = [w for w in val.replace('"', "").split() if w]
                    if len(words) > 1:
                        mutated[key] = " ".join(words[:-1])
                        changed = True
                        break
            if not changed:
                spec = context.registry.get(context.record.tool_name)
                required_set = set()
                if spec is not None and spec.input_schema:
                    raw_req = spec.input_schema.get("required")
                    if isinstance(raw_req, Sequence) and not isinstance(raw_req, (str, bytes)):
                        required_set = {str(r) for r in raw_req}
                optional_keys = [k for k in mutated if k not in required_set]
                if optional_keys:
                    mutated.pop(optional_keys[-1])
                    changed = True

            if changed:
                candidate_sig = f"{context.record.tool_name}:{canonical_json(mutated)}"
                if candidate_sig not in seen_signatures:
                    return context.record.tool_name, mutated, "relaxed_arguments_replan"

        available_alternatives = sorted(
            (set(context.tools.keys()) | set(context.registry.keys())) - attempted_tools
        )
        for alt_tool in available_alternatives:
            alt_args = dict(context.record.arguments)
            alt_spec = context.registry.get(alt_tool)
            if alt_spec is not None and alt_spec.input_schema:
                raw_props = alt_spec.input_schema.get("properties")
                if (
                    isinstance(raw_props, Mapping)
                    and alt_spec.input_schema.get("additionalProperties") is False
                ):
                    alt_args = {k: v for k, v in alt_args.items() if k in raw_props}
            candidate_sig = f"{alt_tool}:{canonical_json(alt_args)}"
            if candidate_sig not in seen_signatures:
                return alt_tool, alt_args, "alternate_tool_replan"

        return None

    def recover(self, context: RecoveryContext) -> RecoveryAction:
        if not self.can_handle(context):
            return RecoveryAction(
                policy_name=self.name,
                strategy=self.strategy,
                decision=RecoveryDecision.SKIP,
                reason="Failure type not handled by Replan",
            )

        replan_count = int(context.metadata.get("replan_count", 0))
        if replan_count >= self._max_replans:
            return RecoveryAction(
                policy_name=self.name,
                strategy=self.strategy,
                decision=RecoveryDecision.SKIP,
                reason=f"Replan budget exhausted ({self._max_replans} replans)",
            )

        seen_signatures = self._seen_signatures(context)

        if self._planner is not None:
            planned = self._planner(context)
            if planned is not None:
                new_tool, new_args = planned
                candidate_sig = f"{new_tool}:{canonical_json(new_args)}"
                if candidate_sig not in seen_signatures:
                    return RecoveryAction(
                        policy_name=self.name,
                        strategy=self.strategy,
                        decision=RecoveryDecision.REPLAN,
                        tool_name=new_tool,
                        arguments=dict(new_args),
                        extra_tokens=self._token_overhead,
                        reason=f"Replanned via custom planner to tool '{new_tool}'",
                        details={
                            "replan_source": "custom_planner",
                            "replan_index": replan_count + 1,
                        },
                    )

        deterministic = self._deterministic_replan(context, seen_signatures)
        if deterministic is None:
            return RecoveryAction(
                policy_name=self.name,
                strategy=self.strategy,
                decision=RecoveryDecision.SKIP,
                reason="Unable to construct a novel recovery plan",
            )

        target_tool, target_args, source = deterministic
        return RecoveryAction(
            policy_name=self.name,
            strategy=self.strategy,
            decision=RecoveryDecision.REPLAN,
            tool_name=target_tool,
            arguments=target_args,
            extra_tokens=self._token_overhead,
            reason=f"Replanned ({source}) to tool '{target_tool}'",
            details={
                "replan_source": source,
                "replan_index": replan_count + 1,
            },
        )


class Escalate(RecoveryPolicy):
    strategy: ClassVar[RecoveryStrategy] = RecoveryStrategy.ESCALATE
    handled_failures: ClassVar[frozenset[FailureType]] = frozenset(FailureType)

    def __init__(
        self,
        *,
        raise_error: bool = True,
        on_escalate: Callable[[RecoveryContext], Any] | None = None,
        fallback_value: Any = None,
    ) -> None:
        self._raise_error = raise_error
        self._on_escalate = on_escalate
        self._fallback_value = fallback_value

    @property
    def raise_error(self) -> bool:
        return self._raise_error

    @property
    def on_escalate(self) -> Callable[[RecoveryContext], Any] | None:
        return self._on_escalate

    @property
    def fallback_value(self) -> Any:
        return self._fallback_value

    def recover(self, context: RecoveryContext) -> RecoveryAction:
        return RecoveryAction(
            policy_name=self.name,
            strategy=self.strategy,
            decision=RecoveryDecision.ESCALATE,
            tool_name=context.record.tool_name,
            arguments=dict(context.record.arguments),
            extra_tokens=0,
            reason=(
                f"Escalating unrecovered {context.detection.failure_type.value} "
                f"for '{context.record.tool_name}': {context.detection.message}"
            ),
            details={
                "raise_error": self._raise_error,
                "failure_type": context.detection.failure_type.value,
                "detection_message": context.detection.message,
                "attempt": context.attempt,
            },
        )
