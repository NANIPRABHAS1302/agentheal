from __future__ import annotations

import difflib
import re
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

from agentheal.core.schema import validate_argument_constraints, validate_schema_structure
from agentheal.core.types import (
    FailureDetection,
    FailureType,
    Severity,
    ToolCallRecord,
    ToolSpec,
)

WORD_TOKEN_PATTERN = re.compile(r"[a-z0-9]{2,}")
STOP_WORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "into",
        "using",
        "use",
        "tool",
        "call",
        "get",
        "run",
    }
)


def _tokenize(text: str) -> set[str]:
    return {
        tok
        for tok in WORD_TOKEN_PATTERN.findall(text.lower())
        if tok not in STOP_WORDS
    }


class FailureDetector(ABC):
    failure_type: ClassVar[FailureType]

    @property
    def name(self) -> str:
        return type(self).__name__

    @abstractmethod
    def detect(
        self,
        record: ToolCallRecord,
        history: Sequence[ToolCallRecord] = (),
        registry: Mapping[str, ToolSpec] | None = None,
    ) -> FailureDetection | None:
        raise NotImplementedError


class WrongToolDetector(FailureDetector):
    failure_type: ClassVar[FailureType] = FailureType.WRONG_TOOL

    def __init__(
        self,
        *,
        min_intent_score: float = 2.0,
        max_suggestions: int = 3,
    ) -> None:
        self._min_intent_score = min_intent_score
        self._max_suggestions = max_suggestions

    def _score_intent_alignment(self, intent_tokens: set[str], spec: ToolSpec) -> float:
        if not intent_tokens:
            return 0.0
        score = 0.0
        for kw in spec.keywords:
            kw_tokens = _tokenize(kw)
            if kw_tokens and kw_tokens.issubset(intent_tokens):
                score += 2.0
            elif kw_tokens & intent_tokens:
                score += 1.0
        name_tokens = _tokenize(spec.name.replace("_", " ").replace("-", " "))
        score += 1.5 * len(name_tokens & intent_tokens)
        desc_tokens = _tokenize(spec.description)
        score += 0.5 * len(desc_tokens & intent_tokens)
        return score

    def _rank_suggestions(
        self,
        called_name: str,
        intent: str,
        registry: Mapping[str, ToolSpec],
    ) -> list[str]:
        intent_tokens = _tokenize(intent)
        scored: list[tuple[float, str]] = []
        for tool_name, spec in registry.items():
            if tool_name == called_name:
                continue
            similarity = difflib.SequenceMatcher(
                None,
                called_name.lower(),
                tool_name.lower(),
            ).ratio()
            intent_score = self._score_intent_alignment(intent_tokens, spec)
            combined = similarity + intent_score
            if combined >= 0.35:
                scored.append((combined, tool_name))
        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        return [name for _, name in scored[: self._max_suggestions]]

    def detect(
        self,
        record: ToolCallRecord,
        history: Sequence[ToolCallRecord] = (),
        registry: Mapping[str, ToolSpec] | None = None,
    ) -> FailureDetection | None:
        del history
        expected_tool = record.metadata.get("expected_tool")
        if isinstance(expected_tool, str) and expected_tool and record.tool_name != expected_tool:
            return FailureDetection(
                failure_type=self.failure_type,
                detector_name=self.name,
                tool_name=record.tool_name,
                call_id=record.call_id,
                message=(
                    f"Tool '{record.tool_name}' does not match expected tool '{expected_tool}'."
                ),
                severity=Severity.HIGH,
                details={
                    "reason": "expected_tool_mismatch",
                    "expected_tool": expected_tool,
                    "suggested_tools": [expected_tool],
                },
            )

        if not registry:
            return None

        if record.tool_name not in registry:
            suggestions = self._rank_suggestions(record.tool_name, record.intent, registry)
            return FailureDetection(
                failure_type=self.failure_type,
                detector_name=self.name,
                tool_name=record.tool_name,
                call_id=record.call_id,
                message=f"Tool '{record.tool_name}' is not registered in the tool registry.",
                severity=Severity.HIGH,
                details={
                    "reason": "unregistered_tool",
                    "available_tools": sorted(registry.keys()),
                    "suggested_tools": suggestions,
                },
            )

        if len(registry) >= 2 and record.intent.strip():
            intent_tokens = _tokenize(record.intent)
            chosen_spec = registry[record.tool_name]
            chosen_score = self._score_intent_alignment(intent_tokens, chosen_spec)
            if chosen_score == 0.0:
                alternatives: list[tuple[float, str]] = []
                for candidate_name, candidate_spec in registry.items():
                    if candidate_name == record.tool_name:
                        continue
                    alt_score = self._score_intent_alignment(intent_tokens, candidate_spec)
                    if alt_score >= self._min_intent_score:
                        alternatives.append((alt_score, candidate_name))
                if alternatives:
                    alternatives.sort(key=lambda pair: (-pair[0], pair[1]))
                    suggested = [name for _, name in alternatives[: self._max_suggestions]]
                    return FailureDetection(
                        failure_type=self.failure_type,
                        detector_name=self.name,
                        tool_name=record.tool_name,
                        call_id=record.call_id,
                        message=(
                            f"Tool '{record.tool_name}' does not align with intent "
                            f"'{record.intent}'; candidate tools: {suggested}."
                        ),
                        severity=Severity.MEDIUM,
                        details={
                            "reason": "intent_capability_mismatch",
                            "intent": record.intent,
                            "suggested_tools": suggested,
                        },
                    )

        return None


class SchemaViolationDetector(FailureDetector):
    failure_type: ClassVar[FailureType] = FailureType.SCHEMA_VIOLATION

    RUNTIME_SCHEMA_ERRORS: ClassVar[frozenset[str]] = frozenset(
        {"JSONDecodeError", "ValidationError", "SchemaError"}
    )
    TYPE_ERROR_PHRASES: ClassVar[tuple[str, ...]] = (
        "missing 1 required",
        "missing ",
        "unexpected keyword argument",
        "positional argument",
        "takes ",
    )

    def detect(
        self,
        record: ToolCallRecord,
        history: Sequence[ToolCallRecord] = (),
        registry: Mapping[str, ToolSpec] | None = None,
    ) -> FailureDetection | None:
        del history
        raw_args: Any = record.arguments
        if not isinstance(raw_args, Mapping):
            return FailureDetection(
                failure_type=self.failure_type,
                detector_name=self.name,
                tool_name=record.tool_name,
                call_id=record.call_id,
                message=f"Arguments for '{record.tool_name}' must be a mapping object.",
                severity=Severity.HIGH,
                details={
                    "target": "input",
                    "reason": "arguments_not_object",
                    "actual_type": type(raw_args).__name__,
                },
            )

        spec = registry.get(record.tool_name) if registry else None
        if spec is not None and spec.input_schema:
            input_check = validate_schema_structure(record.arguments, spec.input_schema)
            if not input_check.is_valid:
                return FailureDetection(
                    failure_type=self.failure_type,
                    detector_name=self.name,
                    tool_name=record.tool_name,
                    call_id=record.call_id,
                    message=f"Input arguments for '{record.tool_name}' violate input schema.",
                    severity=Severity.HIGH,
                    details={
                        "target": "input",
                        "missing_required": input_check.missing_required,
                        "unexpected_fields": input_check.unexpected_fields,
                        "type_errors": input_check.type_errors,
                    },
                )

        if record.error_type in self.RUNTIME_SCHEMA_ERRORS:
            return FailureDetection(
                failure_type=self.failure_type,
                detector_name=self.name,
                tool_name=record.tool_name,
                call_id=record.call_id,
                message=(
                    f"Runtime schema validation failed for '{record.tool_name}': "
                    f"{record.error or record.error_type}"
                ),
                severity=Severity.HIGH,
                details={
                    "target": "runtime",
                    "reason": "runtime_schema_error",
                    "error_type": record.error_type,
                    "error": record.error,
                },
            )

        if record.error_type == "TypeError" and record.error:
            lowered_err = record.error.lower()
            if any(phrase in lowered_err for phrase in self.TYPE_ERROR_PHRASES):
                return FailureDetection(
                    failure_type=self.failure_type,
                    detector_name=self.name,
                    tool_name=record.tool_name,
                    call_id=record.call_id,
                    message=f"Call signature mismatch for '{record.tool_name}': {record.error}",
                    severity=Severity.HIGH,
                    details={
                        "target": "runtime",
                        "reason": "signature_type_error",
                        "error_type": record.error_type,
                        "error": record.error,
                    },
                )

        if (
            spec is not None
            and spec.output_schema
            and record.error is None
            and not record.timed_out
        ):
            output_check = validate_schema_structure(record.result, spec.output_schema)
            if not output_check.is_valid:
                return FailureDetection(
                    failure_type=self.failure_type,
                    detector_name=self.name,
                    tool_name=record.tool_name,
                    call_id=record.call_id,
                    message=f"Result from '{record.tool_name}' violates output schema.",
                    severity=Severity.MEDIUM,
                    details={
                        "target": "output",
                        "missing_required": output_check.missing_required,
                        "unexpected_fields": output_check.unexpected_fields,
                        "type_errors": output_check.type_errors,
                    },
                )

        return None


class BadArgsDetector(FailureDetector):
    failure_type: ClassVar[FailureType] = FailureType.BAD_ARGS

    RUNTIME_ARG_ERRORS: ClassVar[frozenset[str]] = frozenset(
        {
            "ValueError",
            "ZeroDivisionError",
            "ArithmeticError",
            "LookupError",
            "KeyError",
            "IndexError",
            "OverflowError",
        }
    )

    def __init__(
        self,
        *,
        reject_blank_strings: bool = True,
        reject_placeholders: bool = True,
    ) -> None:
        self._reject_blank_strings = reject_blank_strings
        self._reject_placeholders = reject_placeholders

    def detect(
        self,
        record: ToolCallRecord,
        history: Sequence[ToolCallRecord] = (),
        registry: Mapping[str, ToolSpec] | None = None,
    ) -> FailureDetection | None:
        del history
        raw_args: Any = record.arguments
        if not isinstance(raw_args, Mapping):
            return None

        spec = registry.get(record.tool_name) if registry else None
        violations = validate_argument_constraints(
            record.arguments,
            schema=spec.input_schema if spec is not None else None,
            validators=spec.arg_validators if spec is not None else None,
            reject_blank_strings=self._reject_blank_strings,
            reject_placeholders=self._reject_placeholders,
        )
        if violations:
            invalid_fields = sorted({str(v["field"]) for v in violations})
            return FailureDetection(
                failure_type=self.failure_type,
                detector_name=self.name,
                tool_name=record.tool_name,
                call_id=record.call_id,
                message=(
                    f"Invalid argument values for '{record.tool_name}' in fields: "
                    f"{invalid_fields}."
                ),
                severity=Severity.MEDIUM,
                details={
                    "reason": "constraint_violation",
                    "invalid_fields": invalid_fields,
                    "violations": violations,
                },
            )

        if not record.timed_out and record.error_type in self.RUNTIME_ARG_ERRORS:
            return FailureDetection(
                failure_type=self.failure_type,
                detector_name=self.name,
                tool_name=record.tool_name,
                call_id=record.call_id,
                message=(
                    f"Runtime argument error in '{record.tool_name}': "
                    f"{record.error or record.error_type}"
                ),
                severity=Severity.MEDIUM,
                details={
                    "reason": "runtime_argument_error",
                    "error_type": record.error_type,
                    "error": record.error,
                },
            )

        return None


class TimeoutDetector(FailureDetector):
    failure_type: ClassVar[FailureType] = FailureType.TIMEOUT

    TIMEOUT_ERROR_PHRASES: ClassVar[tuple[str, ...]] = (
        "timed out",
        "timeout exceeded",
        "deadline exceeded",
        "request timeout",
    )

    def __init__(self, *, default_timeout_ms: float | None = None) -> None:
        self._default_timeout_ms = default_timeout_ms

    def _resolve_limit_ms(
        self,
        record: ToolCallRecord,
        spec: ToolSpec | None,
    ) -> float | None:
        if record.timeout_ms is not None:
            return record.timeout_ms
        if spec is not None and spec.timeout_seconds is not None:
            return spec.timeout_seconds * 1000.0
        return self._default_timeout_ms

    def detect(
        self,
        record: ToolCallRecord,
        history: Sequence[ToolCallRecord] = (),
        registry: Mapping[str, ToolSpec] | None = None,
    ) -> FailureDetection | None:
        del history
        spec = registry.get(record.tool_name) if registry else None
        limit_ms = self._resolve_limit_ms(record, spec)

        reason: str | None = None
        if record.timed_out:
            reason = "explicit_timeout_flag"
        elif record.error_type and "timeout" in record.error_type.lower():
            reason = "timeout_exception"
        elif record.error and any(
            phrase in record.error.lower() for phrase in self.TIMEOUT_ERROR_PHRASES
        ):
            reason = "timeout_error_message"
        elif limit_ms is not None and record.duration_ms > limit_ms:
            reason = "duration_exceeded_budget"

        if reason is None:
            return None

        return FailureDetection(
            failure_type=self.failure_type,
            detector_name=self.name,
            tool_name=record.tool_name,
            call_id=record.call_id,
            message=(
                f"Tool '{record.tool_name}' timed out "
                f"(duration={record.duration_ms:.2f}ms, limit={limit_ms}ms)."
            ),
            severity=Severity.HIGH,
            details={
                "reason": reason,
                "duration_ms": record.duration_ms,
                "timeout_ms": limit_ms,
                "timed_out": record.timed_out,
                "error_type": record.error_type,
            },
        )


class EmptyResultDetector(FailureDetector):
    failure_type: ClassVar[FailureType] = FailureType.EMPTY_RESULT

    DEFAULT_CONTAINER_KEYS: ClassVar[frozenset[str]] = frozenset(
        {
            "results",
            "items",
            "data",
            "records",
            "rows",
            "documents",
            "matches",
            "content",
            "output",
        }
    )
    ENVELOPE_META_KEYS: ClassVar[frozenset[str]] = frozenset(
        {
            "status",
            "total",
            "count",
            "query",
            "page",
            "next_page",
            "took_ms",
            "message",
        }
    )

    def __init__(self, *, container_keys: Sequence[str] | None = None) -> None:
        self._container_keys = (
            frozenset(container_keys)
            if container_keys is not None
            else self.DEFAULT_CONTAINER_KEYS
        )

    @staticmethod
    def _is_scalar_or_collection_empty(val: Any) -> bool:
        if val is None:
            return True
        if isinstance(val, str):
            return val.strip() == ""
        if isinstance(val, (bytes, bytearray, list, tuple, set, frozenset, Mapping)):
            return len(val) == 0
        return False

    def detect(
        self,
        record: ToolCallRecord,
        history: Sequence[ToolCallRecord] = (),
        registry: Mapping[str, ToolSpec] | None = None,
    ) -> FailureDetection | None:
        del history
        if record.timed_out or record.error is not None:
            return None
        if record.metadata.get("allow_empty_result") is True:
            return None
        spec = registry.get(record.tool_name) if registry else None
        if spec is not None and spec.allow_empty_result:
            return None

        res = record.result
        reason: str | None = None
        empty_keys: list[str] = []

        if res is None:
            reason = "null_result"
        elif isinstance(res, str) and res.strip() == "":
            reason = "empty_string"
        elif isinstance(res, (bytes, bytearray)) and len(res) == 0:
            reason = "empty_bytes"
        elif isinstance(res, (list, tuple, set, frozenset)) and len(res) == 0:
            reason = "empty_collection"
        elif isinstance(res, Mapping):
            if len(res) == 0:
                reason = "empty_object"
            else:
                str_keys = {str(k) for k in res}
                present_containers = sorted(str_keys & self._container_keys)
                non_container_keys = str_keys - self._container_keys
                if (
                    present_containers
                    and non_container_keys.issubset(self.ENVELOPE_META_KEYS)
                    and all(self._is_scalar_or_collection_empty(res[k]) for k in present_containers)
                ):
                    reason = "empty_result_container"
                    empty_keys = present_containers

        if reason is None:
            return None

        details: dict[str, Any] = {"reason": reason}
        if empty_keys:
            details["empty_container_keys"] = empty_keys

        return FailureDetection(
            failure_type=self.failure_type,
            detector_name=self.name,
            tool_name=record.tool_name,
            call_id=record.call_id,
            message=f"Tool '{record.tool_name}' returned an empty result ({reason}).",
            severity=Severity.LOW,
            details=details,
        )


class LoopDetector(FailureDetector):
    failure_type: ClassVar[FailureType] = FailureType.LOOP

    def __init__(
        self,
        *,
        max_identical_calls: int = 3,
        min_cycle_repetitions: int = 2,
        max_cycle_period: int = 3,
        max_failure_streak: int = 4,
        window_size: int = 12,
    ) -> None:
        if max_identical_calls < 2:
            raise ValueError("max_identical_calls must be at least 2")
        if min_cycle_repetitions < 2:
            raise ValueError("min_cycle_repetitions must be at least 2")
        self._max_identical_calls = max_identical_calls
        self._min_cycle_repetitions = min_cycle_repetitions
        self._max_cycle_period = max_cycle_period
        self._max_failure_streak = max_failure_streak
        self._window_size = window_size

    def _build_window(
        self,
        record: ToolCallRecord,
        history: Sequence[ToolCallRecord],
    ) -> list[ToolCallRecord]:
        if history and history[-1].call_id == record.call_id:
            combined = list(history)
        else:
            combined = [*history, record]
        return combined[-self._window_size :]

    def detect(
        self,
        record: ToolCallRecord,
        history: Sequence[ToolCallRecord] = (),
        registry: Mapping[str, ToolSpec] | None = None,
    ) -> FailureDetection | None:
        del registry
        window = self._build_window(record, history)
        current_sig = record.signature_key()
        signatures = [item.signature_key() for item in window]

        identical_count = sum(1 for sig in signatures if sig == current_sig)
        if identical_count >= self._max_identical_calls:
            return FailureDetection(
                failure_type=self.failure_type,
                detector_name=self.name,
                tool_name=record.tool_name,
                call_id=record.call_id,
                message=(
                    f"Detected repeated identical tool call to '{record.tool_name}' "
                    f"({identical_count} occurrences in last {len(window)} calls)."
                ),
                severity=Severity.CRITICAL,
                details={
                    "reason": "identical_call_repeat",
                    "repeat_count": identical_count,
                    "threshold": self._max_identical_calls,
                    "signature": current_sig,
                },
            )

        for period in range(2, self._max_cycle_period + 1):
            needed = period * self._min_cycle_repetitions
            if len(signatures) < needed:
                continue
            tail = signatures[-needed:]
            pattern = tail[:period]
            if len(set(pattern)) < 2:
                continue
            matches_cycle = all(
                tail[idx] == pattern[idx % period] for idx in range(needed)
            )
            if matches_cycle:
                cycle_tools = [item.tool_name for item in window[-period:]]
                return FailureDetection(
                    failure_type=self.failure_type,
                    detector_name=self.name,
                    tool_name=record.tool_name,
                    call_id=record.call_id,
                    message=(
                        f"Detected cyclic tool call loop of period {period} "
                        f"across tools {cycle_tools}."
                    ),
                    severity=Severity.CRITICAL,
                    details={
                        "reason": "alternating_cycle",
                        "cycle_period": period,
                        "repetitions": self._min_cycle_repetitions,
                        "cycle_tools": cycle_tools,
                    },
                )

        streak = 0
        for item in reversed(window):
            failed = item.timed_out or item.error is not None
            if item.tool_name == record.tool_name and failed:
                streak += 1
            else:
                break

        if streak >= self._max_failure_streak:
            return FailureDetection(
                failure_type=self.failure_type,
                detector_name=self.name,
                tool_name=record.tool_name,
                call_id=record.call_id,
                message=(
                    f"Detected {streak} consecutive failing calls to '{record.tool_name}'."
                ),
                severity=Severity.HIGH,
                details={
                    "reason": "consecutive_failure_streak",
                    "streak_count": streak,
                    "threshold": self._max_failure_streak,
                },
            )

        return None


class DetectorSuite:
    def __init__(self, detectors: Sequence[FailureDetector] | None = None) -> None:
        if detectors is not None:
            self._detectors: tuple[FailureDetector, ...] = tuple(detectors)
        else:
            self._detectors = (
                WrongToolDetector(),
                SchemaViolationDetector(),
                BadArgsDetector(),
                TimeoutDetector(),
                EmptyResultDetector(),
                LoopDetector(),
            )

    @property
    def detectors(self) -> tuple[FailureDetector, ...]:
        return self._detectors

    def detect_all(
        self,
        record: ToolCallRecord,
        history: Sequence[ToolCallRecord] = (),
        registry: Mapping[str, ToolSpec] | None = None,
    ) -> list[FailureDetection]:
        detections: list[FailureDetection] = []
        for detector in self._detectors:
            finding = detector.detect(record, history=history, registry=registry)
            if finding is not None:
                detections.append(finding)
        return detections

    def detect_first(
        self,
        record: ToolCallRecord,
        history: Sequence[ToolCallRecord] = (),
        registry: Mapping[str, ToolSpec] | None = None,
    ) -> FailureDetection | None:
        for detector in self._detectors:
            finding = detector.detect(record, history=history, registry=registry)
            if finding is not None:
                return finding
        return None
