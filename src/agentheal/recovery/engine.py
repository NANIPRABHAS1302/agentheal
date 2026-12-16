from __future__ import annotations

import asyncio
import inspect
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from agentheal.core.detectors import (
    BadArgsDetector,
    DetectorSuite,
    LoopDetector,
    SchemaViolationDetector,
    WrongToolDetector,
)
from agentheal.core.tracer import JsonlTracer
from agentheal.core.types import (
    FailureDetection,
    ToolCallRecord,
    ToolSpec,
    serialize_value,
)
from agentheal.recovery.policies import (
    Escalate,
    EscalationError,
    FallbackTool,
    RecoveryAction,
    RecoveryContext,
    RecoveryDecision,
    RecoveryPolicy,
    RecoveryStrategy,
    RepairArgs,
    Replan,
    RetryBackoff,
)


@dataclass(frozen=True)
class HealingResult:
    value: Any
    succeeded: bool
    healed: bool
    attempts: int
    final_tool_name: str
    final_arguments: dict[str, Any]
    detections: tuple[FailureDetection, ...] = ()
    actions: tuple[RecoveryAction, ...] = ()
    records: tuple[ToolCallRecord, ...] = ()
    extra_tokens: int = 0
    escalated: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "value": serialize_value(self.value),
            "succeeded": self.succeeded,
            "healed": self.healed,
            "attempts": self.attempts,
            "final_tool_name": self.final_tool_name,
            "final_arguments": serialize_value(self.final_arguments),
            "detections": [det.to_dict() for det in self.detections],
            "actions": [act.to_dict() for act in self.actions],
            "records": [rec.to_dict() for rec in self.records],
            "extra_tokens": self.extra_tokens,
            "escalated": self.escalated,
            "metadata": serialize_value(self.metadata),
        }


def default_policies() -> tuple[RecoveryPolicy, ...]:
    return (
        RepairArgs(),
        RetryBackoff(),
        FallbackTool(),
        Replan(),
        Escalate(),
    )


class RecoveryEngine:
    def __init__(
        self,
        *,
        policies: Sequence[RecoveryPolicy] | None = None,
        detector_suite: DetectorSuite | None = None,
        tracer: JsonlTracer | None = None,
        registry: Mapping[str, ToolSpec] | None = None,
        tools: Mapping[str, Callable[..., Any]] | None = None,
        default_values: Mapping[str, Any] | None = None,
        max_recovery_attempts: int = 3,
        pre_validate: bool = True,
        sleep_fn: Callable[[float], None] = time.sleep,
        async_sleep_fn: Callable[[float], Awaitable[Any]] | None = None,
    ) -> None:
        if max_recovery_attempts < 0:
            raise ValueError("max_recovery_attempts must be non-negative")
        self._policies: tuple[RecoveryPolicy, ...] = (
            tuple(policies) if policies is not None else default_policies()
        )
        self._detector_suite = detector_suite if detector_suite is not None else DetectorSuite()
        self._tracer = tracer
        self._registry: dict[str, ToolSpec] = dict(registry) if registry else {}
        self._tools: dict[str, Callable[..., Any]] = dict(tools) if tools else {}
        self._default_values: dict[str, Any] = dict(default_values) if default_values else {}
        self._max_recovery_attempts = max_recovery_attempts
        self._pre_validate = pre_validate
        self._sleep_fn = sleep_fn
        self._async_sleep_fn = async_sleep_fn

    @property
    def policies(self) -> tuple[RecoveryPolicy, ...]:
        return self._policies

    @property
    def detector_suite(self) -> DetectorSuite:
        return self._detector_suite

    @property
    def tracer(self) -> JsonlTracer | None:
        return self._tracer

    @property
    def registry(self) -> dict[str, ToolSpec]:
        return dict(self._registry)

    @property
    def tools(self) -> dict[str, Callable[..., Any]]:
        return dict(self._tools)

    def register_tool(
        self,
        fn: Callable[..., Any],
        *,
        spec: ToolSpec | None = None,
        name: str | None = None,
    ) -> ToolSpec:
        resolved_spec = spec if spec is not None else ToolSpec.from_callable(fn, name=name)
        self._tools[resolved_spec.name] = fn
        self._registry[resolved_spec.name] = resolved_spec
        return resolved_spec

    def _find_escalate_policy(self) -> Escalate:
        for policy in self._policies:
            if isinstance(policy, Escalate):
                return policy
        return Escalate()

    def select_action(self, context: RecoveryContext) -> RecoveryAction:
        for policy in self._policies:
            if not policy.can_handle(context):
                continue
            action = policy.recover(context)
            if action.decision is not RecoveryDecision.SKIP:
                return action
        return self._find_escalate_policy().recover(context)

    def _detect_pre_execution(
        self,
        record: ToolCallRecord,
        loop_history: Sequence[ToolCallRecord],
        registry: Mapping[str, ToolSpec],
        *,
        check_loop: bool,
    ) -> FailureDetection | None:
        input_only_registry: dict[str, ToolSpec] = {
            name: replace(spec, output_schema=None) for name, spec in registry.items()
        }
        for detector in self._detector_suite.detectors:
            is_pre_detector = isinstance(
                detector,
                (WrongToolDetector, SchemaViolationDetector, BadArgsDetector),
            ) or (check_loop and isinstance(detector, LoopDetector))
            if is_pre_detector:
                finding = detector.detect(
                    record, history=loop_history, registry=input_only_registry
                )
                if finding is not None:
                    return finding
        return None

    def _handle_escalation(
        self,
        *,
        context: RecoveryContext,
        action: RecoveryAction,
        detections: list[FailureDetection],
        actions: list[RecoveryAction],
        records: list[ToolCallRecord],
        extra_tokens: int,
        trace_id: str | None,
        parent_span_id: str | None,
    ) -> HealingResult:
        if self._tracer is not None:
            self._tracer.record_recovery_outcome(
                action.policy_name,
                context.detection.failure_type,
                succeeded=False,
                tool_name=context.record.tool_name,
                tokens_used=0,
                details=action.details,
                trace_id=trace_id,
                span_id=context.record.call_id,
                parent_span_id=parent_span_id,
            )
        escalate_policy = self._find_escalate_policy()
        if escalate_policy.on_escalate is not None:
            value = escalate_policy.on_escalate(context)
            return HealingResult(
                value=value,
                succeeded=False,
                healed=False,
                attempts=len(records),
                final_tool_name=context.record.tool_name,
                final_arguments=dict(context.record.arguments),
                detections=tuple(detections),
                actions=tuple(actions),
                records=tuple(records),
                extra_tokens=extra_tokens,
                escalated=True,
                metadata={"escalation_reason": action.reason},
            )
        if not escalate_policy.raise_error:
            return HealingResult(
                value=escalate_policy.fallback_value,
                succeeded=False,
                healed=False,
                attempts=len(records),
                final_tool_name=context.record.tool_name,
                final_arguments=dict(context.record.arguments),
                detections=tuple(detections),
                actions=tuple(actions),
                records=tuple(records),
                extra_tokens=extra_tokens,
                escalated=True,
                metadata={"escalation_reason": action.reason},
            )
        raise EscalationError(
            action.reason,
            detection=context.detection,
            attempts=len(records),
            history=records,
            payload=action.details,
        )

    def _prepare_execution(
        self,
        tool_name: str,
        tool_fn: Callable[..., Any] | None,
    ) -> tuple[dict[str, Callable[..., Any]], dict[str, ToolSpec]]:
        effective_tools: dict[str, Callable[..., Any]] = dict(self._tools)
        effective_registry: dict[str, ToolSpec] = dict(self._registry)
        if tool_fn is not None:
            effective_tools[tool_name] = tool_fn
            if tool_name not in effective_registry:
                effective_registry[tool_name] = ToolSpec.from_callable(tool_fn, name=tool_name)
        return effective_tools, effective_registry

    def _build_attempt_record(
        self,
        *,
        current_tool: str,
        current_args: Mapping[str, Any],
        base_metadata: Mapping[str, Any],
        intent: str,
        timeout_ms: float | None,
        attempt_idx: int,
        trace_id: str | None,
        parent_span_id: str | None,
    ) -> ToolCallRecord:
        call_meta = dict(base_metadata)
        if (
            attempt_idx > 1
            and "expected_tool" in call_meta
            and call_meta["expected_tool"] == current_tool
        ):
            call_meta.pop("expected_tool", None)

        record = ToolCallRecord(
            tool_name=current_tool,
            arguments=dict(current_args),
            intent=intent,
            timeout_ms=timeout_ms,
            attempt=attempt_idx,
            metadata=call_meta,
        )
        if self._tracer is not None:
            self._tracer.record_tool_call(
                record,
                trace_id=trace_id,
                span_id=record.call_id,
                parent_span_id=parent_span_id,
            )
        return record

    def _finalize_attempt_detection(
        self,
        *,
        record: ToolCallRecord,
        start_perf: float,
        last_was_retry_backoff: bool,
        loop_history: list[ToolCallRecord],
        history: Sequence[ToolCallRecord],
        records_seen: list[ToolCallRecord],
        effective_registry: Mapping[str, ToolSpec],
        trace_id: str | None,
        parent_span_id: str | None,
    ) -> FailureDetection | None:
        record.duration_ms = round((time.perf_counter() - start_perf) * 1000.0, 4)
        records_seen.append(record)
        if not last_was_retry_backoff:
            loop_history.append(record)

        if self._tracer is not None:
            self._tracer.record_tool_result(
                record,
                trace_id=trace_id,
                span_id=record.call_id,
                parent_span_id=parent_span_id,
            )

        post_history = loop_history if not last_was_retry_backoff else list(history)
        return self._detector_suite.detect_first(
            record,
            history=post_history,
            registry=effective_registry,
        )

    def _record_call_exception(self, record: ToolCallRecord, exc: BaseException) -> None:
        record.error = str(exc)
        record.error_type = type(exc).__name__
        if isinstance(exc, TimeoutError):
            record.timed_out = True

    def _build_success_result(
        self,
        *,
        record: ToolCallRecord,
        current_tool: str,
        current_args: Mapping[str, Any],
        unhandled_exception: BaseException | None,
        last_action: RecoveryAction | None,
        last_detection: FailureDetection | None,
        actions_taken: list[RecoveryAction],
        detections_seen: list[FailureDetection],
        records_seen: list[ToolCallRecord],
        extra_tokens: int,
        trace_id: str | None,
        parent_span_id: str | None,
    ) -> HealingResult:
        if unhandled_exception is not None:
            raise unhandled_exception
        if last_action is not None and last_detection is not None and self._tracer is not None:
            self._tracer.record_recovery_outcome(
                last_action.policy_name,
                last_detection.failure_type,
                succeeded=True,
                tool_name=current_tool,
                duration_ms=record.duration_ms,
                tokens_used=last_action.extra_tokens,
                details=last_action.details,
                trace_id=trace_id,
                span_id=record.call_id,
                parent_span_id=parent_span_id,
            )
        return HealingResult(
            value=record.result,
            succeeded=True,
            healed=len(actions_taken) > 0,
            attempts=len(records_seen),
            final_tool_name=current_tool,
            final_arguments=dict(current_args),
            detections=tuple(detections_seen),
            actions=tuple(actions_taken),
            records=tuple(records_seen),
            extra_tokens=extra_tokens,
            escalated=False,
        )

    def _record_failed_prior_recovery(
        self,
        *,
        last_action: RecoveryAction | None,
        last_detection: FailureDetection | None,
        current_tool: str,
        record: ToolCallRecord,
        trace_id: str | None,
        parent_span_id: str | None,
    ) -> None:
        if last_action is not None and last_detection is not None and self._tracer is not None:
            self._tracer.record_recovery_outcome(
                last_action.policy_name,
                last_detection.failure_type,
                succeeded=False,
                tool_name=current_tool,
                duration_ms=record.duration_ms,
                tokens_used=0,
                details=last_action.details,
                trace_id=trace_id,
                span_id=record.call_id,
                parent_span_id=parent_span_id,
            )

    def _decide_recovery_step(
        self,
        *,
        record: ToolCallRecord,
        detection: FailureDetection,
        current_tool: str,
        attempt_idx: int,
        max_total_attempts: int,
        history: Sequence[ToolCallRecord],
        records_seen: list[ToolCallRecord],
        detections_seen: list[FailureDetection],
        actions_taken: list[RecoveryAction],
        effective_registry: Mapping[str, ToolSpec],
        effective_tools: Mapping[str, Callable[..., Any]],
        attempted_tools: list[str],
        replan_count: int,
        retry_backoff_count: int,
        extra_tokens: int,
        trace_id: str | None,
        parent_span_id: str | None,
    ) -> tuple[HealingResult | None, RecoveryAction | None, int]:
        detections_seen.append(detection)
        if self._tracer is not None:
            self._tracer.record_failure(
                detection,
                trace_id=trace_id,
                span_id=record.call_id,
                parent_span_id=parent_span_id,
            )

        context = RecoveryContext(
            record=record,
            detection=detection,
            attempt=attempt_idx,
            history=tuple(history) + tuple(records_seen),
            registry=effective_registry,
            tools=effective_tools,
            default_values=self._default_values,
            metadata={
                "attempted_tools": tuple(attempted_tools),
                "replan_count": replan_count,
                "retry_backoff_count": retry_backoff_count,
            },
        )

        if attempt_idx >= max_total_attempts:
            esc_action = self._find_escalate_policy().recover(context)
            actions_taken.append(esc_action)
            if self._tracer is not None:
                self._tracer.record_recovery_attempt(
                    esc_action.policy_name,
                    detection.failure_type,
                    tool_name=current_tool,
                    details=esc_action.details,
                    trace_id=trace_id,
                    span_id=record.call_id,
                    parent_span_id=parent_span_id,
                )
            return (
                self._handle_escalation(
                    context=context,
                    action=esc_action,
                    detections=detections_seen,
                    actions=actions_taken,
                    records=records_seen,
                    extra_tokens=extra_tokens,
                    trace_id=trace_id,
                    parent_span_id=parent_span_id,
                ),
                None,
                extra_tokens,
            )

        action = self.select_action(context)
        actions_taken.append(action)
        updated_extra_tokens = extra_tokens + action.extra_tokens

        if self._tracer is not None:
            self._tracer.record_recovery_attempt(
                action.policy_name,
                detection.failure_type,
                tool_name=action.tool_name or current_tool,
                details=action.details,
                trace_id=trace_id,
                span_id=record.call_id,
                parent_span_id=parent_span_id,
            )

        if action.decision is RecoveryDecision.ESCALATE:
            return (
                self._handle_escalation(
                    context=context,
                    action=action,
                    detections=detections_seen,
                    actions=actions_taken,
                    records=records_seen,
                    extra_tokens=updated_extra_tokens,
                    trace_id=trace_id,
                    parent_span_id=parent_span_id,
                ),
                None,
                updated_extra_tokens,
            )

        return None, action, updated_extra_tokens

    async def _sleep_async(self, delay_seconds: float) -> None:
        if self._async_sleep_fn is not None:
            await self._async_sleep_fn(delay_seconds)
            return
        if self._sleep_fn is time.sleep:
            await asyncio.sleep(delay_seconds)
            return
        maybe_awaitable: Any = self._sleep_fn(delay_seconds)
        if inspect.isawaitable(maybe_awaitable):
            await maybe_awaitable

    def execute(
        self,
        tool_name: str,
        arguments: Mapping[str, Any] | None = None,
        *,
        tool_fn: Callable[..., Any] | None = None,
        intent: str = "",
        timeout_ms: float | None = None,
        history: Sequence[ToolCallRecord] = (),
        trace_id: str | None = None,
        parent_span_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> HealingResult:
        effective_tools, effective_registry = self._prepare_execution(tool_name, tool_fn)
        current_tool = tool_name
        current_args: dict[str, Any] = dict(arguments) if arguments is not None else {}
        base_metadata: dict[str, Any] = dict(metadata) if metadata else {}

        loop_history: list[ToolCallRecord] = list(history)
        records_seen: list[ToolCallRecord] = []
        detections_seen: list[FailureDetection] = []
        actions_taken: list[RecoveryAction] = []
        attempted_tools: list[str] = [tool_name]
        extra_tokens = 0
        replan_count = 0
        retry_backoff_count = 0
        last_action: RecoveryAction | None = None
        last_detection: FailureDetection | None = None
        last_was_retry_backoff = False
        max_total_attempts = self._max_recovery_attempts + 1

        for attempt_idx in range(1, max_total_attempts + 1):
            record = self._build_attempt_record(
                current_tool=current_tool,
                current_args=current_args,
                base_metadata=base_metadata,
                intent=intent,
                timeout_ms=timeout_ms,
                attempt_idx=attempt_idx,
                trace_id=trace_id,
                parent_span_id=parent_span_id,
            )

            detection: FailureDetection | None = None
            unhandled_exception: BaseException | None = None

            if self._pre_validate:
                detection = self._detect_pre_execution(
                    record,
                    loop_history,
                    effective_registry,
                    check_loop=not last_was_retry_backoff,
                )

            if detection is not None:
                records_seen.append(record)
                if self._tracer is not None:
                    self._tracer.record_tool_result(
                        record,
                        trace_id=trace_id,
                        span_id=record.call_id,
                        parent_span_id=parent_span_id,
                    )
            else:
                callable_fn = effective_tools.get(current_tool)
                start_perf = time.perf_counter()
                if callable_fn is None:
                    record.error = f"Tool '{current_tool}' has no registered callable"
                    record.error_type = "LookupError"
                else:
                    try:
                        record.result = callable_fn(**current_args)
                    except BaseException as exc:
                        unhandled_exception = exc
                        self._record_call_exception(record, exc)
                detection = self._finalize_attempt_detection(
                    record=record,
                    start_perf=start_perf,
                    last_was_retry_backoff=last_was_retry_backoff,
                    loop_history=loop_history,
                    history=history,
                    records_seen=records_seen,
                    effective_registry=effective_registry,
                    trace_id=trace_id,
                    parent_span_id=parent_span_id,
                )

            if detection is None:
                return self._build_success_result(
                    record=record,
                    current_tool=current_tool,
                    current_args=current_args,
                    unhandled_exception=unhandled_exception,
                    last_action=last_action,
                    last_detection=last_detection,
                    actions_taken=actions_taken,
                    detections_seen=detections_seen,
                    records_seen=records_seen,
                    extra_tokens=extra_tokens,
                    trace_id=trace_id,
                    parent_span_id=parent_span_id,
                )

            self._record_failed_prior_recovery(
                last_action=last_action,
                last_detection=last_detection,
                current_tool=current_tool,
                record=record,
                trace_id=trace_id,
                parent_span_id=parent_span_id,
            )

            escalated_result, action, extra_tokens = self._decide_recovery_step(
                record=record,
                detection=detection,
                current_tool=current_tool,
                attempt_idx=attempt_idx,
                max_total_attempts=max_total_attempts,
                history=history,
                records_seen=records_seen,
                detections_seen=detections_seen,
                actions_taken=actions_taken,
                effective_registry=effective_registry,
                effective_tools=effective_tools,
                attempted_tools=attempted_tools,
                replan_count=replan_count,
                retry_backoff_count=retry_backoff_count,
                extra_tokens=extra_tokens,
                trace_id=trace_id,
                parent_span_id=parent_span_id,
            )
            if escalated_result is not None:
                return escalated_result
            if action is None:
                raise RuntimeError("RecoveryEngine received neither escalation nor action")

            last_action = action
            last_detection = detection
            last_was_retry_backoff = action.strategy is RecoveryStrategy.RETRY_BACKOFF

            if action.strategy is RecoveryStrategy.RETRY_BACKOFF:
                retry_backoff_count += 1
            else:
                retry_backoff_count = 0

            if action.decision is RecoveryDecision.REPLAN:
                replan_count += 1

            if action.delay_seconds > 0.0:
                self._sleep_fn(action.delay_seconds)

            if action.tool_name is not None:
                current_tool = action.tool_name
                if current_tool not in attempted_tools:
                    attempted_tools.append(current_tool)
            if action.arguments is not None:
                current_args = dict(action.arguments)

        raise RuntimeError("RecoveryEngine exited execution loop unexpectedly")

    async def execute_async(
        self,
        tool_name: str,
        arguments: Mapping[str, Any] | None = None,
        *,
        tool_fn: Callable[..., Any] | None = None,
        intent: str = "",
        timeout_ms: float | None = None,
        history: Sequence[ToolCallRecord] = (),
        trace_id: str | None = None,
        parent_span_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> HealingResult:
        effective_tools, effective_registry = self._prepare_execution(tool_name, tool_fn)
        current_tool = tool_name
        current_args: dict[str, Any] = dict(arguments) if arguments is not None else {}
        base_metadata: dict[str, Any] = dict(metadata) if metadata else {}

        loop_history: list[ToolCallRecord] = list(history)
        records_seen: list[ToolCallRecord] = []
        detections_seen: list[FailureDetection] = []
        actions_taken: list[RecoveryAction] = []
        attempted_tools: list[str] = [tool_name]
        extra_tokens = 0
        replan_count = 0
        retry_backoff_count = 0
        last_action: RecoveryAction | None = None
        last_detection: FailureDetection | None = None
        last_was_retry_backoff = False
        max_total_attempts = self._max_recovery_attempts + 1

        for attempt_idx in range(1, max_total_attempts + 1):
            record = self._build_attempt_record(
                current_tool=current_tool,
                current_args=current_args,
                base_metadata=base_metadata,
                intent=intent,
                timeout_ms=timeout_ms,
                attempt_idx=attempt_idx,
                trace_id=trace_id,
                parent_span_id=parent_span_id,
            )

            detection: FailureDetection | None = None
            unhandled_exception: BaseException | None = None

            if self._pre_validate:
                detection = self._detect_pre_execution(
                    record,
                    loop_history,
                    effective_registry,
                    check_loop=not last_was_retry_backoff,
                )

            if detection is not None:
                records_seen.append(record)
                if self._tracer is not None:
                    self._tracer.record_tool_result(
                        record,
                        trace_id=trace_id,
                        span_id=record.call_id,
                        parent_span_id=parent_span_id,
                    )
            else:
                callable_fn = effective_tools.get(current_tool)
                start_perf = time.perf_counter()
                if callable_fn is None:
                    record.error = f"Tool '{current_tool}' has no registered callable"
                    record.error_type = "LookupError"
                else:
                    try:
                        outcome = callable_fn(**current_args)
                        record.result = await outcome if inspect.isawaitable(outcome) else outcome
                    except BaseException as exc:
                        unhandled_exception = exc
                        self._record_call_exception(record, exc)
                detection = self._finalize_attempt_detection(
                    record=record,
                    start_perf=start_perf,
                    last_was_retry_backoff=last_was_retry_backoff,
                    loop_history=loop_history,
                    history=history,
                    records_seen=records_seen,
                    effective_registry=effective_registry,
                    trace_id=trace_id,
                    parent_span_id=parent_span_id,
                )

            if detection is None:
                return self._build_success_result(
                    record=record,
                    current_tool=current_tool,
                    current_args=current_args,
                    unhandled_exception=unhandled_exception,
                    last_action=last_action,
                    last_detection=last_detection,
                    actions_taken=actions_taken,
                    detections_seen=detections_seen,
                    records_seen=records_seen,
                    extra_tokens=extra_tokens,
                    trace_id=trace_id,
                    parent_span_id=parent_span_id,
                )

            self._record_failed_prior_recovery(
                last_action=last_action,
                last_detection=last_detection,
                current_tool=current_tool,
                record=record,
                trace_id=trace_id,
                parent_span_id=parent_span_id,
            )

            escalated_result, action, extra_tokens = self._decide_recovery_step(
                record=record,
                detection=detection,
                current_tool=current_tool,
                attempt_idx=attempt_idx,
                max_total_attempts=max_total_attempts,
                history=history,
                records_seen=records_seen,
                detections_seen=detections_seen,
                actions_taken=actions_taken,
                effective_registry=effective_registry,
                effective_tools=effective_tools,
                attempted_tools=attempted_tools,
                replan_count=replan_count,
                retry_backoff_count=retry_backoff_count,
                extra_tokens=extra_tokens,
                trace_id=trace_id,
                parent_span_id=parent_span_id,
            )
            if escalated_result is not None:
                return escalated_result
            if action is None:
                raise RuntimeError("RecoveryEngine received neither escalation nor action")

            last_action = action
            last_detection = detection
            last_was_retry_backoff = action.strategy is RecoveryStrategy.RETRY_BACKOFF

            if action.strategy is RecoveryStrategy.RETRY_BACKOFF:
                retry_backoff_count += 1
            else:
                retry_backoff_count = 0

            if action.decision is RecoveryDecision.REPLAN:
                replan_count += 1

            if action.delay_seconds > 0.0:
                await self._sleep_async(action.delay_seconds)

            if action.tool_name is not None:
                current_tool = action.tool_name
                if current_tool not in attempted_tools:
                    attempted_tools.append(current_tool)
            if action.arguments is not None:
                current_args = dict(action.arguments)

        raise RuntimeError("RecoveryEngine exited execution loop unexpectedly")
