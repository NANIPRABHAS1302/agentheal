from __future__ import annotations

import copy
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from agentheal.core.types import FailureType, ToolCallRecord, serialize_value


@dataclass(frozen=True)
class FaultSpec:
    failure_type: FailureType | None
    variant: str = "default"
    transient_failures: int = 1
    corrupt_field: str | None = None
    corrupt_value: Any = None
    wrong_tool_name: str | None = None
    fail_fallbacks: bool = False
    unrecoverable: bool = False
    prior_loop_repeats: int = 2
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "failure_type": self.failure_type.value if self.failure_type is not None else None,
            "variant": self.variant,
            "transient_failures": self.transient_failures,
            "corrupt_field": self.corrupt_field,
            "corrupt_value": serialize_value(self.corrupt_value),
            "wrong_tool_name": self.wrong_tool_name,
            "fail_fallbacks": self.fail_fallbacks,
            "unrecoverable": self.unrecoverable,
            "prior_loop_repeats": self.prior_loop_repeats,
            "metadata": serialize_value(self.metadata),
        }


@dataclass(frozen=True)
class InjectedCall:
    tool_name: str
    arguments: dict[str, Any]
    prior_history: tuple[ToolCallRecord, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


class FaultInjector:
    def __init__(self, *, seed: int = 42) -> None:
        self._seed = seed

    @property
    def seed(self) -> int:
        return self._seed

    def inject_call(
        self,
        tool_name: str,
        arguments: Mapping[str, Any],
        fault: FaultSpec,
    ) -> InjectedCall:
        args_copy: dict[str, Any] = copy.deepcopy(dict(arguments))
        extra_meta: dict[str, Any] = dict(fault.metadata)
        prior_history: list[ToolCallRecord] = []

        if fault.failure_type is None:
            return InjectedCall(
                tool_name=tool_name,
                arguments=args_copy,
                prior_history=(),
                metadata=extra_meta,
            )

        if fault.failure_type is FailureType.SCHEMA_VIOLATION:
            if (
                fault.variant == "typo_key"
                and fault.corrupt_field
                and fault.corrupt_field in args_copy
            ):
                field_name = fault.corrupt_field
                typo_key = (
                    f"{field_name[0]}{field_name[2]}{field_name[1]}{field_name[3:]}"
                    if len(field_name) >= 3
                    else f"{field_name}x"
                )
                args_copy[typo_key] = args_copy.pop(field_name)
            elif fault.variant == "stringified_type" and fault.corrupt_field in args_copy:
                args_copy[fault.corrupt_field] = str(args_copy[fault.corrupt_field])
            elif fault.variant == "extra_field":
                args_copy["unexpected_param"] = "noise"
            elif fault.variant == "missing_required" and fault.corrupt_field in args_copy:
                args_copy.pop(fault.corrupt_field)
            elif fault.variant == "combined_typo_and_type":
                if fault.corrupt_field and fault.corrupt_field in args_copy:
                    args_copy[fault.corrupt_field] = str(args_copy[fault.corrupt_field])
                args_copy["extraneous_flag"] = True
            return InjectedCall(
                tool_name=tool_name,
                arguments=args_copy,
                metadata=extra_meta,
            )

        if fault.failure_type is FailureType.WRONG_TOOL:
            if fault.wrong_tool_name:
                target_name = fault.wrong_tool_name
            elif len(tool_name) >= 4:
                target_name = f"{tool_name[:2]}{tool_name[3]}{tool_name[2]}{tool_name[4:]}"
            else:
                target_name = f"{tool_name}_bad"
            return InjectedCall(
                tool_name=target_name,
                arguments=args_copy,
                metadata=extra_meta,
            )

        if fault.failure_type is FailureType.BAD_ARGS:
            if fault.corrupt_field is not None:
                args_copy[fault.corrupt_field] = fault.corrupt_value
            return InjectedCall(
                tool_name=tool_name,
                arguments=args_copy,
                metadata=extra_meta,
            )

        if fault.failure_type is FailureType.LOOP:
            if fault.variant == "alternating_cycle":
                alt_tool = fault.wrong_tool_name or "check_inventory"
                prior_history.append(ToolCallRecord(tool_name=alt_tool, arguments={"sku": "SKU-0"}))
                prior_history.append(ToolCallRecord(tool_name=tool_name, arguments=dict(args_copy)))
                prior_history.append(ToolCallRecord(tool_name=alt_tool, arguments={"sku": "SKU-0"}))
            else:
                for _ in range(fault.prior_loop_repeats):
                    prior_history.append(
                        ToolCallRecord(tool_name=tool_name, arguments=dict(args_copy))
                    )
            if fault.unrecoverable:
                extra_meta["deadlock_replan"] = True
            return InjectedCall(
                tool_name=tool_name,
                arguments=args_copy,
                prior_history=tuple(prior_history),
                metadata=extra_meta,
            )

        return InjectedCall(
            tool_name=tool_name,
            arguments=args_copy,
            metadata=extra_meta,
        )

    def wrap_tools(
        self,
        tools: Mapping[str, Callable[..., Any]],
        primary_tool: str,
        fault: FaultSpec,
    ) -> dict[str, Callable[..., Any]]:
        wrapped: dict[str, Callable[..., Any]] = dict(tools)
        if fault.failure_type not in {FailureType.TIMEOUT, FailureType.EMPTY_RESULT}:
            return wrapped

        targets = [primary_tool]
        if fault.fail_fallbacks:
            targets = list(wrapped.keys())

        for target_name in targets:
            if target_name not in wrapped:
                continue
            original_fn = wrapped[target_name]
            wrapped[target_name] = self._make_faulty_callable(original_fn, target_name, fault)
        return wrapped

    def _make_faulty_callable(
        self,
        fn: Callable[..., Any],
        tool_name: str,
        fault: FaultSpec,
    ) -> Callable[..., Any]:
        state = {"invocations": 0}

        def faulty_wrapper(**kwargs: Any) -> Any:
            state["invocations"] += 1
            should_fail = fault.unrecoverable or state["invocations"] <= fault.transient_failures
            if fault.failure_type is FailureType.TIMEOUT and should_fail:
                raise TimeoutError(
                    f"Injected timeout on '{tool_name}' (invocation {state['invocations']})"
                )
            if fault.failure_type is FailureType.EMPTY_RESULT and should_fail:
                if fault.variant == "narrow_query":
                    query_val = str(kwargs.get("query", ""))
                    if len(query_val.split()) >= 3:
                        return {"results": [], "total": 0, "query": query_val}
                    return fn(**kwargs)
                if fault.variant == "null_result":
                    return None
                return {"results": [], "total": 0}
            return fn(**kwargs)

        faulty_wrapper.__name__ = tool_name
        return faulty_wrapper
