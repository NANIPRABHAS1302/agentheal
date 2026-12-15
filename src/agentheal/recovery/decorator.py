from __future__ import annotations

import functools
import inspect
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol, TypeVar, overload

from agentheal.core.detectors import DetectorSuite
from agentheal.core.tracer import JsonlTracer
from agentheal.core.types import ToolCallRecord, ToolSpec
from agentheal.recovery.engine import HealingResult, RecoveryEngine, default_policies
from agentheal.recovery.policies import FallbackTool, RecoveryPolicy

R = TypeVar("R")
R_co = TypeVar("R_co", covariant=True)


class HealedCallable(Protocol[R_co]):
    engine: RecoveryEngine
    tool_spec: ToolSpec
    history: list[ToolCallRecord]
    last_result: HealingResult | None

    def reset_history(self) -> None: ...

    def __call__(self, *args: Any, **kwargs: Any) -> R_co: ...


def _bind_arguments_lenient(
    fn: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
) -> dict[str, Any]:
    sig = inspect.signature(fn)
    positional_names = [
        param_name
        for param_name, param in sig.parameters.items()
        if param.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]
    bound: dict[str, Any] = {}
    for idx, value in enumerate(args):
        if idx < len(positional_names):
            bound[positional_names[idx]] = value
        else:
            bound[f"arg_{idx}"] = value
    bound.update(kwargs)
    return bound


def _wire_fallbacks(
    primary_name: str,
    fallbacks: Sequence[Callable[..., Any]]
    | Mapping[str, Callable[..., Any] | Sequence[Callable[..., Any]]]
    | None,
    tools_map: dict[str, Callable[..., Any]],
    registry_map: dict[str, ToolSpec],
    policies_list: list[RecoveryPolicy],
) -> None:
    if fallbacks is None:
        return

    fallback_names_map: dict[str, list[str]] = {}
    if isinstance(fallbacks, Mapping):
        for source_name, target_spec in fallbacks.items():
            targets: list[Callable[..., Any]] = (
                [target_spec] if callable(target_spec) else list(target_spec)
            )
            names: list[str] = []
            for fn in targets:
                fn_name = getattr(fn, "__name__", f"fallback_{len(tools_map)}")
                tools_map[fn_name] = fn
                if fn_name not in registry_map:
                    registry_map[fn_name] = ToolSpec.from_callable(fn, name=fn_name)
                names.append(fn_name)
            fallback_names_map[source_name] = names
    else:
        names = []
        for fn in fallbacks:
            fn_name = getattr(fn, "__name__", f"fallback_{len(tools_map)}")
            tools_map[fn_name] = fn
            if fn_name not in registry_map:
                registry_map[fn_name] = ToolSpec.from_callable(fn, name=fn_name)
            names.append(fn_name)
        if names:
            fallback_names_map[primary_name] = names

    if not fallback_names_map:
        return

    fallback_policy = FallbackTool(fallback_map=fallback_names_map)
    replaced = False
    for idx, policy in enumerate(policies_list):
        if isinstance(policy, FallbackTool):
            policies_list[idx] = fallback_policy
            replaced = True
            break
    if not replaced:
        insert_pos = max(0, len(policies_list) - 1)
        policies_list.insert(insert_pos, fallback_policy)


@overload
def heal(fn: Callable[..., R]) -> HealedCallable[R]: ...


@overload
def heal(
    fn: None = None,
    *,
    policies: Sequence[RecoveryPolicy] | None = None,
    detector_suite: DetectorSuite | None = None,
    tracer: JsonlTracer | None = None,
    tool_spec: ToolSpec | None = None,
    name: str | None = None,
    registry: Mapping[str, ToolSpec] | None = None,
    tools: Mapping[str, Callable[..., Any]] | None = None,
    fallbacks: Sequence[Callable[..., Any]]
    | Mapping[str, Callable[..., Any] | Sequence[Callable[..., Any]]]
    | None = None,
    default_values: Mapping[str, Any] | None = None,
    max_attempts: int = 3,
    timeout_seconds: float | None = None,
    allow_empty_result: bool = False,
    pre_validate: bool = True,
    return_healing_result: bool = False,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Callable[[Callable[..., R]], HealedCallable[R]]: ...


def heal(
    fn: Callable[..., R] | None = None,
    *,
    policies: Sequence[RecoveryPolicy] | None = None,
    detector_suite: DetectorSuite | None = None,
    tracer: JsonlTracer | None = None,
    tool_spec: ToolSpec | None = None,
    name: str | None = None,
    registry: Mapping[str, ToolSpec] | None = None,
    tools: Mapping[str, Callable[..., Any]] | None = None,
    fallbacks: Sequence[Callable[..., Any]]
    | Mapping[str, Callable[..., Any] | Sequence[Callable[..., Any]]]
    | None = None,
    default_values: Mapping[str, Any] | None = None,
    max_attempts: int = 3,
    timeout_seconds: float | None = None,
    allow_empty_result: bool = False,
    pre_validate: bool = True,
    return_healing_result: bool = False,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> HealedCallable[R] | Callable[[Callable[..., R]], HealedCallable[R]]:
    def decorator(target_fn: Callable[..., R]) -> HealedCallable[R]:
        resolved_spec = (
            tool_spec
            if tool_spec is not None
            else ToolSpec.from_callable(
                target_fn,
                name=name,
                timeout_seconds=timeout_seconds,
                allow_empty_result=allow_empty_result,
            )
        )
        primary_name = resolved_spec.name

        tools_map: dict[str, Callable[..., Any]] = dict(tools) if tools else {}
        tools_map[primary_name] = target_fn

        registry_map: dict[str, ToolSpec] = dict(registry) if registry else {}
        registry_map[primary_name] = resolved_spec

        policies_list = list(policies) if policies is not None else list(default_policies())
        _wire_fallbacks(primary_name, fallbacks, tools_map, registry_map, policies_list)

        engine = RecoveryEngine(
            policies=policies_list,
            detector_suite=detector_suite,
            tracer=tracer,
            registry=registry_map,
            tools=tools_map,
            default_values=default_values,
            max_recovery_attempts=max_attempts,
            pre_validate=pre_validate,
            sleep_fn=sleep_fn,
        )

        call_history: list[ToolCallRecord] = []

        def _finalize_call(wrapper_ref: Any, healing_result: HealingResult) -> Any:
            wrapper_ref.last_result = healing_result
            if healing_result.records:
                call_history.append(healing_result.records[-1])
            if return_healing_result:
                return healing_result
            return healing_result.value

        if inspect.iscoroutinefunction(target_fn):

            @functools.wraps(target_fn)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                bound_args = _bind_arguments_lenient(target_fn, args, kwargs)
                healing_result = await engine.execute_async(
                    primary_name,
                    bound_args,
                    tool_fn=target_fn,
                    history=tuple(call_history),
                )
                return _finalize_call(async_wrapper, healing_result)

            wrapper_fn: Callable[..., Any] = async_wrapper
        else:

            @functools.wraps(target_fn)
            def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
                bound_args = _bind_arguments_lenient(target_fn, args, kwargs)
                healing_result = engine.execute(
                    primary_name,
                    bound_args,
                    tool_fn=target_fn,
                    history=tuple(call_history),
                )
                return _finalize_call(sync_wrapper, healing_result)

            wrapper_fn = sync_wrapper

        def reset_history() -> None:
            call_history.clear()
            wrapper_ref: Any = wrapper_fn
            wrapper_ref.last_result = None

        wrapper_any: Any = wrapper_fn
        wrapper_any.engine = engine
        wrapper_any.tool_spec = resolved_spec
        wrapper_any.history = call_history
        wrapper_any.last_result = None
        wrapper_any.reset_history = reset_history
        result_callable: HealedCallable[R] = wrapper_any
        return result_callable

    if fn is not None:
        return decorator(fn)
    return decorator
