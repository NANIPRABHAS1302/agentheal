from __future__ import annotations

import functools
import inspect
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from agentheal.adapters.base import AdapterExecution, AdapterToolCall, BaseAdapter
from agentheal.core.types import ToolSpec, serialize_value


def _bind_positional_args(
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


class PlainFunctionAdapter(BaseAdapter):
    def wrap(
        self,
        fn: Callable[..., Any],
        *,
        spec: ToolSpec | None = None,
        name: str | None = None,
        return_execution: bool = False,
    ) -> Callable[..., Any]:
        registered_spec = self.register_tool(fn, spec=spec, name=name)
        tool_name = registered_spec.name

        @functools.wraps(fn)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            bound = _bind_positional_args(fn, args, kwargs)
            execution = self.invoke(tool_name, bound)
            if return_execution:
                return execution
            return execution.healing_result.value

        return wrapped

    def invoke(
        self,
        tool_name: str,
        arguments: Mapping[str, Any] | None = None,
        *,
        intent: str = "",
        trace_id: str | None = None,
        parent_span_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> AdapterExecution:
        call = AdapterToolCall(
            call_id=self.ensure_call_id(None),
            tool_name=tool_name,
            arguments=dict(arguments) if arguments else {},
            raw_arguments=dict(arguments) if arguments else {},
            intent=intent,
            metadata=dict(metadata) if metadata else {},
        )
        healing_result = self.execute_normalized(
            call,
            trace_id=trace_id,
            parent_span_id=parent_span_id,
        )
        formatted = {
            "tool_name": healing_result.final_tool_name,
            "arguments": serialize_value(healing_result.final_arguments),
            "result": serialize_value(healing_result.value),
            "succeeded": healing_result.succeeded,
            "healed": healing_result.healed,
            "attempts": healing_result.attempts,
        }
        return AdapterExecution(
            call=call,
            healing_result=healing_result,
            formatted_response=formatted,
        )

    def invoke_batch(
        self,
        calls: Sequence[tuple[str, Mapping[str, Any]]],
        *,
        intent: str = "",
        trace_id: str | None = None,
        parent_span_id: str | None = None,
    ) -> list[AdapterExecution]:
        return [
            self.invoke(
                tool_name,
                args,
                intent=intent,
                trace_id=trace_id,
                parent_span_id=parent_span_id,
            )
            for tool_name, args in calls
        ]

    def export_tool_definitions(self) -> list[dict[str, Any]]:
        definitions: list[dict[str, Any]] = []
        for tool_name in sorted(self._engine.registry.keys()):
            spec = self._engine.registry[tool_name]
            definitions.append(
                {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": serialize_value(spec.input_schema),
                }
            )
        return definitions
