from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from agentheal.core.types import FailureType, ToolSpec, canonical_json, serialize_value
from agentheal.recovery.policies import RecoveryContext

TOKEN_WORD_PATTERN = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    pieces = TOKEN_WORD_PATTERN.findall(text)
    return max(1, math.ceil(len(pieces) * 1.25))


@dataclass(frozen=True)
class MockLLMConfig:
    model_name: str = "agentheal-mock-llm-v1"
    seed: int = 42
    base_prompt_tokens: int = 48
    input_cost_per_1k_tokens: float = 0.002
    output_cost_per_1k_tokens: float = 0.006
    replan_prompt_overhead: int = 32

    def compute_cost_usd(self, prompt_tokens: int, completion_tokens: int) -> float:
        in_cost = (prompt_tokens / 1000.0) * self.input_cost_per_1k_tokens
        out_cost = (completion_tokens / 1000.0) * self.output_cost_per_1k_tokens
        return round(in_cost + out_cost, 8)


@dataclass(frozen=True)
class LLMToolCall:
    tool_name: str
    arguments: dict[str, Any]
    reasoning: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_name": self.tool_name,
            "arguments": serialize_value(self.arguments),
            "reasoning": self.reasoning,
        }


@dataclass(frozen=True)
class LLMResponse:
    tool_call: LLMToolCall
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost_usd: float
    model_name: str
    deterministic_hash: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_call": self.tool_call.to_dict(),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "cost_usd": self.cost_usd,
            "model_name": self.model_name,
            "deterministic_hash": self.deterministic_hash,
            "metadata": serialize_value(self.metadata),
        }


class MockLLM:
    def __init__(
        self,
        config: MockLLMConfig | None = None,
        *,
        scripted_plans: Mapping[str, LLMToolCall] | None = None,
        replan_overrides: Mapping[str, tuple[str, dict[str, Any]]] | None = None,
    ) -> None:
        self._config = config if config is not None else MockLLMConfig()
        self._scripted_plans: dict[str, LLMToolCall] = (
            dict(scripted_plans) if scripted_plans else {}
        )
        self._replan_overrides: dict[str, tuple[str, dict[str, Any]]] = (
            dict(replan_overrides) if replan_overrides else {}
        )
        self._calls_made = 0
        self._total_prompt_tokens = 0
        self._total_completion_tokens = 0
        self._total_cost_usd = 0.0

    @property
    def config(self) -> MockLLMConfig:
        return self._config

    @property
    def calls_made(self) -> int:
        return self._calls_made

    @property
    def total_prompt_tokens(self) -> int:
        return self._total_prompt_tokens

    @property
    def total_completion_tokens(self) -> int:
        return self._total_completion_tokens

    @property
    def total_tokens(self) -> int:
        return self._total_prompt_tokens + self._total_completion_tokens

    @property
    def total_cost_usd(self) -> float:
        return round(self._total_cost_usd, 8)

    def reset_usage(self) -> None:
        self._calls_made = 0
        self._total_prompt_tokens = 0
        self._total_completion_tokens = 0
        self._total_cost_usd = 0.0

    def register_plan(self, key: str, tool_call: LLMToolCall) -> None:
        self._scripted_plans[key] = tool_call

    def register_replan_override(
        self,
        task_or_tool_key: str,
        tool_name: str,
        arguments: Mapping[str, Any],
    ) -> None:
        self._replan_overrides[task_or_tool_key] = (tool_name, dict(arguments))

    def _select_tool_by_prompt(
        self,
        prompt: str,
        tools: Mapping[str, ToolSpec],
    ) -> LLMToolCall:
        prompt_tokens = {
            tok.lower() for tok in re.findall(r"[a-zA-Z0-9]{2,}", prompt)
        }
        best_score = -1.0
        best_spec: ToolSpec | None = None
        for tool_name in sorted(tools.keys()):
            spec = tools[tool_name]
            score = 0.0
            for kw in spec.keywords:
                kw_parts = {tok.lower() for tok in re.findall(r"[a-zA-Z0-9]{2,}", kw)}
                if kw_parts and kw_parts.issubset(prompt_tokens):
                    score += 3.0
                elif kw_parts & prompt_tokens:
                    score += 1.0
            name_parts = {tok.lower() for tok in tool_name.replace("-", "_").split("_") if tok}
            score += 2.0 * len(name_parts & prompt_tokens)
            desc_parts = {tok.lower() for tok in re.findall(r"[a-zA-Z0-9]{2,}", spec.description)}
            score += 0.5 * len(desc_parts & prompt_tokens)
            if score > best_score:
                best_score = score
                best_spec = spec

        if best_spec is None:
            return LLMToolCall(tool_name="noop", arguments={}, reasoning="No tools registered")

        arguments: dict[str, Any] = {}
        raw_props = best_spec.input_schema.get("properties")
        props_map: Mapping[str, Any] = raw_props if isinstance(raw_props, Mapping) else {}
        raw_req = best_spec.input_schema.get("required")
        req_fields = (
            [str(item) for item in raw_req]
            if isinstance(raw_req, Sequence) and not isinstance(raw_req, (str, bytes))
            else []
        )
        for field_name in req_fields:
            prop_raw = props_map.get(field_name)
            prop_schema: Mapping[str, Any] = prop_raw if isinstance(prop_raw, Mapping) else {}
            if "default" in prop_schema:
                arguments[field_name] = prop_schema["default"]
            elif isinstance(prop_schema.get("enum"), Sequence) and prop_schema["enum"]:
                arguments[field_name] = prop_schema["enum"][0]
            elif prop_schema.get("type") == "integer":
                arguments[field_name] = int(prop_schema.get("minimum", 1))
            elif prop_schema.get("type") == "number":
                arguments[field_name] = float(prop_schema.get("minimum", 1.0))
            elif prop_schema.get("type") == "boolean":
                arguments[field_name] = True
            else:
                arguments[field_name] = prompt.strip()

        return LLMToolCall(
            tool_name=best_spec.name,
            arguments=arguments,
            reasoning=f"Selected '{best_spec.name}' deterministically from prompt tokens",
        )

    def propose_tool_call(
        self,
        prompt: str,
        tools: Mapping[str, ToolSpec],
        *,
        task_id: str = "",
        context: Mapping[str, Any] | None = None,
    ) -> LLMResponse:
        if task_id and task_id in self._scripted_plans:
            chosen = self._scripted_plans[task_id]
        elif prompt in self._scripted_plans:
            chosen = self._scripted_plans[prompt]
        else:
            chosen = self._select_tool_by_prompt(prompt, tools)

        tool_schema_tokens = sum(
            estimate_tokens(spec.name) + estimate_tokens(spec.description)
            for spec in tools.values()
        )
        prompt_tokens = (
            self._config.base_prompt_tokens
            + estimate_tokens(prompt)
            + min(240, tool_schema_tokens)
        )
        completion_payload = canonical_json(chosen.to_dict())
        completion_tokens = estimate_tokens(completion_payload)
        total_tokens = prompt_tokens + completion_tokens
        cost_usd = self._config.compute_cost_usd(prompt_tokens, completion_tokens)

        digest_source = f"{self._config.seed}:{task_id}:{prompt}:{completion_payload}"
        det_hash = hashlib.sha256(digest_source.encode("utf-8")).hexdigest()[:16]

        self._calls_made += 1
        self._total_prompt_tokens += prompt_tokens
        self._total_completion_tokens += completion_tokens
        self._total_cost_usd += cost_usd

        return LLMResponse(
            tool_call=chosen,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            cost_usd=cost_usd,
            model_name=self._config.model_name,
            deterministic_hash=det_hash,
            metadata=dict(context) if context else {},
        )

    def replan_from_failure(
        self,
        recovery_context: RecoveryContext,
    ) -> tuple[str, dict[str, Any]] | None:
        task_id = str(recovery_context.record.metadata.get("task_id", ""))
        override = self._replan_overrides.get(task_id) or self._replan_overrides.get(
            recovery_context.record.tool_name
        )
        if override is not None:
            tool_name, args = override
            prompt_tokens = self._config.replan_prompt_overhead + estimate_tokens(
                recovery_context.detection.message
            )
            completion_tokens = estimate_tokens(canonical_json(args)) + 8
            self._calls_made += 1
            self._total_prompt_tokens += prompt_tokens
            self._total_completion_tokens += completion_tokens
            self._total_cost_usd += self._config.compute_cost_usd(prompt_tokens, completion_tokens)
            return tool_name, dict(args)

        if recovery_context.record.metadata.get("deadlock_replan") is True:
            return None

        if recovery_context.detection.failure_type is FailureType.LOOP:
            mutated = dict(recovery_context.record.arguments)
            for key, val in list(mutated.items()):
                if isinstance(val, str) and " " in val.strip():
                    parts = val.strip().split()
                    mutated[key] = " ".join(parts[:-1])
                    prompt_tokens = self._config.replan_prompt_overhead + 16
                    completion_tokens = estimate_tokens(canonical_json(mutated)) + 8
                    self._calls_made += 1
                    self._total_prompt_tokens += prompt_tokens
                    self._total_completion_tokens += completion_tokens
                    self._total_cost_usd += self._config.compute_cost_usd(
                        prompt_tokens,
                        completion_tokens,
                    )
                    return recovery_context.record.tool_name, mutated

        return None
