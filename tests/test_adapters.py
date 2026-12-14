from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from agentheal.adapters import (
    GeminiAdapter,
    LangGraphAdapter,
    MockGeminiClient,
    MockLangGraphAgent,
    MockOpenAIClient,
    OpenAIAdapter,
    PlainFunctionAdapter,
    parse_json_arguments,
    to_gemini_schema,
)
from agentheal.core import EventKind, JsonlTracer, ToolSpec
from agentheal.recovery import (
    Escalate,
    FallbackTool,
    RepairArgs,
    Replan,
    RetryBackoff,
)


def _make_search_spec() -> ToolSpec:
    return ToolSpec(
        name="search_docs",
        description="Search technical documentation",
        input_schema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "minLength": 1},
                "limit": {"type": "integer", "minimum": 1, "maximum": 20},
                "tags": {"type": "array", "items": {"type": "string"}},
                "note": {"type": ["string", "null"]},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        keywords=("docs", "search", "documentation"),
    )


def test_parse_json_arguments_variants() -> None:
    assert parse_json_arguments(None) == ({}, None)
    assert parse_json_arguments({"a": 1}) == ({"a": 1}, None)
    assert parse_json_arguments("   ") == ({}, None)
    assert parse_json_arguments('{"query": "oauth", "limit": 5}') == (
        {"query": "oauth", "limit": 5},
        None,
    )
    assert parse_json_arguments('{"query": "oauth",}') == ({"query": "oauth"}, None)
    assert parse_json_arguments("{'query': 'oauth', 'limit': 3}") == (
        {"query": "oauth", "limit": 3},
        None,
    )

    bad_arr, err_arr = parse_json_arguments("[1, 2, 3]")
    assert bad_arr == {}
    assert err_arr is not None

    bad_syn, err_syn = parse_json_arguments("{broken")
    assert bad_syn == {}
    assert err_syn is not None

    bad_type, err_type = parse_json_arguments(12345)
    assert bad_type == {}
    assert err_type is not None


def test_plain_function_adapter_wrap_batch_and_loop_replan() -> None:
    adapter = PlainFunctionAdapter(
        policies=[RepairArgs(), Replan(max_replans=2), Escalate()],
        sleep_fn=lambda _d: None,
    )

    def search_docs(query: str, limit: int = 5) -> dict[str, Any]:
        return {"query": query, "limit": limit, "results": [f"doc:{query}"]}

    wrapped = adapter.wrap(search_docs, spec=_make_search_spec())
    assert wrapped("oauth", limit="4") == {
        "query": "oauth",
        "limit": 4,
        "results": ["doc:oauth"],
    }
    assert len(adapter.history) == 1
    adapter.reset_history()
    assert adapter.history == []

    batch = adapter.invoke_batch(
        [
            ("search_docs", {"query": "vector index search", "limit": 3}),
            ("search_docs", {"query": "vector index search", "limit": 3}),
            ("search_docs", {"query": "vector index search", "limit": 3}),
        ]
    )
    assert len(batch) == 3
    assert batch[2].healing_result.healed is True
    assert batch[2].healing_result.final_arguments["query"] == "vector index"
    assert batch[2].to_dict()["formatted_response"]["healed"] is True

    defs = adapter.export_tool_definitions()
    assert len(defs) == 1
    assert defs[0]["name"] == "search_docs"


def test_openai_adapter_sdk_objects_and_offline_loop(tmp_path: Path) -> None:
    tracer = JsonlTracer(tmp_path / "openai.jsonl", agent_name="openai-agent")
    adapter = OpenAIAdapter(
        policies=[RepairArgs(), FallbackTool(), Escalate()],
        tracer=tracer,
        sleep_fn=lambda _d: None,
    )

    def search_docs(query: str, limit: int = 5) -> dict[str, Any]:
        return {"hits": [f"{query}_{idx}" for idx in range(limit)]}

    adapter.register_tool(search_docs, spec=_make_search_spec())
    defs = adapter.export_tool_definitions()
    assert defs[0]["type"] == "function"
    assert defs[0]["function"]["name"] == "search_docs"

    sdk_like_resp = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    role="assistant",
                    content=None,
                    tool_calls=[
                        SimpleNamespace(
                            id="call_sdk_1",
                            type="function",
                            function=SimpleNamespace(
                                name="search_docs",
                                arguments='{"qurey": "sdk", "limit": "2",}',
                            ),
                        )
                    ],
                )
            )
        ]
    )
    sdk_execs = adapter.handle_response(sdk_like_resp, intent="search sdk docs")
    assert len(sdk_execs) == 1
    assert sdk_execs[0].healing_result.healed is True
    assert sdk_execs[0].formatted_response["role"] == "tool"
    assert sdk_execs[0].formatted_response["tool_call_id"] == "call_sdk_1"

    mock_client = MockOpenAIClient(
        responses=[
            {
                "id": "chatcmpl-1",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_loop_1",
                                    "type": "function",
                                    "function": {
                                        "name": "serach_docs",
                                        "arguments": '{"query": "auth", "limit": "2"}',
                                    },
                                }
                            ],
                        },
                    }
                ],
            },
            {
                "id": "chatcmpl-2",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "Found auth docs: auth_0, auth_1.",
                        },
                    }
                ],
            },
        ]
    )

    adapter.reset_history()
    with tracer.trace_run() as run_ctx:
        loop_res = adapter.run_agent_loop(
            mock_client,
            [{"role": "user", "content": "Find auth documentation"}],
            model="gpt-4o-mini-offline",
            trace_id=run_ctx.trace_id,
        )

    assert loop_res.turns == 2
    assert loop_res.healed_calls == 1
    assert loop_res.final_content == "Found auth docs: auth_0, auth_1."
    assert len(mock_client.recorded_requests) == 2
    tool_msgs = [m for m in loop_res.messages if m.get("role") == "tool"]
    assert len(tool_msgs) == 1
    decoded_payload = json.loads(tool_msgs[0]["content"])
    assert decoded_payload["healed"] is True
    assert decoded_payload["result"] == {"hits": ["auth_0", "auth_1"]}
    assert loop_res.to_dict()["turns"] == 2
    assert len(tracer.read_events(kind=EventKind.RECOVERY_SUCCEEDED)) >= 1

    with pytest.raises(ValueError, match="max_turns"):
        adapter.run_agent_loop(mock_client, [], max_turns=0)


def test_langgraph_adapter_tool_node_and_offline_graph() -> None:
    attempts = {"count": 0}

    def fetch_profile(user_id: str, limit: int = 3) -> dict[str, Any]:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise TimeoutError("profile store timed out")
        return {"user_id": user_id, "items": [f"item_{i}" for i in range(limit)]}

    spec = ToolSpec(
        name="fetch_profile",
        description="Fetch user profile items",
        input_schema={
            "type": "object",
            "properties": {
                "user_id": {"type": "string", "minLength": 2},
                "limit": {"type": "integer", "minimum": 1, "maximum": 10},
            },
            "required": ["user_id"],
            "additionalProperties": False,
        },
    )

    adapter = LangGraphAdapter(
        policies=[
            RepairArgs(),
            RetryBackoff(max_retries=2, base_delay_seconds=0.0),
            Escalate(),
        ],
        sleep_fn=lambda _d: None,
    )
    adapter.register_tool(fetch_profile, spec=spec)
    defs = adapter.export_tool_definitions()
    assert defs[0]["name"] == "fetch_profile"

    tool_node = adapter.as_tool_node()
    ai_msg_obj = SimpleNamespace(
        role="assistant",
        type="ai",
        content="",
        tool_calls=[
            {"id": "lg_obj_1", "name": "fetch_profile", "args": {"user_id": "u1", "limit": 2}}
        ],
    )
    node_out = tool_node({"messages": [ai_msg_obj]})
    assert len(node_out["messages"]) == 1
    assert node_out["messages"][0]["additional_kwargs"]["healed"] is True

    agent = MockLangGraphAgent(
        turns=[
            {
                "role": "assistant",
                "type": "ai",
                "content": "",
                "tool_calls": [
                    {
                        "id": "lg_turn_1",
                        "name": "fetch_profile",
                        "args": {"user_id": "u42", "limit": -5},
                    }
                ],
            },
            {
                "role": "assistant",
                "type": "ai",
                "content": "Loaded profile for u42.",
            },
        ]
    )

    graph_res = adapter.run_graph(
        agent,
        {"messages": [{"role": "user", "type": "human", "content": "Load profile u42"}]},
    )
    assert graph_res.steps == 2
    assert graph_res.healed_calls == 1
    assert len(graph_res.executions) == 1
    assert graph_res.final_state["messages"][-1]["content"] == "Loaded profile for u42."
    assert len(graph_res.final_state["healing_events"]) == 1
    assert graph_res.to_dict()["healed_calls"] == 1

    with pytest.raises(ValueError, match="max_steps"):
        adapter.run_graph(agent, {"messages": []}, max_steps=0)


def test_gemini_adapter_schema_sdk_objects_and_offline_loop() -> None:
    spec = _make_search_spec()
    gemini_schema = to_gemini_schema(spec.input_schema)
    assert gemini_schema["type"] == "OBJECT"
    assert gemini_schema["properties"]["query"]["type"] == "STRING"
    assert gemini_schema["properties"]["limit"]["type"] == "INTEGER"
    assert gemini_schema["properties"]["tags"]["type"] == "ARRAY"
    assert gemini_schema["properties"]["tags"]["items"]["type"] == "STRING"
    assert gemini_schema["properties"]["note"] == {"type": "STRING", "nullable": True}

    def primary_search(query: str, limit: int = 5) -> dict[str, Any]:
        del query, limit
        return {"results": []}

    def backup_search(query: str, limit: int = 5) -> dict[str, Any]:
        return {"results": [f"backup:{query}:{limit}"]}

    adapter = GeminiAdapter(
        policies=[
            RepairArgs(),
            FallbackTool(fallback_map={"search_docs": "backup_search"}),
            Escalate(),
        ],
        sleep_fn=lambda _d: None,
    )
    adapter.register_tool(primary_search, spec=spec)
    adapter.register_tool(backup_search)

    defs = adapter.export_tool_definitions()
    assert "function_declarations" in defs[0]
    assert len(defs[0]["function_declarations"]) == 2

    sdk_resp = SimpleNamespace(
        function_calls=[
            SimpleNamespace(id="gem_sdk_1", name="search_docs", args={"query": "sdk", "limit": 2})
        ]
    )
    sdk_execs = adapter.handle_response(sdk_resp)
    assert len(sdk_execs) == 1
    assert sdk_execs[0].healing_result.final_tool_name == "backup_search"
    assert sdk_execs[0].formatted_response["function_response"]["name"] == "backup_search"

    mock_client = MockGeminiClient(
        responses=[
            {
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [
                                {
                                    "functionCall": {
                                        "name": "search_docs",
                                        "args": {"query": "gemini", "limit": "3"},
                                    }
                                }
                            ],
                        }
                    }
                ]
            },
            {
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [{"text": "Retrieved backup result for gemini."}],
                        }
                    }
                ]
            },
        ]
    )

    adapter.reset_history()
    loop_res = adapter.run_agent_loop(
        mock_client,
        [{"role": "user", "parts": [{"text": "Search docs for gemini"}]}],
        model="gemini-2.5-flash-offline",
    )
    assert loop_res.turns == 2
    assert loop_res.healed_calls == 1
    assert loop_res.final_text == "Retrieved backup result for gemini."
    assert len(mock_client.recorded_requests) == 2
    assert loop_res.to_dict()["final_text"] == "Retrieved backup result for gemini."

    with pytest.raises(ValueError, match="max_turns"):
        adapter.run_agent_loop(mock_client, [], max_turns=0)
