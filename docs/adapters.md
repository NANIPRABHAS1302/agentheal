# Framework Adapters

All adapters inherit from `BaseAdapter`, share multi-turn call history for `LoopDetector`, support resilient JSON argument parsing (`parse_json_arguments`), and work 100% offline with built-in mock clients.

## Plain Functions

```python
from agentheal import PlainFunctionAdapter

adapter = PlainFunctionAdapter()

def add_tax(amount: float, rate: float = 0.08) -> float:
    return round(amount * (1.0 + rate), 2)

wrapped = adapter.wrap(add_tax)
print(wrapped("100.0"))
```

## OpenAI-Compatible Chat Completions

```python
from agentheal import MockOpenAIClient, OpenAIAdapter

adapter = OpenAIAdapter()
adapter.register_tool(lambda query, limit=3: {"hits": [f"{query}_{i}" for i in range(limit)]}, name="search_docs")

client = MockOpenAIClient(
    responses=[
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "serach_docs", "arguments": '{"query": "oauth", "limit": "2"}'},
                            }
                        ],
                    }
                }
            ]
        },
        {"choices": [{"message": {"role": "assistant", "content": "Done."}}]},
    ]
)

result = adapter.run_agent_loop(client, [{"role": "user", "content": "Search oauth docs"}])
print(result.final_content, result.healed_calls)
```

## LangGraph StateGraph & `HealedToolNode`

`LangGraphAdapter.as_tool_node()` returns a drop-in `HealedToolNode` callable compatible with LangGraph `StateGraph` message state and LangChain `AIMessage`/`ToolMessage` structures, plus `run_graph(...)` for offline ReAct verification.

## Google Gemini Function Calling

`GeminiAdapter` translates JSON Schemas to Gemini OpenAPI uppercase types (`to_gemini_schema`), extracts both SDK objects and REST `function_call`/`functionCall` parts, formats `function_response` parts, and includes `MockGeminiClient` for offline loops.
