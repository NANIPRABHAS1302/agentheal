# Quickstart

## Install Locally

```bash
git clone https://github.com/NANIPRABHAS1302/agentheal.git
cd agentheal
python -m venv .venv
pip install -e ".[dev]"
```

## Decorate a Tool with `@heal`

```python
from agentheal import Escalate, JsonlTracer, RepairArgs, RetryBackoff, heal

tracer = JsonlTracer("traces/quickstart.jsonl", agent_name="quickstart-agent")

@heal(
    policies=[RepairArgs(), RetryBackoff(max_retries=2, base_delay_seconds=0.05), Escalate()],
    tracer=tracer,
)
def fetch_articles(query: str, limit: int = 5) -> dict[str, object]:
    return {"query": query, "results": [f"article:{query}:{idx}" for idx in range(limit)]}

output = fetch_articles(qurey="agent reliability", limit="3", unknown_flag=True)
print(output)
```

## Run the Offline CLI

```bash
agentheal run "search documentation for oauth" --fault schema_violation --trace-file demo.jsonl
agentheal replay demo.jsonl
agentheal bench --seed 42 --md-out bench.md
agentheal serve --trace-file demo.jsonl
```
