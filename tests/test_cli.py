from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from agentheal.cli import app
from agentheal.cli import main as cli_main

runner = CliRunner()


def test_cli_version_and_help() -> None:
    version_res = runner.invoke(app, ["--version"])
    assert version_res.exit_code == 0
    assert "agentheal 0.1.0" in version_res.stdout

    help_res = runner.invoke(app, ["--help"])
    assert help_res.exit_code == 0
    for cmd_name in ("run", "bench", "replay", "serve"):
        assert cmd_name in help_res.stdout


def test_cli_run_across_adapters_and_faults(tmp_path: Path) -> None:
    trace_path = tmp_path / "run_trace.jsonl"
    rich_res = runner.invoke(
        app,
        [
            "run",
            "search documentation for oauth",
            "--adapter",
            "plain",
            "--fault",
            "schema_violation",
            "--trace-file",
            str(trace_path),
        ],
    )
    assert rich_res.exit_code == 0
    assert "HEALED" in rich_res.stdout
    assert trace_path.exists()

    cases = [
        ("openai", "wrong_tool", "calculate regional sales tax invoice"),
        ("langgraph", "timeout", "search documentation for retries"),
        ("gemini", "empty_result", "search documentation for telemetry"),
        ("plain", "bad_args", "calculate regional sales tax invoice"),
        ("plain", "loop", "search documentation for distributed trace sampling"),
        ("plain", "none", "search documentation for oauth"),
    ]
    for adapter_name, fault_name, prompt in cases:
        res = runner.invoke(
            app,
            [
                "run",
                prompt,
                "--adapter",
                adapter_name,
                "--fault",
                fault_name,
                "--json",
            ],
        )
        assert res.exit_code == 0, res.stdout
        payload = json.loads(res.stdout)
        assert payload["adapter"] == adapter_name
        assert payload["fault"] == fault_name
        assert payload["healing_result"]["succeeded"] is True
        if fault_name != "none":
            assert payload["healing_result"]["healed"] is True

    bad_fault = runner.invoke(app, ["run", "test", "--fault", "unknown_fault"])
    assert bad_fault.exit_code != 0

    bad_adapter = runner.invoke(app, ["run", "test", "--adapter", "unknown_adapter"])
    assert bad_adapter.exit_code != 0


def test_cli_bench_rich_and_exports(tmp_path: Path) -> None:
    json_out = tmp_path / "bench.json"
    md_out = tmp_path / "bench.md"
    trace_out = tmp_path / "bench.jsonl"

    res = runner.invoke(
        app,
        [
            "bench",
            "--category",
            "timeout",
            "--category",
            "schema_violation",
            "--limit",
            "10",
            "--json-out",
            str(json_out),
            "--md-out",
            str(md_out),
            "--trace-file",
            str(trace_out),
        ],
    )
    assert res.exit_code == 0
    assert "AgentHeal-Bench Summary" in res.stdout
    assert "Overall Comparison" in res.stdout
    assert json_out.exists()
    assert md_out.exists()
    assert trace_out.exists()

    parsed_file = json.loads(json_out.read_text(encoding="utf-8"))
    assert parsed_file["metrics"]["total_tasks"] == 10

    stdout_json = runner.invoke(app, ["bench", "--category", "clean", "--json"])
    assert stdout_json.exit_code == 0
    parsed_stdout = json.loads(stdout_json.stdout)
    assert parsed_stdout["metrics"]["total_tasks"] == 12
    assert parsed_stdout["metrics"]["healed_success_rate"] == 1.0


def test_cli_replay_rich_json_and_errors(tmp_path: Path) -> None:
    trace_path = tmp_path / "replay_source.jsonl"
    run_res = runner.invoke(
        app,
        [
            "run",
            "search documentation for oauth",
            "--fault",
            "timeout",
            "--trace-file",
            str(trace_path),
            "--json",
        ],
    )
    assert run_res.exit_code == 0
    trace_id = json.loads(run_res.stdout)["trace_id"]

    replay_rich = runner.invoke(app, ["replay", str(trace_path)])
    assert replay_rich.exit_code == 0
    assert "AgentHeal Trace Replay" in replay_rich.stdout
    assert "Trace Event Timeline" in replay_rich.stdout

    replay_json = runner.invoke(
        app,
        ["replay", str(trace_path), "--trace-id", trace_id, "--failures-only", "--json"],
    )
    assert replay_json.exit_code == 0
    replayed = json.loads(replay_json.stdout)
    assert replayed["summary"]["trace_id"] == trace_id
    assert len(replayed["events"]) >= 2
    assert all(
        evt["kind"]
        in {"failure_detected", "recovery_attempt", "recovery_succeeded", "recovery_failed"}
        for evt in replayed["events"]
    )

    missing_res = runner.invoke(app, ["replay", str(tmp_path / "does_not_exist.jsonl")])
    assert missing_res.exit_code == 1

    no_match = runner.invoke(app, ["replay", str(trace_path), "--trace-id", "trace_none"])
    assert no_match.exit_code == 1


def test_cli_serve_dry_run_and_uvicorn_invocation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "traces.sqlite3"
    trace_path = tmp_path / "preload.jsonl"

    dry_res = runner.invoke(
        app,
        [
            "serve",
            "--host",
            "127.0.0.1",
            "--port",
            "8765",
            "--db",
            str(db_path),
            "--trace-file",
            str(trace_path),
            "--dry-run",
        ],
    )
    assert dry_res.exit_code == 0
    assert "127.0.0.1:8765" in dry_res.stdout
    assert "dry-run" in dry_res.stdout

    launched: dict[str, Any] = {}

    def fake_launch(asgi_app: Any, host: str, port: int) -> None:
        launched["app"] = asgi_app
        launched["host"] = host
        launched["port"] = port

    monkeypatch.setattr(cli_main, "_launch_uvicorn", fake_launch)
    live_res = runner.invoke(
        app,
        ["serve", "--host", "0.0.0.0", "--port", "9001", "--db", str(db_path)],
    )
    assert live_res.exit_code == 0
    assert launched["host"] == "0.0.0.0"
    assert launched["port"] == 9001
    assert launched["app"] is not None


def test_bench_csv_with_json_stdout(tmp_path: Path) -> None:
    path = tmp_path / "tasks.csv"
    result = runner.invoke(app, ["bench", "--limit", "10", "--csv-out", str(path), "--json"])
    assert result.exit_code == 0
    outcomes = json.loads(result.stdout)["outcomes"]
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 10
    assert [row["task_id"] for row in rows] == [item["task_id"] for item in outcomes]
