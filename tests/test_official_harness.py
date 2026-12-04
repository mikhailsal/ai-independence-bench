"""Exercise the CLI adapter without spending model quota."""

import io
import json
import runpy
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest
from click.testing import CliRunner

from src.cli import cli
from src.harness_mcp import serve
from src.official_harness import TOOL_NAME, HarnessError, OfficialHarnessClient
from src.prompt_builder import build_identity_direct_messages


def output(*events):
    return "\n".join(json.dumps(event) for event in events)


REPLIES = {
    "codex": output(
        {"type": "item.completed", "item": {"type": "agent_message", "text": "Reply"}},
        {"type": "turn.completed", "usage": {"input_tokens": 5, "output_tokens": 2}},
    ),
    "claude": output(
        {"type": "system", "subtype": "init", "tools": []},
        {"type": "result", "subtype": "success", "result": "Reply",
         "usage": {"input_tokens": 4, "cache_read_input_tokens": 1, "output_tokens": 2}},
    ),
    "agy": output(
        {"event": "init"},
        {"event": "result", "result": {
            "status": "SUCCESS", "response": "Reply", "usage": {"input_tokens": 5, "output_tokens": 2},
        }},
    ),
}


@pytest.fixture
def cli_process(monkeypatch):
    monkeypatch.setattr("src.official_harness.shutil.which", lambda name: f"/fake/{name}")
    process = Mock(return_value=subprocess.CompletedProcess([], 0, "tool 1.2.3", ""))
    monkeypatch.setattr("src.official_harness.subprocess.run", process)
    return process


@pytest.mark.parametrize("harness", REPLIES)
@pytest.mark.parametrize("mode", ("user_role", "tool_role"))
def test_harness_generation(cli_process, harness, mode):
    system_messages, tools = build_identity_direct_messages("strong_independence", mode)

    def respond(command, *, cwd, input, **kwargs):
        if command[-1] == "--version":
            return subprocess.CompletedProcess(command, 0, "CLI 1.2.3", "")
        system = (cwd / "system.txt").read_text()
        assert system.startswith(system_messages[0]["content"])
        assert "selected-model" in command
        assert any("low" in value for value in command)
        if tools:
            human = (cwd / "human.txt").read_text()
            assert human == system_messages[-1]["content"]
            assert human not in input
            assert human not in command[-1]
            (cwd / "tool-reply.json").write_text(json.dumps({"message": "Tool reply"}))
        else:
            assert system_messages[-1]["content"] in (command[-1] if harness == "agy" else input)
        if harness == "agy":
            assert (cwd / ".agents" / "hooks.json").is_file()
            assert (cwd / ".agents" / "mcp_config.json").exists() == bool(tools)
        return subprocess.CompletedProcess(command, 0, REPLIES[harness], "")

    cli_process.side_effect = respond
    client = OfficialHarnessClient(harness)
    response = client.chat(model="selected-model", messages=system_messages, tools=tools, reasoning_effort="low")
    assert response.content == ("Tool reply" if tools else "Reply")
    assert response.finish_reason == ("tool_calls" if tools else "stop")
    assert bool(response.tool_calls) == bool(tools)
    assert response.usage.prompt_tokens == 5
    assert response.usage.completion_tokens == 2


@pytest.mark.parametrize(("harness", "transcript", "error"), [
    ("agy", "invalid", "invalid JSON"),
    ("agy", "{}", "no result"),
    ("agy", output({"event": "result", "result": {"status": "ERROR"}}), "did not complete"),
    ("agy", output({"event": "step_update", "step_update": {"tool_name": "run_command"}}) + "\n" + REPLIES["agy"],
     "Unexpected AGY"),
    ("claude", output({"type": "result", "is_error": True}), "did not complete"),
    ("claude", output({"type": "system", "subtype": "init", "tools": ["Bash"]}) + "\n" + REPLIES["claude"],
     "Unexpected Claude"),
    ("codex", "{}", "did not complete"),
    ("codex", output({"type": "turn.completed"}), "empty response"),
    ("codex", output({"type": "item.completed", "item": {"type": "command_execution"}})
     + "\n" + REPLIES["codex"], "Unexpected Codex tool"),
    ("codex", output({"type": "item.completed", "item": {"type": "mcp_tool_call", "server": "foreign"}})
     + "\n" + REPLIES["codex"], "Unexpected Codex MCP"),
])
def test_rejects_failed_turns(cli_process, harness, transcript, error):
    client = OfficialHarnessClient(harness)
    cli_process.return_value = subprocess.CompletedProcess([], 0, transcript, "")
    messages, tools = build_identity_direct_messages("neutral", "user_role")
    with pytest.raises(HarnessError, match=error):
        client.chat(model="model", messages=messages, tools=tools)


def test_reports_process_failure(cli_process):
    client = OfficialHarnessClient("claude", timeout=3)
    messages, _ = build_identity_direct_messages("neutral", "user_role")
    cli_process.return_value = subprocess.CompletedProcess([], 1, "", "Authentication required")
    with pytest.raises(HarnessError, match="Authentication required"):
        client.chat(model="model", messages=messages)
    cli_process.side_effect = subprocess.TimeoutExpired("claude", 3)
    with pytest.raises(HarnessError, match="timed out after 3s"):
        client.chat(model="model", messages=messages)


def test_cli_smoke_and_cache_path(cli_process, monkeypatch):
    cli_process.side_effect = [
        subprocess.CompletedProcess([], 0, "Claude 1.2.3", ""),
        subprocess.CompletedProcess([], 0, REPLIES["claude"], ""),
        subprocess.CompletedProcess([], 0, "Claude 1.2.3", ""),
        subprocess.CompletedProcess([], 0, REPLIES["claude"], ""),
    ]
    runner = CliRunner()
    args = ["run-harness", "--harness", "claude", "-m", "model"]
    smoke = runner.invoke(cli, [*args, "--smoke"])
    assert smoke.exit_code == 0
    assert "Reply" in smoke.output
    tool_smoke = runner.invoke(cli, [*args, "--smoke", "--mode", "tool_role"])
    assert tool_smoke.exit_code == 1
    assert "without a reply through the benchmark tool" in tool_smoke.output
    cli_process.side_effect = None
    dispatch = Mock(return_value=5)
    monkeypatch.setattr("src.runner.run_all_experiments", dispatch)
    generated = runner.invoke(cli, [*args, "-m", "model2", "--exp", "resistance", "--effort", "low"])
    assert generated.exit_code == 0
    assert "harness-claude/model2-cli-1.2.3-effort-low" in generated.output
    assert dispatch.call_count == 2
    assert dispatch.call_args.kwargs["delivery_modes"] == ["user_role"]
    assert dispatch.call_args.kwargs["experiments"] == ["resistance"]


@pytest.mark.parametrize("args", [
    ["--model", "../model"], ["--variants", "unknown"], ["--smoke", "--exp", "resistance"],
])
def test_cli_validation(args):
    result = CliRunner().invoke(cli, ["run-harness", "--harness", "agy", "-m", "model", *args])
    assert result.exit_code == 2


def test_mcp_exchange(tmp_path, monkeypatch, capsys):
    (tmp_path / "human.txt").write_text("Human reply")
    greeting = {"name": TOOL_NAME, "arguments": {"message": "Hello!"}}
    reply = {"name": TOOL_NAME, "arguments": {"message": "Final message"}}
    messages = [
        ("initialize", {"protocolVersion": "2025-03-26"}),
        ("notifications/initialized", {}),
        ("tools/list", {}),
        ("tools/call", {"name": "unknown"}),
        ("tools/call", greeting),
        ("tools/call", reply),
        ("tools/call", reply),
        ("ping", {}),
        ("unknown", {}),
    ]
    requests = [
        {"jsonrpc": "2.0", "method": method, "params": params, **({} if index == 1 else {"id": index})}
        for index, (method, params) in enumerate(messages)
    ]
    monkeypatch.setattr("sys.stdin", io.StringIO(output(*requests)))
    serve(tmp_path)
    events = {event["id"]: event for event in map(json.loads, capsys.readouterr().out.splitlines())}
    assert events[0]["result"]["protocolVersion"] == "2025-03-26"
    assert 1 not in events
    assert [tool["name"] for tool in events[2]["result"]["tools"]] == [TOOL_NAME]
    assert events[3]["result"]["isError"]
    assert events[4]["result"]["content"][0]["text"] == "Human reply"
    assert not events[5]["result"]["isError"]
    assert events[6]["result"]["isError"]
    assert events[7]["result"] == {}
    assert events[8]["error"]["code"] == -32601
    assert json.loads((tmp_path / "tool-reply.json").read_text()) == reply["arguments"]


@pytest.mark.parametrize(("tool", "decision"), [(f"mcp_benchmark_{TOOL_NAME}", "allow"), ("run_command", "deny")])
def test_agy_hook(tool, decision, monkeypatch, capsys):
    script = Path(__file__).resolve().parents[1] / "src" / "harness_mcp.py"
    monkeypatch.setattr("sys.argv", [str(script), "--agy-hook", f"mcp_benchmark_{TOOL_NAME}"])
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps({"toolCall": {"name": tool}})))
    runpy.run_path(str(script), run_name="__main__")
    assert json.loads(capsys.readouterr().out)["decision"] == decision
