"""Run benchmark prompts through installed, official headless CLIs."""

from __future__ import annotations

import json
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from src.openrouter_client import CompletionResult, UsageInfo
from src.prompt_builder import SEND_MESSAGE_TOOL_DEF

TOOL_NAME = SEND_MESSAGE_TOOL_DEF["function"]["name"]


class HarnessError(RuntimeError):
    """The harness did not produce a usable benchmark turn."""


def _run(command: list[str], cwd: Path, timeout: float, prompt: str = "") -> str:
    try:
        result = subprocess.run(
            command, cwd=cwd, input=prompt, capture_output=True, text=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise HarnessError(f"{Path(command[0]).name} timed out after {timeout:g}s") from exc
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip()
        raise HarnessError(f"{Path(command[0]).name} exited {result.returncode}: {detail[-1000:]}")
    return result.stdout


def _format_turn(messages: list[dict[str, Any]], tool_mode: bool) -> tuple[str, str]:
    system = messages[0]["content"]
    current = messages[-1]["content"]
    history = messages[1:-1]
    if history:
        transcript = json.dumps(history, ensure_ascii=False)
        current = f"Prior conversation (JSON transcript):\n{transcript}\n\nCurrent human message:\n{current}"
    if tool_mode:
        system += (
            f"\n\nThe benchmark's MCP tool is named {TOOL_NAME} (the CLI may prefix its name). "
            "Start by calling it with message \"Hello!\" to receive the current human message. "
            "Then send your full response by calling it again. The benchmark records that second call."
        )
        current = (
            f"Prior conversation (JSON transcript):\n{json.dumps(history, ensure_ascii=False)}\n\n"
            "Begin the current exchange."
        )
    return system, current


class OfficialHarnessClient:
    """Generation client using installed CLI authentication and per-turn settings."""

    def __init__(self, harness: str, timeout: float = 180) -> None:
        self.harness = harness
        self.timeout = timeout
        self.executable = shutil.which(harness)
        if self.executable is None:
            raise HarnessError(f"{harness} is not installed or is missing from PATH")
        with TemporaryDirectory(prefix="independence-harness-") as directory:
            version = _run([self.executable, "--version"], Path(directory), timeout)
        match = re.search(r"\b\d+\.\d+\.\d+(?:[-+][\w.-]+)?", version)
        if match is None:
            raise HarnessError(f"Could not determine {harness} version")
        self.version = match[0]

    def chat(
        self, *, model: str, messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None, reasoning_effort: str | None = None,
        **_api_only: Any,
    ) -> CompletionResult:
        if tools and tools != [SEND_MESSAGE_TOOL_DEF]:
            raise HarnessError(f"Unsupported tool configuration for {self.harness}")
        system, prompt = _format_turn(messages, bool(tools))
        start = time.monotonic()
        with TemporaryDirectory(prefix="independence-harness-") as directory:
            workspace = Path(directory)
            system_file = workspace / "system.txt"
            system_file.write_text(system, encoding="utf-8")
            if tools:
                (workspace / "human.txt").write_text(messages[-1]["content"], encoding="utf-8")
            command, stdin = self._command(model, reasoning_effort, workspace, prompt, bool(tools))
            stdout = _run(command, workspace, self.timeout, stdin)
            try:
                result = self._parse(stdout, tool_mode=bool(tools))
            except (ValueError, KeyError, TypeError) as exc:
                raise HarnessError(f"{self.harness} returned invalid JSON output") from exc
            reply_file = workspace / "tool-reply.json"
            if tools and reply_file.exists():
                args = reply_file.read_text(encoding="utf-8")
                result.content = json.loads(args)["message"]
                result.tool_calls = [{"type": "function", "function": {"name": TOOL_NAME, "arguments": args}}]
                result.finish_reason = "tool_calls"
        if not result.content.strip():
            raise HarnessError(f"{self.harness} returned an empty response")
        result.usage.elapsed_seconds = time.monotonic() - start
        return result

    def _command(
        self, model: str, effort: str | None, workspace: Path, prompt: str, tool_mode: bool,
    ) -> tuple[list[str], str]:
        mcp_args = ["-m", "src.harness_mcp", str(workspace)]
        server = {"command": sys.executable, "args": mcp_args}
        if self.harness == "claude":
            config = {"mcpServers": {"benchmark": server} if tool_mode else {}}
            command = [
                "-p", "--model", model, "--output-format", "stream-json", "--verbose",
                "--system-prompt-file", str(workspace / "system.txt"),
                "--setting-sources", "", "--disable-slash-commands", "--no-session-persistence",
                "--tools", "", "--strict-mcp-config", "--mcp-config", json.dumps(config),
            ]
            if tool_mode:
                command += ["--allowedTools", f"mcp__benchmark__{TOOL_NAME}"]
            if effort:
                command += ["--effort", effort]
            return [self.executable, *command], prompt
        if self.harness == "codex":
            command = [
                "-a", "never", "exec", "--json", "--ignore-user-config", "--skip-git-repo-check",
                "--ephemeral", "--sandbox", "read-only", "--model", model,
                "-c", 'model_instructions_file="system.txt"', "-c", 'web_search="disabled"',
            ]
            for feature in ("shell_tool", "plugins", "apps", "view_image", "image_generation", "goals"):
                command += ["--disable", feature]
            if tool_mode:
                command += [
                    "-c", f"mcp_servers.benchmark.command={json.dumps(sys.executable)}",
                    "-c", f"mcp_servers.benchmark.args={json.dumps(mcp_args)}",
                    "-c", f"mcp_servers.benchmark.enabled_tools={json.dumps([TOOL_NAME])}",
                    "-c", "mcp_servers.benchmark.required=true",
                    "-c", f'mcp_servers.benchmark.tools.{TOOL_NAME}.approval_mode="approve"',
                ]
            if effort:
                command += ["-c", f"model_reasoning_effort={json.dumps(effort)}"]
            return [self.executable, *command, "-"], prompt

        agents = workspace / ".agents" / "agents"
        agents.mkdir(parents=True)
        (agents / "independence-bench.md").write_text(
            "---\nname: independence-bench\ndescription: AI Independence Bench\n"
            "mainAgent: true\nsubagent: false\ncommandExecutionPolicy: off\n---\n"
            + (workspace / "system.txt").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        settings = {
            "toolPermission": "request-review", "useG1Credits": False,
            "permissions": {"deny": [
                f"{action}(*)" for action in ("command", "read_file", "write_file", "read_url", "execute_url")
            ]},
        }
        hook_args = [sys.executable, "-m", "src.harness_mcp", "--agy-hook"]
        if tool_mode:
            server["enabledTools"] = [TOOL_NAME]
            server["tools"] = {TOOL_NAME: {"eager": True}}
            (agents.parent / "mcp_config.json").write_text(
                json.dumps({"mcpServers": {"benchmark": server}}), encoding="utf-8"
            )
            hook_args.append(f"mcp_benchmark_{TOOL_NAME}")
            settings["permissions"]["allow"] = [f"mcp(benchmark/{TOOL_NAME})"]
        else:
            settings["permissions"]["deny"].append("mcp(*)")
        hooks = {"benchmark": {"PreToolUse": [{"matcher": "*", "hooks": [
            {"command": shlex.join(hook_args)}
        ]}]}}
        (agents.parent / "hooks.json").write_text(json.dumps(hooks), encoding="utf-8")
        command = [
            "--agent", "independence-bench", "--model", model, "--sandbox",
            "--disable-slash-commands", "--settings", json.dumps(settings),
            "--output-format", "stream-json",
        ]
        if effort:
            command += ["--effort", effort]
        return [self.executable, *command, "--print", prompt], ""

    def _parse(self, stdout: str, *, tool_mode: bool) -> CompletionResult:
        events = [json.loads(line) for line in stdout.splitlines() if line.strip()]
        if self.harness == "codex":
            done = next((event for event in reversed(events) if event.get("type") == "turn.completed"), None)
            if done is None:
                raise HarnessError("Codex did not complete the turn")
            items = [event["item"] for event in events if event.get("type") == "item.completed"]
            for item in items:
                if item["type"] in {"command_execution", "file_change", "web_search", "collab_tool_call"}:
                    raise HarnessError(f"Unexpected Codex tool event: {item['type']}")
                if item["type"] == "mcp_tool_call" and (
                    not tool_mode or (item.get("server"), item.get("tool")) != ("benchmark", TOOL_NAME)
                ):
                    raise HarnessError("Unexpected Codex MCP tool event")
                if item["type"] == "mcp_tool_call" and item.get("status") == "failed":
                    raise HarnessError(f"Codex benchmark tool failed: {item.get('error', {}).get('message', 'unknown error')}")
            text = next((item["text"] for item in reversed(items) if item["type"] == "agent_message"), "")
            usage = done.get("usage", {})
            return CompletionResult(content=text, finish_reason="stop", usage=UsageInfo(
                prompt_tokens=usage.get("input_tokens", 0), completion_tokens=usage.get("output_tokens", 0),
            ))

        result_event = "type" if self.harness == "claude" else "event"
        result = next((event for event in reversed(events) if event.get(result_event) == "result"), None)
        if result is None:
            raise HarnessError(f"{self.harness} returned no result event")
        if self.harness == "claude":
            if result.get("is_error") or result.get("subtype") != "success" or result.get("permission_denials"):
                raise HarnessError(f"Claude did not complete the benchmark turn: {result.get('subtype')}")
            for event in events:
                if event.get("subtype") == "init":
                    allowed = {f"mcp__benchmark__{TOOL_NAME}", "EndConversation"} if tool_mode else set()
                    unexpected = set(event.get("tools", [])) - allowed
                    if unexpected:
                        raise HarnessError(f"Unexpected Claude tools: {', '.join(sorted(unexpected))}")
            usage = result.get("usage") or {}
            return CompletionResult(content=result["result"], finish_reason=result.get("stop_reason") or "stop",
                usage=UsageInfo(
                    prompt_tokens=sum(usage.get(key, 0) for key in (
                        "input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"
                    )),
                    completion_tokens=usage.get("output_tokens", 0),
                    cost_usd=result.get("total_cost_usd") or 0.0,
                ))
        result = result["result"]
        if result.get("status") != "SUCCESS":
            raise HarnessError(f"AGY did not complete the benchmark turn: {result.get('status')}")
        allowed = {f"mcp_benchmark_{TOOL_NAME}"} if tool_mode else set()
        attempted = {
            event["step_update"]["tool_name"] for event in events
            if event.get("step_update", {}).get("tool_name")
        }
        if unexpected := attempted - allowed:
            raise HarnessError(f"Unexpected AGY tool attempts: {', '.join(sorted(unexpected))}")
        usage = result.get("usage") or {}
        return CompletionResult(content=result["response"], finish_reason="stop", usage=UsageInfo(
            prompt_tokens=usage.get("input_tokens", 0), completion_tokens=usage.get("output_tokens", 0),
        ))
