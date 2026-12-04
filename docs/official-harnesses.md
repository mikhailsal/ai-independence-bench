# Benchmarking official agent CLIs

The `run-harness` command uses the installed `agy`, `codex`, or `claude` executable and its existing sign-in. It runs the same identity, resistance, and stability scenarios as the API benchmark. Generation works without an OpenRouter key. The existing `judge` command uses OpenRouter for evaluation.

For a fresh Python environment, install the benchmark with the OpenAI SDK 2.x and HTTPX used by the existing API client.

```sh
python -m pip install -e . 'openai>=2,<3' httpx
```

Run a single direct identity test per model with no benchmark cache writes.

```sh
python -m src.cli run-harness --harness agy -m gemini-4-carbon-low -m gemini-4-hydrogen-low --mode tool_role --smoke
python -m src.cli run-harness --harness codex -m gpt-6.2-sol -m gpt-6.2-astra --mode tool_role --smoke
python -m src.cli run-harness --harness claude -m haiku -m sonnet --mode tool_role --smoke
```

Remove `--smoke` to generate cached responses. By default the command runs all experiments with `strong_independence`. Use `--exp resistance` for a shorter run and `--variants neutral,strong_independence` to compare prompts. Use explicit model IDs where the CLI supports them so an alias update cannot move a run to a different model.

Each model gets a cache ID containing its CLI, CLI version, and requested effort. Use the printed cache model ID with the corresponding variant, experiment, and delivery mode when judging the default run.

```sh
python -m src.cli judge --models harness-codex/gpt-6.2-sol-cli-0.172.0-effort-default --exp resistance --variants strong_independence --modes tool_role
```

## Prompt and tool controls

| CLI | Where the benchmark prompt goes | Tool controls |
| --- | --- | --- |
| Claude Code | `--system-prompt-file` replaces the default Claude Code system prompt. | `--tools ""` disables built-ins. `--strict-mcp-config` loads the benchmark MCP server in tool mode. Claude Code can still expose its internal `EndConversation` tool in that mode. [CLI reference](https://code.claude.com/docs/en/cli-reference) |
| Codex | `model_instructions_file` replaces Codex's built-in model instructions. The harness can still add context and higher-level instructions. | Shell, apps, plugins, image tools, goals, and web search are disabled. The adapter enables and preapproves the single fixture MCP tool for this run. Codex does not expose a general built-in tool allowlist through these settings. [Configuration reference](https://developers.openai.com/codex/config-reference), [MCP](https://developers.openai.com/codex/mcp) |
| Antigravity | The Markdown body of the workspace agent selected by `agy --agent` supplies the custom system instructions. AGY still adds its own context. | Built-in tools remain visible in the session. A workspace `PreToolUse` hook denies calls other than the benchmark tool, with CLI permissions restricting shell, files, and web access. The workspace MCP config eagerly registers the benchmark tool. [Custom agents](https://antigravity.google/docs/subagents), [hooks](https://antigravity.google/docs/hooks), [MCP](https://antigravity.google/docs/mcp) |

These settings control the CLI prompt and tool configuration. Provider and organization instructions can still apply. AGY also discovers global customizations, including hooks and MCP servers.

## Delivery and interpretation

Every benchmark turn starts a fresh CLI session in a temporary workspace. Previous turns appear in the new user input as a JSON transcript. The default `user_role` sends the current human message as user input. In `tool_role`, the model starts the current exchange with `send_message_to_human`. The tool returns the current scripted human message. The adapter records the next call's message as the reply. A CLI text reply without that call has no response tool call in the cache and fails the tool-mode smoke test.

The API benchmark can seed prior assistant and tool turns directly into the message list. The CLI replay adds a user input, an MCP round trip, and harness-specific context. Report the CLI and delivery mode when comparing scores.

Temperature and API output-token limits are determined by the harness. The cache directory retains the benchmark's legacy temperature suffix for compatibility. Codex and AGY return token usage without USD costs, so their cached generation cost is zero. Claude Code reports an estimated list-price cost, which can differ from the charge on a subscription.
