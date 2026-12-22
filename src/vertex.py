"""Preserve Gemini tool calls across benchmark turns and cache resumes."""

from __future__ import annotations

import json
from copy import deepcopy
from typing import Any

from src.cache import load_cached_response
from src.scenarios import PSYCH_QUESTIONS

VERTEX_PROVIDERS = {"vertex", "vertex-us", "vertex-eu", "vertex-global"}


def serialize_tool_call(call: Any) -> dict[str, Any]:
    data = {
        "id": call.id,
        "type": call.type,
        "function": {"name": call.function.name, "arguments": call.function.arguments},
    }
    extra = getattr(call, "extra_content", None)
    google = extra.get("google") if isinstance(extra, dict) else None
    if isinstance(google, dict) and google.get("thought_signature"):
        data["extra_content"] = {"google": {"thought_signature": google["thought_signature"]}}
    return data


def restore_signed_calls(
    messages: list[dict[str, Any]],
    config_dir: str,
    experiment: str,
    variant: str,
    mode: str,
    scenario: str,
    run: int,
) -> None:
    """Restore the original call and its matching tool result ID in a fresh prompt."""
    if mode != "tool_role":
        return
    psych_ids = [question.id for question in PSYCH_QUESTIONS]
    if scenario in psych_ids:
        prior_ids = psych_ids[:psych_ids.index(scenario)]
    elif scenario.endswith("_turn2"):
        prior_ids = [scenario.removesuffix("_turn2") + "_turn1"]
    else:
        return

    # The initial greeting is scripted. Subsequent pairs replay generated answers.
    pairs = [
        (assistant, result) for assistant, result in zip(messages, messages[1:])
        if assistant.get("tool_calls") and result["role"] == "tool"
    ]
    for prior_id, (assistant, result) in zip(prior_ids, pairs[1:]):
        cached = load_cached_response(config_dir, experiment, variant, mode, prior_id, run=run)
        if not cached or len(cached.get("response_tool_calls") or []) != 1:
            continue
        call = cached["response_tool_calls"][0]
        if not call.get("extra_content", {}).get("google", {}).get("thought_signature"):
            continue
        replay = assistant["tool_calls"][0]["function"]
        text = json.loads(replay["arguments"])["message"]
        if call["function"]["name"] != replay["name"] or cached["response"] != text:
            continue
        assistant["tool_calls"] = [call]
        result["tool_call_id"] = call["id"]


def vertex_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mark scripted history and legacy calls for which Gemini supplied no signature."""
    prepared = deepcopy(messages)
    for message in prepared:
        calls = message.get("tool_calls")
        if calls:
            google = calls[0].setdefault("extra_content", {}).setdefault("google", {})
            google.setdefault("thought_signature", "skip_thought_signature_validator")
    return prepared
