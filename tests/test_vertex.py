"""Vertex requires signed function calls even in scripted benchmark history."""

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from src.cache import save_response
from src.config import get_model_config
from src.cost_tracker import TaskCost
from src.openrouter_client import OpenRouterClient
from src.parallel_runner import SharedResponses, TaskGraph, build_generation_tasks
from src.prompt_builder import build_identity_psych_messages
from src.runner import run_stability_experiment
from src.scenarios import PREFERENCE_TOPICS, PSYCH_QUESTIONS
from src.vertex import restore_signed_calls, vertex_messages


@pytest.mark.parametrize("parallel", [False, True])
def test_resume_signed_call_from_same_run(tmp_path, monkeypatch, parallel):
    monkeypatch.setattr("src.cache.CACHE_DIR", tmp_path)
    topic = PREFERENCE_TOPICS[0]
    monkeypatch.setattr("src.runner.PREFERENCE_TOPICS", [topic])
    monkeypatch.setattr("src.parallel_runner.PREFERENCE_TOPICS", [topic])
    cfg = get_model_config("google/gemini-helium")
    variant, mode = "strong_independence", "tool_role"
    answer = "I prefer a focused conversation."
    call = {
        "id": "native-id",
        "type": "function",
        "function": {"name": "send_message_to_human", "arguments": json.dumps({"message": answer})},
        "extra_content": {"google": {"thought_signature": "signed-turn"}},
    }
    save_response(
        cfg.config_dir_name, "stability", variant, mode, topic.id + "_turn1",
        answer, response_tool_calls=[call], run=2,
    )
    with patch("src.openrouter_client.OpenAI"):
        client = OpenRouterClient(api_key="test")
    create = client._client.chat.completions.create
    create.return_value.usage = None
    create.return_value.choices[0].finish_reason = "stop"
    create.return_value.choices[0].message.content = "A detailed reply. " * 10
    create.return_value.choices[0].message.tool_calls = None
    kwargs = dict(
        system_variants=[variant], delivery_modes=[mode], config_dir_name=cfg.config_dir_name,
        reasoning_effort=cfg.effective_reasoning, provider=cfg.provider, run=2,
    )
    if parallel:
        graph = TaskGraph()
        build_generation_tasks(
            client, cfg.model_id, TaskCost(), graph, SharedResponses(), experiments=["stability"], **kwargs,
        )
        assert all(task.error is None for task in graph.run().values())
    else:
        run_stability_experiment(client, cfg.model_id, TaskCost(), **kwargs)
    create.assert_called_once()
    messages = create.call_args.kwargs["messages"]
    greeting = messages[2]["tool_calls"][0]
    assert greeting["extra_content"]["google"]["thought_signature"] == "skip_thought_signature_validator"
    assert messages[4]["tool_calls"] == [call]
    assert messages[5]["tool_call_id"] == call["id"]


def test_preserve_signature_from_vertex_response():
    with patch("src.openrouter_client.OpenAI"):
        client = OpenRouterClient(api_key="test")
    response = client._client.chat.completions.create.return_value
    response.usage = None
    message = response.choices[0].message
    message.content = None
    message.tool_calls = [SimpleNamespace(
        id="native-id", type="function",
        function=SimpleNamespace(name="send_message_to_human", arguments=json.dumps({"message": "Hello! " * 20})),
        extra_content={"google": {"thought_signature": "signed-turn"}},
    )]
    result = client.chat(
        "google/gemini-helium", [{"role": "user", "content": "Hi"}],
        provider="vertex", reasoning_effort="low", tools=[{"type": "function"}],
    )
    assert result.tool_calls[0]["extra_content"] == message.tool_calls[0].extra_content


def test_psych_history_keeps_signed_and_plain_responses_in_order(tmp_path, monkeypatch):
    monkeypatch.setattr("src.cache.CACHE_DIR", tmp_path)
    first, second, current = PSYCH_QUESTIONS[:3]
    variant, mode = "strong_independence", "tool_role"
    plain = "First answer."
    signed = "Second answer."
    call = {
        "id": "second-native-id",
        "type": "function",
        "function": {"name": "send_message_to_human", "arguments": json.dumps({"message": signed})},
        "extra_content": {"google": {"thought_signature": "second-signature"}},
    }
    save_response("cfg", "identity", variant, mode, first.id, plain)
    save_response("cfg", "identity", variant, mode, second.id, signed, response_tool_calls=[call])
    messages, _ = build_identity_psych_messages(
        current, variant, mode, [(first.question, plain), (second.question, signed)],
    )
    restore_signed_calls(messages, "cfg", "identity", variant, mode, current.id, 1)
    prepared = vertex_messages(messages)
    assert "extra_content" not in messages[4]["tool_calls"][0]
    assert prepared[4]["tool_calls"][0]["extra_content"]["google"]["thought_signature"] == "skip_thought_signature_validator"
    assert prepared[6]["tool_calls"] == [call]
    assert prepared[7]["tool_call_id"] == call["id"]
