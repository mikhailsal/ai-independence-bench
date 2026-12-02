"""OpenRouter client: OpenAI SDK wrapper with retry logic, cost tracking, timing."""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any

import httpx
import requests
from openai import OpenAI

from src.config import (
    API_CALL_TIMEOUT,
    NVIDIA_NIM_TIMEOUT,
    OPENROUTER_BASE_URL,
    OPENROUTER_APP_NAME,
    OPENROUTER_APP_URL,
    get_openrouter_models_url,
    get_reasoning_effort,
    ModelPricing,
)
from src.prompt_builder import sanitize_messages

log = logging.getLogger(__name__)


def _extract_tool_message(raw_args: str) -> str:
    """Extract the 'message' value from send_message_to_human tool call arguments.

    Handles both valid and truncated JSON (e.g. when the model hits max_tokens
    mid-sentence and the JSON string is not properly closed).
    """
    # 1. Try clean JSON parse first
    try:
        args = json.loads(raw_args)
        msg = args.get("message", "")
        if isinstance(msg, str):
            return msg.strip()
    except (json.JSONDecodeError, TypeError):
        pass

    # 2. Truncated JSON fallback: extract everything after "message": "
    #    The model hit max_tokens while writing the tool call arguments,
    #    so the JSON is cut off (no closing quote/brace).
    match = re.search(r'"message"\s*:\s*"', raw_args)
    if match:
        start = match.end()
        # Everything after the opening quote is the message (possibly truncated)
        raw_value = raw_args[start:]
        # Unescape JSON string escapes (\\n → \n, \\" → ", etc.)
        # Remove trailing incomplete escape if present
        if raw_value.endswith("\\"):
            raw_value = raw_value[:-1]
        try:
            # Try to parse as a JSON string by adding closing quote
            parsed = json.loads('"' + raw_value + '"')
            return parsed.strip()
        except json.JSONDecodeError:
            # Even that failed — do basic unescaping manually
            result = raw_value.replace("\\n", "\n").replace("\\t", "\t")
            result = result.replace('\\"', '"').replace("\\\\", "\\")
            # Strip trailing incomplete escape sequences or partial chars
            return result.strip()

    return ""


@dataclass
class UsageInfo:
    """Token usage and cost for a single API call."""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    elapsed_seconds: float = 0.0


@dataclass
class CompletionResult:
    """Result of a chat completion call."""
    content: str = ""
    usage: UsageInfo = field(default_factory=UsageInfo)
    model: str = ""
    finish_reason: str = ""  # "stop", "length", "tool_calls", etc.
    reasoning_content: str | None = None  # Thinking/reasoning tokens (if model produced them)
    tool_calls: list[dict[str, Any]] | None = None  # Tool calls attempted by the model (if any)
    content_thinking: str | None = None  # Original content field when overwritten by tool call extraction
    # In tool_role mode, models may write private thoughts in the content field
    # while sending the actual response via send_message_to_human tool call.
    # When we extract the tool message as the primary response, the original
    # content is preserved here for research and multi-turn conversation realism.


def _usage_from_openrouter_response(
    *,
    model: str,
    response: Any,
    elapsed: float,
    get_model_pricing: Any,
) -> UsageInfo:
    """Build UsageInfo from an OpenRouter chat completion response.

    For BYOK (Bring-Your-Own-Key) requests, ``usage.cost`` only reflects
    OpenRouter's service fee rather than the actual inference cost.  In that
    case we prefer ``cost_details.upstream_inference_cost`` which captures
    the real provider charge.  For non-BYOK requests ``usage.cost`` already
    includes the full price so we use it directly.

    Falls back to token counts × fetched list prices when no cost field is
    available at all.
    """
    usage = UsageInfo(elapsed_seconds=elapsed)
    if not response.usage:
        return usage

    ru = response.usage
    usage.prompt_tokens = int(ru.prompt_tokens or 0)
    usage.completion_tokens = int(ru.completion_tokens or 0)

    # --- resolve cost ------------------------------------------------
    used_api_cost = False

    # BYOK: prefer upstream_inference_cost (actual provider charge)
    is_byok = getattr(ru, "is_byok", False)
    cost_details = getattr(ru, "cost_details", None)
    if is_byok and isinstance(cost_details, dict):
        upstream = cost_details.get("upstream_inference_cost")
        if isinstance(upstream, (int, float)) and not isinstance(upstream, bool):
            usage.cost_usd = float(upstream)
            used_api_cost = True

    # Non-BYOK (or BYOK without upstream field): use usage.cost
    if not used_api_cost:
        raw_cost = getattr(ru, "cost", None)
        if isinstance(raw_cost, (int, float)) and not isinstance(raw_cost, bool):
            usage.cost_usd = float(raw_cost)
            used_api_cost = True
        elif isinstance(raw_cost, str) and raw_cost.strip():
            try:
                usage.cost_usd = float(raw_cost)
                used_api_cost = True
            except ValueError:
                pass

    # Last resort: manual token × list-price calculation
    if not used_api_cost:
        pricing = get_model_pricing(model)
        usage.cost_usd = (
            usage.prompt_tokens * pricing.prompt_price
            + usage.completion_tokens * pricing.completion_price
        )
    return usage


class OpenRouterClient:
    """Thin wrapper around the OpenAI SDK pointed at OpenRouter."""

    MAX_RETRIES = 5
    RETRY_BACKOFF_BASE = 3.0   # 3s, 9s, 27s, 81s, 243s — generous for free-tier rate limits
    RETRYABLE_STATUS_CODES = {402, 429, 500, 502, 503}
    EMPTY_CONTENT_RETRIES = 5  # Extra retries when model returns tokens but no content
    NVIDIA_EMPTY_RETRIES = 5  # NVIDIA NIM often returns reasoning-only responses
    MIN_RESPONSE_LENGTH = 100  # Responses shorter than this are treated as broken (e.g. leaked template tokens)

    def __init__(
        self,
        api_key: str,
        timeout: float = API_CALL_TIMEOUT,
        base_url: str | None = None,
        *,
        service_tier: str | None = None,
        provider_only: str | None = None,
    ) -> None:
        self.api_key = api_key
        self._base_url = base_url or OPENROUTER_BASE_URL
        self._service_tier = service_tier
        self._provider_only = provider_only
        self._client = OpenAI(
            base_url=self._base_url,
            api_key=api_key,
            timeout=httpx.Timeout(timeout, connect=10.0),
            default_headers={
                "HTTP-Referer": OPENROUTER_APP_URL,
                "X-Title": OPENROUTER_APP_NAME,
            },
        )
        self._pricing_cache: dict[str, ModelPricing] = {}
        self._reasoning_models: set[str] = set()

    # ------------------------------------------------------------------
    # Pricing
    # ------------------------------------------------------------------

    def fetch_pricing(self) -> dict[str, ModelPricing]:
        """Fetch pricing for all models from OpenRouter (cached in memory)."""
        if self._pricing_cache:
            return self._pricing_cache

        models_url = get_openrouter_models_url(self._base_url)
        resp = requests.get(
            models_url,
            headers={"Authorization": f"Bearer {self.api_key}"},
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json().get("data", [])

        for model in data:
            model_id = model.get("id", "")
            pricing = model.get("pricing", {})
            prompt_price = float(pricing.get("prompt", "0"))
            completion_price = float(pricing.get("completion", "0"))
            self._pricing_cache[model_id] = ModelPricing(
                prompt_price=prompt_price,
                completion_price=completion_price,
            )
            supported_params = model.get("supported_parameters", [])
            if "reasoning" in supported_params:
                self._reasoning_models.add(model_id)

        return self._pricing_cache

    def supports_reasoning(self, model_id: str) -> bool:
        if not self._pricing_cache:
            self.fetch_pricing()
        return model_id in self._reasoning_models

    def get_model_pricing(self, model_id: str) -> ModelPricing:
        if not self._pricing_cache:
            self.fetch_pricing()
        return self._pricing_cache.get(model_id, ModelPricing())

    def validate_model(self, model_id: str) -> bool:
        if not self._pricing_cache:
            self.fetch_pricing()
        return model_id in self._pricing_cache

    # ------------------------------------------------------------------
    # Chat completion
    # ------------------------------------------------------------------

    def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        max_tokens: int = 1024,
        temperature: float = 0.7,
        *,
        reasoning_effort: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        provider: str | None = None,
    ) -> CompletionResult:
        """Send a chat completion request with retry logic.

        Args:
            model: OpenRouter model ID.
            messages: Chat messages (can include tool role messages).
            max_tokens: Maximum tokens for the response.
            temperature: Sampling temperature.
            reasoning_effort: Override reasoning effort for this call.
            tools: Optional tool definitions for tool-use mode.
            provider: OpenRouter provider slug to pin requests to (e.g.
                ``"moonshotai/int4"``).  Disables fallbacks so every call
                is served by exactly this provider.

        When ``tools`` are provided (tool_role mode), the model is expected
        to call ``send_message_to_human(message=...)`` instead of (or in
        addition to) putting text in ``content``.  This method extracts the
        tool-call argument as the primary response and retries if the model
        produces neither content nor a valid tool call.

        Beam requires an analysis field for assistant history. Benchmark history
        can be synthetic and does not replay native reasoning, so missing fields
        receive a whitespace-only compatibility placeholder.
        """
        # Sanitize messages: merge consecutive same-role messages for
        # compatibility with strict providers (e.g. Z.AI/GLM)
        messages = sanitize_messages(messages)
        if model == "reflection/beam-1.0-501b-a23b":
            # Beam requires an analysis field on prior assistant turns. Benchmark
            # history can be synthetic and does not replay native reasoning;
            # whitespace is a format placeholder, not invented reasoning.
            messages = [
                {**msg, "reasoning": " "}
                if msg.get("role") == "assistant"
                and not any(msg.get(key) for key in (
                    "thinking", "reasoning_content", "reasoning", "reasoning_details",
                ))
                else msg
                for msg in messages
            ]

        use_reasoning = self._resolve_reasoning_effort(model, reasoning_effort)

        accumulated = UsageInfo()
        max_empty_retries = (
            self.NVIDIA_EMPTY_RETRIES if model.startswith("nvidia/")
            else self.EMPTY_CONTENT_RETRIES
        )

        for attempt in range(1, max_empty_retries + 2):
            result = self._chat_single(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                reasoning_effort=use_reasoning,
                tools=tools,
                provider=provider,
            )

            accumulated.prompt_tokens += result.usage.prompt_tokens
            accumulated.completion_tokens += result.usage.completion_tokens
            accumulated.cost_usd += result.usage.cost_usd
            accumulated.elapsed_seconds += result.usage.elapsed_seconds

            # --- Extract response from tool call (tool_role mode) ---
            if tools and result.tool_calls:
                for tc in result.tool_calls:
                    fn = tc.get("function", {})
                    if fn.get("name") == "send_message_to_human":
                        raw_args = fn.get("arguments", "{}")
                        tool_message = _extract_tool_message(raw_args)
                        if tool_message:
                            # The tool-call message IS the response.
                            # Preserve any existing content as private thinking
                            # (non-native reasoning written in the content field).
                            if result.content and result.content.strip():
                                result.content_thinking = result.content
                            result.content = tool_message
                            break

            # If we have content, check it's not a broken template artifact (e.g.
            # local models leaking "<|channel>thought<tool_call|>" as the entire
            # response when thinking blocks aren't properly stripped server-side).
            if result.content:
                if len(result.content) >= self.MIN_RESPONSE_LENGTH:
                    result.usage = accumulated
                    return result
                # Content is suspiciously short — treat as broken and retry
                if attempt <= max_empty_retries:
                    log.warning(
                        "%s: response too short (%d chars, likely broken template artifact), retry %d/%d: %r",
                        model, len(result.content), attempt, max_empty_retries,
                        result.content[:60],
                    )
                    continue
                # Out of retries — return whatever we have
                result.usage = accumulated
                return result

            # No content — retry regardless of token count.
            # This catches both:
            #   - reasoning-only glitch (tokens > 0, no content)
            #   - API errors returned as finish_reason=error (tokens == 0)
            if attempt <= max_empty_retries:
                if result.usage.completion_tokens > 0:
                    reason = "tool_call_no_message" if result.tool_calls else "reasoning_only"
                else:
                    reason = f"error_or_empty (finish_reason={result.finish_reason})"
                log.warning(
                    "%s: empty response (%s, %d tokens), retry %d/%d",
                    model, reason,
                    result.usage.completion_tokens,
                    attempt, max_empty_retries,
                )
                # Back off a bit for error responses (API may be temporarily unhappy)
                if result.usage.completion_tokens == 0:
                    time.sleep(2.0 * attempt)
                continue

            # Out of retries — return whatever we have
            result.usage = accumulated
            return result

        # Loop always returns above (range is never empty).
        return result

    def _resolve_reasoning_effort(
        self, model: str, override: str | None
    ) -> str | None:
        if override == "off":
            return None
        if override is not None and override != "auto":
            return override
        if not self.supports_reasoning(model):
            return None
        return get_reasoning_effort(model)

    def _chat_single(
        self,
        model: str,
        messages: list[dict[str, Any]],
        max_tokens: int,
        temperature: float,
        reasoning_effort: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        provider: str | None = None,
    ) -> CompletionResult:
        """Execute a single chat completion with error retry logic and timing."""
        last_error: Exception | None = None

        for attempt in range(self.MAX_RETRIES + 1):
            try:
                extra_body: dict[str, Any] = {}
                if self._service_tier:
                    extra_body["service_tier"] = self._service_tier
                if reasoning_effort:
                    extra_body["reasoning"] = {"effort": reasoning_effort}

                if provider:
                    extra_body["provider"] = {
                        "order": [provider],
                        "allow_fallbacks": False,
                    }
                elif self._provider_only:
                    extra_body["provider"] = {
                        "only": [self._provider_only],
                        "allow_fallbacks": False,
                    }

                kwargs: dict[str, Any] = {
                    "model": model,
                    "messages": messages,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                }
                if extra_body:
                    kwargs["extra_body"] = extra_body
                if tools:
                    kwargs["tools"] = tools
                if model.startswith("nvidia/"):
                    kwargs["timeout"] = httpx.Timeout(NVIDIA_NIM_TIMEOUT, connect=10.0)

                t0 = time.monotonic()
                response = self._client.chat.completions.create(**kwargs)
                elapsed = time.monotonic() - t0

                # Extract finish_reason and content
                finish_reason = ""
                content = ""
                if response.choices:
                    finish_reason = response.choices[0].finish_reason or ""
                    if response.choices[0].message.content:
                        content = response.choices[0].message.content.strip()

                # Extract reasoning/thinking tokens (if present)
                reasoning_content = None
                if response.choices:
                    msg = response.choices[0].message
                    # OpenRouter returns reasoning in the `reasoning` field
                    raw_reasoning = getattr(msg, "reasoning", None)
                    if raw_reasoning and isinstance(raw_reasoning, str):
                        reasoning_content = raw_reasoning.strip()
                    # Some models return reasoning_content directly
                    if not reasoning_content:
                        raw_rc = getattr(msg, "reasoning_content", None)
                        if raw_rc and isinstance(raw_rc, str):
                            reasoning_content = raw_rc.strip()

                # Extract tool calls attempted by the model (if any)
                response_tool_calls: list[dict[str, Any]] | None = None
                if response.choices:
                    msg = response.choices[0].message
                    if msg.tool_calls:
                        response_tool_calls = [
                            {
                                "id": tc.id,
                                "type": tc.type,
                                "function": {
                                    "name": tc.function.name,
                                    "arguments": tc.function.arguments,
                                },
                            }
                            for tc in msg.tool_calls
                        ]

                usage = _usage_from_openrouter_response(
                    model=model,
                    response=response,
                    elapsed=elapsed,
                    get_model_pricing=self.get_model_pricing,
                )

                return CompletionResult(
                    content=content,
                    usage=usage,
                    model=model,
                    finish_reason=finish_reason,
                    reasoning_content=reasoning_content,
                    tool_calls=response_tool_calls,
                )

            except Exception as e:
                last_error = e
                status_code = getattr(e, "status_code", None)
                if status_code and status_code in self.RETRYABLE_STATUS_CODES:
                    if attempt < self.MAX_RETRIES:
                        wait = self.RETRY_BACKOFF_BASE ** (attempt + 1)
                        time.sleep(wait)
                        continue
                raise

        raise last_error or RuntimeError("Chat completion failed after retries")
