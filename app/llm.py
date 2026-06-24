"""
Thin wrapper around the Anthropic API.

Keeping this in one place means every agent (planner, executor, critic,
summarizer) calls the LLM the same way, with the same error handling and
retry behavior, and the model can be swapped centrally via config.

This module provides two entry points:

- call_llm: single-turn text-in/text-out call (planner, critic, summarizer).
- run_tool_agent: a small agentic loop that lets a caller hand the model a
  set of tools and a dispatcher function; the loop keeps calling the model
  and feeding back tool results until the model stops requesting tools or
  a max-iteration safety limit is hit. Used by the executor agent so it can
  use a calculator, look up the date, etc. instead of guessing.
"""

import logging
import random
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import anthropic
from anthropic import Anthropic

from app.config import settings

logger = logging.getLogger("agentflow.llm")

_client: Anthropic | None = None

# Errors worth retrying: rate limits, transient server-side issues, overload.
_RETRYABLE_EXCEPTIONS = (
    anthropic.RateLimitError,
    anthropic.APIConnectionError,
    anthropic.APITimeoutError,
    anthropic.InternalServerError,
)


def get_client() -> Anthropic:
    global _client
    if _client is None:
        _client = Anthropic(api_key=settings.anthropic_api_key)
    return _client


@dataclass
class LLMUsage:
    input_tokens: int = 0
    output_tokens: int = 0

    def add(self, usage: Any) -> None:
        self.input_tokens += getattr(usage, "input_tokens", 0) or 0
        self.output_tokens += getattr(usage, "output_tokens", 0) or 0

    def as_dict(self) -> dict[str, int]:
        return {"input_tokens": self.input_tokens, "output_tokens": self.output_tokens}


def _retrying_create(**kwargs) -> Any:
    """Call client.messages.create with exponential backoff + jitter on
    retryable errors. Non-retryable errors are raised immediately."""
    client = get_client()
    last_exc: Exception | None = None

    for attempt in range(settings.llm_max_retries + 1):
        try:
            return client.messages.create(**kwargs)
        except _RETRYABLE_EXCEPTIONS as exc:
            last_exc = exc
            if attempt == settings.llm_max_retries:
                break
            delay = settings.llm_retry_base_delay * (2 ** attempt) + random.uniform(0, 0.5)
            logger.warning(
                "LLM call failed (attempt %d/%d): %s. Retrying in %.1fs",
                attempt + 1,
                settings.llm_max_retries + 1,
                exc,
                delay,
            )
            time.sleep(delay)
        except Exception as exc:  # noqa: BLE001 - non-retryable, fail fast
            raise RuntimeError(f"LLM call failed: {exc}") from exc

    raise RuntimeError(f"LLM call failed after {settings.llm_max_retries + 1} attempts: {last_exc}")


def call_llm(
    system_prompt: str,
    user_prompt: str,
    max_tokens: int | None = None,
    usage: LLMUsage | None = None,
) -> str:
    """
    Send a single-turn request to the LLM and return the plain text response.
    Raises RuntimeError if the call fails (after retries), so callers can mark
    steps as failed instead of crashing the whole run.
    """
    response = _retrying_create(
        model=settings.llm_model,
        max_tokens=max_tokens or settings.llm_max_tokens,
        system=system_prompt,
        messages=[{"role": "user", "content": user_prompt}],
    )

    if usage is not None:
        usage.add(response.usage)

    text_parts = [block.text for block in response.content if block.type == "text"]
    return "\n".join(text_parts).strip()


@dataclass
class ToolAgentResult:
    final_text: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


def run_tool_agent(
    system_prompt: str,
    user_prompt: str,
    tools: list[dict[str, Any]],
    dispatch: Callable[[str, dict[str, Any]], str],
    max_tokens: int | None = None,
    max_iterations: int | None = None,
    usage: LLMUsage | None = None,
) -> ToolAgentResult:
    """
    Run a small agent loop: send the prompt with tool definitions, and for
    every tool_use block the model returns, call `dispatch(tool_name, input)`
    to get a string result, feed it back as a tool_result, and let the model
    continue. Stops when the model produces a turn with no tool_use blocks,
    or after max_iterations as a safety valve.
    """
    limit = max_iterations or settings.max_tool_iterations
    messages: list[dict[str, Any]] = [{"role": "user", "content": user_prompt}]
    tool_calls_log: list[dict[str, Any]] = []

    for _ in range(limit):
        response = _retrying_create(
            model=settings.llm_model,
            max_tokens=max_tokens or settings.llm_max_tokens,
            system=system_prompt,
            messages=messages,
            tools=tools,
        )

        if usage is not None:
            usage.add(response.usage)

        messages.append({"role": "assistant", "content": response.content})

        tool_use_blocks = [block for block in response.content if block.type == "tool_use"]

        if not tool_use_blocks:
            text_parts = [block.text for block in response.content if block.type == "text"]
            return ToolAgentResult(final_text="\n".join(text_parts).strip(), tool_calls=tool_calls_log)

        tool_result_content = []
        for block in tool_use_blocks:
            try:
                result_text = dispatch(block.name, block.input)
            except Exception as exc:  # noqa: BLE001 - feed the error back to the model
                result_text = f"Tool error: {exc}"

            tool_calls_log.append({"name": block.name, "input": block.input, "result": result_text})
            tool_result_content.append(
                {
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": result_text,
                }
            )

        messages.append({"role": "user", "content": tool_result_content})

    # Hit the iteration cap without a final text-only turn; surface whatever
    # text we have plus a note, rather than silently returning nothing.
    text_parts = [block.text for block in response.content if block.type == "text"]
    fallback = "\n".join(text_parts).strip() or "(stopped after reaching the tool-call iteration limit)"
    return ToolAgentResult(final_text=fallback, tool_calls=tool_calls_log)
