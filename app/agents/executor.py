"""
Executor agent.

Runs a single plan step using the LLM, given the original goal and the
results of previously completed steps as context. This is what gives the
system its "memory" within a run: each step sees what came before it.

The executor can call tools (calculator, current_datetime, word_count) via
an agentic tool-use loop, so steps that need exact arithmetic or date math
get correct answers instead of LLM-guessed ones. It can also receive
feedback from a prior failed attempt (e.g. from the critic agent) and use
that to improve the retry.
"""

from app.config import settings
from app.llm import LLMUsage, call_llm, run_tool_agent
from app.tools import TOOL_DEFINITIONS, dispatch_tool

EXECUTOR_SYSTEM_PROMPT = """You are an execution agent inside an autonomous task system.
You are given the overall goal, the results of previously completed steps,
and the specific step you must now carry out.

Carry out ONLY the current step. Use the prior step results as context if
relevant. Respond with a clear, concise result for this step alone, written
in plain text. Do not restate the entire plan, and do not add unrelated
commentary.

You have access to tools (calculator, current_datetime, word_count). Use
them whenever the step requires exact arithmetic, date/time awareness, or
verifying a length constraint -- do not compute these yourself by hand.
"""


def execute_step(
    goal: str,
    step_description: str,
    previous_results: list[str],
    feedback: str | None = None,
    usage: LLMUsage | None = None,
) -> str:
    context_block = (
        "\n".join(previous_results) if previous_results else "(no previous steps completed yet)"
    )

    feedback_block = ""
    if feedback:
        feedback_block = (
            f"\n\nNOTE: A previous attempt at this step was reviewed and found lacking. "
            f"Reviewer feedback to address this time:\n{feedback}\n"
        )

    user_prompt = (
        f"Overall goal: {goal}\n\n"
        f"Previously completed steps:\n{context_block}\n\n"
        f"Current step to execute: {step_description}"
        f"{feedback_block}\n\n"
        "Provide the result of completing this step."
    )

    if settings.enable_tools:
        result = run_tool_agent(
            system_prompt=EXECUTOR_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            tools=TOOL_DEFINITIONS,
            dispatch=dispatch_tool,
            usage=usage,
        )
        return result.final_text

    return call_llm(system_prompt=EXECUTOR_SYSTEM_PROMPT, user_prompt=user_prompt, usage=usage)
