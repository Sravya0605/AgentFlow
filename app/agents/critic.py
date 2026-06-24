"""
Critic agent.

Reviews a single completed step's result against the step's intent and the
overall goal, and decides whether it's good enough to keep or should be
retried. This turns the pipeline from "trust the first LLM output blindly"
into a lightweight self-correction loop, which is one of the biggest
reliability wins for agentic systems.

The critic responds with strict JSON: {"score": 0-10, "feedback": "..."}.
A score below settings.critic_min_score triggers a retry of the step, with
the feedback fed back into the executor as guidance.
"""

import json
import re

from app.config import settings
from app.llm import LLMUsage, call_llm

CRITIC_SYSTEM_PROMPT = """You are a quality-control agent inside an autonomous task system.
You review the result of ONE step against what that step was supposed to
accomplish and the overall goal. Be reasonably strict but fair: a step that
is genuinely incomplete, off-topic, vague, or factually wrong should score
low. A step that adequately accomplishes its purpose should score high even
if it isn't perfectly polished.

Respond with ONLY valid JSON, no markdown fences, no commentary, in exactly
this shape:
{"score": <integer 0-10>, "feedback": "<one or two sentences, only needed if score is low>"}
"""


def _parse_critic_response(text: str) -> tuple[int, str]:
    text = text.strip()
    text = re.sub(r"^```(?:json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()

    try:
        parsed = json.loads(text)
        score = int(parsed.get("score", 10))
        feedback = str(parsed.get("feedback", "")).strip()
        return max(0, min(10, score)), feedback
    except (json.JSONDecodeError, TypeError, ValueError):
        # If the critic's output can't be parsed, fail open (don't block the
        # run on a formatting hiccup) by treating it as a passing score.
        return 10, ""


def review_step(
    goal: str,
    step_description: str,
    step_result: str,
    usage: LLMUsage | None = None,
) -> tuple[bool, str]:
    """Returns (passed, feedback). passed is False if the step should be retried."""
    user_prompt = (
        f"Overall goal: {goal}\n\n"
        f"Step that was attempted: {step_description}\n\n"
        f"Result produced for this step:\n{step_result}\n\n"
        "Evaluate this result."
    )

    raw = call_llm(system_prompt=CRITIC_SYSTEM_PROMPT, user_prompt=user_prompt, usage=usage)
    score, feedback = _parse_critic_response(raw)
    passed = score >= settings.critic_min_score
    return passed, feedback
