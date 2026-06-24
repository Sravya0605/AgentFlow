"""
Planner agent.

Takes a high level goal and decomposes it into an ordered list of concrete,
executable steps. The planner asks the LLM to respond with strict JSON so
the output can be parsed reliably.
"""

import json
import re

from app.config import settings
from app.llm import LLMUsage, call_llm
from app.models import PlanStep, StepStatus

PLANNER_SYSTEM_PROMPT = """You are a planning agent inside an autonomous task execution system.
Given a user's goal, break it down into a short, ordered list of concrete steps
that an executor agent can carry out one at a time using only text reasoning
and general knowledge (no external tools or internet access).

Rules:
- Produce between 2 and {max_steps} steps.
- Each step must be a single, concrete, actionable instruction.
- Steps must be ordered logically, each one building on the previous results.
- Respond with ONLY valid JSON, no markdown fences, no commentary.
- The JSON must be a list of strings, e.g. ["step one", "step two", "step three"]
"""


def _extract_json_array(text: str) -> list[str]:
    """Best-effort extraction of a JSON array of strings from LLM output."""
    text = text.strip()
    # Strip markdown code fences if the model added them anyway.
    text = re.sub(r"^```(?:json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()

    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return [str(item).strip() for item in parsed if str(item).strip()]
    except json.JSONDecodeError:
        pass

    # Fallback: find the first [...] block in the text.
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, list):
                return [str(item).strip() for item in parsed if str(item).strip()]
        except json.JSONDecodeError:
            pass

    # Last resort: split into non-empty lines.
    lines = [line.strip("-* ").strip() for line in text.splitlines() if line.strip()]
    return lines


def create_plan(goal: str, max_steps: int | None = None, usage: LLMUsage | None = None) -> list[PlanStep]:
    limit = max_steps or settings.max_plan_steps
    system_prompt = PLANNER_SYSTEM_PROMPT.format(max_steps=limit)
    user_prompt = f"Goal: {goal}"

    raw_output = call_llm(system_prompt=system_prompt, user_prompt=user_prompt, usage=usage)
    step_descriptions = _extract_json_array(raw_output)

    if not step_descriptions:
        step_descriptions = [goal]

    step_descriptions = step_descriptions[:limit]

    return [
        PlanStep(index=i, description=description, status=StepStatus.PENDING)
        for i, description in enumerate(step_descriptions)
    ]
