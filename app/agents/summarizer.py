"""
Summarizer agent.

Takes the original goal plus all completed step results and produces a
single, coherent final answer for the user.
"""

from app.llm import LLMUsage, call_llm

SUMMARIZER_SYSTEM_PROMPT = """You are a summarization agent inside an autonomous task system.
You are given the original goal and the results of every step that was
executed to accomplish it. Produce a single, clear, well-organized final
answer that directly addresses the original goal, synthesizing the step
results rather than just listing them.
"""


def summarize(goal: str, step_results: list[str], usage: LLMUsage | None = None) -> str:
    results_block = "\n".join(step_results) if step_results else "(no step results available)"

    user_prompt = (
        f"Original goal: {goal}\n\n"
        f"Step results:\n{results_block}\n\n"
        "Write the final answer for the user."
    )

    return call_llm(system_prompt=SUMMARIZER_SYSTEM_PROMPT, user_prompt=user_prompt, usage=usage)
