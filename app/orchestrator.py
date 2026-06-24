"""
Orchestrator.

Coordinates the planner, executor, critic, memory, and summarizer agents to
carry out a full run from goal to final summary. This is the "brain" that
decides the order of operations; the agents themselves stay single-purpose.

Reliability behavior:
- Each step gets up to settings.max_step_attempts tries. After execution,
  the critic agent reviews the result; if it scores below the threshold,
  the step is retried with the critic's feedback folded into the next
  attempt's prompt.
- A step only fails the whole run after it has exhausted its retry budget.
- Token usage is accumulated across every LLM call in the run and persisted,
  so cost is visible per run.
"""

from datetime import datetime
from uuid import uuid4

from app.agents.critic import review_step
from app.agents.executor import execute_step
from app.agents.planner import create_plan
from app.agents.summarizer import summarize
from app.config import settings
from app.llm import LLMUsage
from app.memory import MemoryStore
from app.models import RunStatus, StepStatus
from app.models import RunRecord

memory = MemoryStore()


def start_run(goal: str, max_steps: int | None = None) -> str:
    """Create a new run record and return its id. Does not execute anything yet."""
    run_id = str(uuid4())
    run = RunRecord(run_id=run_id, goal=goal, status=RunStatus.PENDING)
    memory.create_run(run)
    return run_id


def _run_one_step(run_id: str, goal: str, step, usage: LLMUsage) -> bool:
    """Execute a single step with retry + critic review. Returns True if the
    step ultimately succeeded (well enough to keep), False if it should fail
    the run."""
    feedback: str | None = None

    for attempt in range(1, settings.max_step_attempts + 1):
        memory.update_step(
            run_id,
            step.index,
            status=StepStatus.RUNNING.value,
            attempts=attempt,
            started_at=datetime.utcnow(),
        )

        previous_results = memory.get_completed_step_results(run_id)

        try:
            result = execute_step(goal, step.description, previous_results, feedback=feedback, usage=usage)
        except RuntimeError as exc:
            memory.update_step(
                run_id,
                step.index,
                status=StepStatus.FAILED.value,
                error=str(exc),
                finished_at=datetime.utcnow(),
            )
            if attempt < settings.max_step_attempts:
                continue
            return False

        if settings.enable_critic:
            try:
                passed, critic_feedback = review_step(goal, step.description, result, usage=usage)
            except RuntimeError:
                # Critic itself failing shouldn't sink an otherwise-good step.
                passed, critic_feedback = True, ""
        else:
            passed, critic_feedback = True, ""

        if passed or attempt == settings.max_step_attempts:
            memory.update_step(
                run_id,
                step.index,
                status=StepStatus.COMPLETED.value,
                result=result,
                critic_feedback=critic_feedback if not passed else None,
                finished_at=datetime.utcnow(),
            )
            return True

        # Did not pass critic review and attempts remain: retry with feedback.
        feedback = critic_feedback
        memory.update_step(
            run_id,
            step.index,
            status=StepStatus.PENDING.value,
            critic_feedback=critic_feedback,
        )

    return False


def execute_run(run_id: str, goal: str, max_steps: int | None = None) -> None:
    """
    Run the full pipeline: plan, execute each step (with retry + critic
    review), summarize. All progress is written to memory as it happens, so
    the run can be inspected mid-flight via the API.
    """
    usage = LLMUsage()
    try:
        memory.update_status(run_id, RunStatus.PLANNING)
        plan = create_plan(goal, max_steps=max_steps, usage=usage)
        memory.set_plan(run_id, plan)
        memory.add_usage(run_id, usage.input_tokens, usage.output_tokens)
        usage = LLMUsage()

        memory.update_status(run_id, RunStatus.EXECUTING)
        for step in plan:
            ok = _run_one_step(run_id, goal, step, usage)
            memory.add_usage(run_id, usage.input_tokens, usage.output_tokens)
            usage = LLMUsage()
            if not ok:
                run = memory.get_run(run_id)
                err = "Step failed after exhausting retries"
                if run is not None:
                    failed_step = next((s for s in run.plan if s.index == step.index), None)
                    if failed_step and failed_step.error:
                        err = failed_step.error
                memory.update_status(run_id, RunStatus.FAILED, error=err)
                return

        memory.update_status(run_id, RunStatus.SUMMARIZING)
        final_results = memory.get_completed_step_results(run_id)
        final_summary = summarize(goal, final_results, usage=usage)
        memory.set_summary(run_id, final_summary)
        memory.add_usage(run_id, usage.input_tokens, usage.output_tokens)
        memory.update_status(run_id, RunStatus.COMPLETED)

    except RuntimeError as exc:
        memory.add_usage(run_id, usage.input_tokens, usage.output_tokens)
        memory.update_status(run_id, RunStatus.FAILED, error=str(exc))
