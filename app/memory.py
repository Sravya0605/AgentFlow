"""
Memory layer.

This module is the single place that talks to MongoDB. It stores the full
state of every run (goal, plan, step results, summary) so that progress is
persisted and can be inspected or resumed later. Agents never touch the
database directly; they go through this module.
"""

from datetime import datetime
from typing import Optional

from app.db import get_runs_collection
from app.models import PlanStep, RunRecord, RunStatus, StepStatus


class MemoryStore:
    """Thin wrapper around the MongoDB 'runs' collection."""

    def __init__(self) -> None:
        self.collection = get_runs_collection()

    def create_run(self, run: RunRecord) -> None:
        self.collection.insert_one(run.to_mongo())

    def get_run(self, run_id: str) -> Optional[RunRecord]:
        doc = self.collection.find_one({"run_id": run_id}, {"_id": 0})
        if doc is None:
            return None
        return RunRecord(**doc)

    def list_runs(self, limit: int = 50) -> list[RunRecord]:
        docs = (
            self.collection.find({}, {"_id": 0})
            .sort("created_at", -1)
            .limit(limit)
        )
        return [RunRecord(**doc) for doc in docs]

    def update_status(self, run_id: str, status: RunStatus, error: Optional[str] = None) -> None:
        update = {"status": status.value, "updated_at": datetime.utcnow()}
        if error is not None:
            update["error"] = error
        self.collection.update_one({"run_id": run_id}, {"$set": update})

    def set_plan(self, run_id: str, steps: list[PlanStep]) -> None:
        self.collection.update_one(
            {"run_id": run_id},
            {
                "$set": {
                    "plan": [step.model_dump() for step in steps],
                    "updated_at": datetime.utcnow(),
                }
            },
        )

    def update_step(self, run_id: str, step_index: int, **fields) -> None:
        """
        Update a single step inside the plan array by its index.
        Allowed fields: status, result, error, started_at, finished_at.
        """
        set_payload = {f"plan.{step_index}.{key}": value for key, value in fields.items()}
        set_payload["updated_at"] = datetime.utcnow()
        self.collection.update_one({"run_id": run_id}, {"$set": set_payload})

    def get_completed_step_results(self, run_id: str) -> list[str]:
        run = self.get_run(run_id)
        if run is None:
            return []
        return [
            f"Step {step.index + 1} ({step.description}): {step.result}"
            for step in run.plan
            if step.status == StepStatus.COMPLETED and step.result
        ]

    def set_summary(self, run_id: str, summary: str) -> None:
        self.collection.update_one(
            {"run_id": run_id},
            {"$set": {"summary": summary, "updated_at": datetime.utcnow()}},
        )

    def add_usage(self, run_id: str, input_tokens: int, output_tokens: int) -> None:
        self.collection.update_one(
            {"run_id": run_id},
            {
                "$inc": {
                    "usage.input_tokens": input_tokens,
                    "usage.output_tokens": output_tokens,
                },
                "$set": {"updated_at": datetime.utcnow()},
            },
        )
