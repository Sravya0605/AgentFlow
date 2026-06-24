"""
Pydantic models shared across the API layer and agents.
"""

from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class RunStatus(str, Enum):
    PENDING = "pending"
    PLANNING = "planning"
    EXECUTING = "executing"
    SUMMARIZING = "summarizing"
    COMPLETED = "completed"
    FAILED = "failed"


class StepStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class GoalRequest(BaseModel):
    goal: str = Field(..., min_length=3, description="The high level goal the user wants accomplished")
    max_steps: Optional[int] = Field(default=None, ge=1, le=20)


class PlanStep(BaseModel):
    index: int
    description: str
    status: StepStatus = StepStatus.PENDING
    result: Optional[str] = None
    error: Optional[str] = None
    attempts: int = 0
    critic_feedback: Optional[str] = None
    started_at: Optional[datetime] = None
    finished_at: Optional[datetime] = None


class RunRecord(BaseModel):
    run_id: str
    goal: str
    status: RunStatus = RunStatus.PENDING
    plan: list[PlanStep] = Field(default_factory=list)
    summary: Optional[str] = None
    error: Optional[str] = None
    usage: dict[str, int] = Field(default_factory=lambda: {"input_tokens": 0, "output_tokens": 0})
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)

    def to_mongo(self) -> dict[str, Any]:
        data = self.model_dump()
        return data


class RunResponse(BaseModel):
    run_id: str
    goal: str
    status: RunStatus
    plan: list[PlanStep]
    summary: Optional[str] = None
    error: Optional[str] = None
    usage: dict[str, int] = Field(default_factory=lambda: {"input_tokens": 0, "output_tokens": 0})
    created_at: datetime
    updated_at: datetime
