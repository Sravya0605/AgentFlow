"""
FastAPI application entry point.

Exposes REST endpoints to start a run, check its status/progress, and list
past runs. Runs execute synchronously in a background task so the initial
request returns immediately with a run_id.
"""

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.memory import MemoryStore
from app.models import GoalRequest, RunResponse
from app.orchestrator import execute_run, start_run

app = FastAPI(
    title="AgentFlow",
    description="Multi-step AI task executor with planning, execution, and memory layers.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

memory = MemoryStore()


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/runs", response_model=RunResponse)
def create_run(request: GoalRequest, background_tasks: BackgroundTasks) -> RunResponse:
    run_id = start_run(request.goal, max_steps=request.max_steps)
    background_tasks.add_task(execute_run, run_id, request.goal, request.max_steps)

    run = memory.get_run(run_id)
    if run is None:
        raise HTTPException(status_code=500, detail="Failed to create run")
    return RunResponse(**run.model_dump())


@app.get("/runs/{run_id}", response_model=RunResponse)
def get_run(run_id: str) -> RunResponse:
    run = memory.get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Run not found")
    return RunResponse(**run.model_dump())


@app.get("/runs", response_model=list[RunResponse])
def list_runs(limit: int = 50) -> list[RunResponse]:
    runs = memory.list_runs(limit=limit)
    return [RunResponse(**run.model_dump()) for run in runs]
