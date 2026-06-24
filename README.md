# AgentFlow - Multi-step AI Task Executor

An agentic workflow system that takes a high level goal, breaks it into
steps with a planner agent, runs each step with a tool-using executor
agent, has a critic agent review each result and trigger retries when
needed, persists progress in MongoDB, and produces a final answer with a
summarizer agent. Exposed via a FastAPI REST API, with a simple Streamlit
frontend.

## Architecture

```
User goal
   |
   v
Planner agent    --> breaks the goal into ordered steps (LLM call, JSON output)
   |
   v
Executor agent   --> runs each step with tool access (calculator, datetime,
   |                  word count) and the results of prior steps as context
   v
Critic agent     --> reviews each step's result; if it scores too low, the
   |                  step is retried (up to a configurable attempt limit)
   |                  with the critic's feedback fed back into the retry
   v
Memory (MongoDB) --> persists the run, every step's status/result/attempts,
   |                  token usage, and the final summary
   v
Summarizer agent --> combines all step results into one final answer
```

All LLM calls go through `app/llm.py`, which adds automatic retry with
exponential backoff for transient failures (rate limits, timeouts, server
errors) so a single flaky API call doesn't sink a whole run.

## Project layout

```
agentflow/
  app/
    agents/
      planner.py       # decomposes goal into steps
      executor.py        # executes a single step, with tool access
      critic.py          # reviews a step's result, triggers retries
      summarizer.py       # produces the final answer
    config.py             # environment-based settings
    db.py                 # MongoDB client/collection access
    memory.py             # persistence layer (the "memory" of the system)
    llm.py                # Anthropic API wrapper: retries + tool-use loop
    tools.py              # calculator / datetime / word-count tools
    models.py              # pydantic schemas (RunRecord, PlanStep, etc.)
    orchestrator.py        # coordinates planner -> executor -> critic -> summarizer
    main.py               # FastAPI app and REST endpoints
  frontend/
    streamlit_app.py       # simple UI to submit goals and watch progress
  requirements.txt
  .env.example
```

## Setup

1. Create and activate a virtual environment, then install dependencies:

   ```
   python -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

2. Make sure MongoDB is running locally, or point `MONGODB_URI` at a remote
   instance (e.g. MongoDB Atlas).

3. Copy `.env.example` to `.env` and fill in your Anthropic API key:

   ```
   cp .env.example .env
   ```

## Running the backend

```
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

The interactive API docs are available at `http://localhost:8000/docs`.

## Running the frontend

In a separate terminal, with the backend already running:

```
streamlit run frontend/streamlit_app.py
```

## REST API

- `POST /runs` - body: `{"goal": "...", "max_steps": 6}`. Starts a new run
  in the background and immediately returns the run record with `run_id`.
- `GET /runs/{run_id}` - returns the current state of a run: status, plan,
  per-step results (including attempt count and any critic feedback), token
  usage, and the final summary once available.
- `GET /runs` - lists recent runs, most recent first.
- `GET /health` - basic health check.

## How memory works

Every run is stored as a single MongoDB document containing the goal, the
full plan (each step with its status, result, attempt count, critic
feedback, and timestamps), the running status of the overall run, cumulative
token usage, and the final summary. The executor agent reads back the
results of previously completed steps from this document before running
each new step, which is what gives the system continuity across steps
without needing an in-process global state.

## Tool use

The executor agent has access to a small set of deterministic tools via
Anthropic's tool-use API, defined in `app/tools.py`:

- `calculator` - exact arithmetic (sandboxed AST evaluation, no `eval()`)
- `current_datetime` - the current UTC date/time
- `word_count` - word/character counts, for verifying length constraints

This means steps requiring precise math or date logic get correct answers
instead of LLM-estimated ones. Set `ENABLE_TOOLS=false` to disable this and
fall back to plain text-in/text-out execution. Add new tools by extending
`TOOL_DEFINITIONS` and `dispatch_tool` in `app/tools.py`.

## Self-correction (critic agent)

After each step executes, the critic agent (`app/agents/critic.py`) scores
the result against the step's intent and the overall goal. If the score is
below `CRITIC_MIN_SCORE` (default 6/10), the step is retried — up to
`MAX_STEP_ATTEMPTS` (default 3) — with the critic's feedback folded into the
next attempt's prompt. This catches vague, off-topic, or incomplete results
before they propagate into later steps or the final summary. Set
`ENABLE_CRITIC=false` to skip this and trust the first result.

## Reliability

- LLM calls retry automatically on rate limits, timeouts, and transient
  server errors, with exponential backoff + jitter (`LLM_MAX_RETRIES`,
  `LLM_RETRY_BASE_DELAY`).
- A step only fails the run after exhausting both its retry budget *and*
  the critic's patience — a single bad model response no longer kills an
  entire multi-step run.
- Token usage (input/output) is tracked per LLM call and accumulated per
  run, visible in the API response and the Streamlit UI.

## Notes

- All LLM calls go through `app/llm.py`, so swapping providers or models
  only requires changing that one file plus `LLM_MODEL` in `.env`.
- The orchestrator runs synchronously inside a FastAPI background task.
  For heavier workloads this could be swapped for a task queue (e.g. Celery
  or RQ) without changing the agents or memory layer.
