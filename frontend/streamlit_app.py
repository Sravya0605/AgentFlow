"""
Streamlit frontend for AgentFlow.

Lets a user enter a goal, submit it to the FastAPI backend, and watch the
plan, step results, and final summary update as the run progresses.
"""

import time

import requests
import streamlit as st

API_BASE_URL = "http://localhost:8000"

st.set_page_config(page_title="AgentFlow", layout="centered")
st.title("AgentFlow")
st.caption("Multi-step AI task executor: planning, execution, memory, and summarization.")

with st.form("goal_form"):
    goal = st.text_area("Enter your goal", placeholder="e.g. Plan a 3-day trip to Lisbon on a budget")
    max_steps = st.slider("Maximum number of steps", min_value=2, max_value=15, value=6)
    submitted = st.form_submit_button("Run AgentFlow")

if submitted and goal.strip():
    response = requests.post(
        f"{API_BASE_URL}/runs",
        json={"goal": goal.strip(), "max_steps": max_steps},
        timeout=30,
    )
    response.raise_for_status()
    run_id = response.json()["run_id"]
    st.session_state["run_id"] = run_id

run_id = st.session_state.get("run_id")

if run_id:
    status_placeholder = st.empty()
    plan_placeholder = st.empty()
    summary_placeholder = st.empty()

    terminal_statuses = {"completed", "failed"}
    current_status = ""

    while current_status not in terminal_statuses:
        run_data = requests.get(f"{API_BASE_URL}/runs/{run_id}", timeout=30).json()
        current_status = run_data["status"]

        status_placeholder.markdown(f"**Status:** `{current_status}`")

        with plan_placeholder.container():
            st.subheader("Plan")
            if not run_data["plan"]:
                st.write("Plan not generated yet.")
            for step in run_data["plan"]:
                icon = {
                    "pending": "[pending]",
                    "running": "[running]",
                    "completed": "[done]",
                    "failed": "[failed]",
                }.get(step["status"], "")
                attempt_note = f" (attempt {step['attempts']})" if step.get("attempts", 0) > 1 else ""
                st.markdown(f"**Step {step['index'] + 1} {icon}{attempt_note}:** {step['description']}")
                if step.get("result"):
                    st.write(step["result"])
                if step.get("critic_feedback"):
                    st.caption(f"Reviewer note: {step['critic_feedback']}")
                if step.get("error"):
                    st.error(step["error"])

        if run_data.get("usage"):
            usage = run_data["usage"]
            st.caption(
                f"Tokens used so far — input: {usage.get('input_tokens', 0)}, "
                f"output: {usage.get('output_tokens', 0)}"
            )

        if run_data.get("summary"):
            with summary_placeholder.container():
                st.subheader("Final Summary")
                st.write(run_data["summary"])

        if run_data.get("error") and current_status == "failed":
            st.error(f"Run failed: {run_data['error']}")

        if current_status not in terminal_statuses:
            time.sleep(1.5)

st.divider()
st.subheader("Past runs")
try:
    past_runs = requests.get(f"{API_BASE_URL}/runs", timeout=30).json()
    for run in past_runs:
        st.write(f"`{run['run_id']}` - {run['goal']} - status: {run['status']}")
except requests.RequestException:
    st.write("Could not load past runs. Is the backend running?")
