"""FastAPI backend for the LangGraph experiment-review agent.

Endpoints:
    POST /review               -> start a new review (returns thread_id)
    GET  /review/{thread}/stream  -> SSE stream of node updates / interrupts
    POST /review/{thread}/approve -> submit human-review decision to resume
    GET  /review/{thread}/state   -> current state snapshot

Run:
    uvicorn api.server:app --reload --port 8000
"""
from __future__ import annotations

import asyncio
import json
import os
import uuid
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from langgraph.types import Command
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from agent.graph import build_graph, sqlite_checkpointer

load_dotenv()
app = FastAPI(title="LangGraph ML Experiment Reviewer")

_DB_PATH = os.environ.get("CHECKPOINT_DB", "checkpoints.sqlite")
# Keep the checkpointer + compiled graph alive for the server's lifetime.
_cp_ctx = sqlite_checkpointer(_DB_PATH)
_checkpointer = _cp_ctx.__enter__()
_graph = build_graph(checkpointer=_checkpointer)


class StartRequest(BaseModel):
    repo_path: str
    user_request: str = (
        "Review this ML/RL experiment for reward hacking, unsupported claims, "
        "unstable runs, and missing baselines."
    )
    thread_id: Optional[str] = None


class ApproveRequest(BaseModel):
    status: str = "approved"  # "approved" | "edit" | "reject"
    feedback: str = ""


@app.on_event("shutdown")
def _shutdown():
    try:
        _cp_ctx.__exit__(None, None, None)
    except Exception:  # pragma: no cover
        pass


@app.post("/review")
def start_review(req: StartRequest):
    thread_id = req.thread_id or f"run-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": thread_id}}
    initial = {
        "user_request": req.user_request,
        "repo_path": str(Path(req.repo_path).resolve()),
        "issues": [],
        "critic_iterations": 0,
    }
    # Kick off the run synchronously up to the first interrupt or end.
    last_event = None
    interrupted = False
    for ev in _graph.stream(initial, config=config, stream_mode="updates"):
        last_event = ev
        if "__interrupt__" in ev:
            interrupted = True
            break
    return {
        "thread_id": thread_id,
        "interrupted": interrupted,
        "last_event_keys": list(last_event.keys()) if last_event else [],
    }


@app.get("/review/{thread_id}/state")
def get_state(thread_id: str):
    config = {"configurable": {"thread_id": thread_id}}
    snap = _graph.get_state(config)
    if not snap:
        raise HTTPException(404, "thread not found")
    pending_interrupts = [
        getattr(i, "value", i) for t in snap.tasks for i in (t.interrupts or [])
    ]
    return {
        "values": snap.values,
        "next": list(snap.next),
        "pending_interrupts": pending_interrupts,
    }


@app.post("/review/{thread_id}/approve")
def approve(thread_id: str, req: ApproveRequest):
    config = {"configurable": {"thread_id": thread_id}}
    snap = _graph.get_state(config)
    if not snap.next:
        raise HTTPException(400, "thread is not awaiting input")

    resume_value = {"status": req.status, "feedback": req.feedback}
    interrupted = False
    last_event = None
    for ev in _graph.stream(Command(resume=resume_value), config=config, stream_mode="updates"):
        last_event = ev
        if "__interrupt__" in ev:
            interrupted = True
            break
    return {
        "interrupted": interrupted,
        "last_event_keys": list(last_event.keys()) if last_event else [],
        "final_report": _graph.get_state(config).values.get("final_report"),
    }


@app.get("/review/{thread_id}/stream")
async def stream(thread_id: str):
    """Stream the LIVE progress of an in-flight run as SSE.

    Note: assumes a run has been started via POST /review with the same thread.
    For a real production setup you'd use a task queue and broker; this is the
    minimal demo version that re-streams checkpoint history.
    """
    config = {"configurable": {"thread_id": thread_id}}

    async def gen():
        snap = _graph.get_state(config)
        if not snap:
            yield {"event": "error", "data": json.dumps({"error": "thread not found"})}
            return
        history = list(_graph.get_state_history(config))
        for h in reversed(history):
            yield {
                "event": "checkpoint",
                "data": json.dumps(
                    {"next": list(h.next), "metadata": h.metadata},
                    default=str,
                ),
            }
            await asyncio.sleep(0.05)
        yield {"event": "done", "data": json.dumps({"next": list(snap.next)})}

    return EventSourceResponse(gen())
