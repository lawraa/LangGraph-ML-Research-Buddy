from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from typing import Iterator, Literal

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from agent.nodes import (
    claim_checker_node,
    critic_node,
    final_report_node,
    human_review_node,
    log_analyzer_node,
    planner_node,
    repo_reader_node,
    reward_hacking_auditor_node,
)
from agent.state import AgentState


def _route_after_repo_reader(state: AgentState) -> Literal["log_analyzer", "claim_checker"]:
    """Conditional edge: skip log analysis if no CSV/log files were found."""
    files = state.get("files_found", []) or []
    has_logs = any(f["kind"] in {"csv", "log"} for f in files)
    return "log_analyzer" if has_logs else "claim_checker"


def _route_after_critic(state: AgentState) -> Literal["claim_checker", "human_review"]:
    """Reflection loop: if critic is unhappy, go back through claim checking."""
    if state.get("needs_more_work") and state.get("critic_iterations", 0) < 2:
        return "claim_checker"
    return "human_review"


def _route_after_human(state: AgentState) -> Literal["final_report", "critic", "__end__"]:
    """Conditional edge after human approval."""
    status = state.get("approval_status")
    if status == "approved":
        return "final_report"
    if status == "edit":
        return "critic"
    return END  # "reject"


def build_graph(checkpointer=None):
    """Build (and compile) the experiment-review graph.

    If a checkpointer is provided, the graph supports durable execution,
    streaming progress, time-travel debugging, and human-in-the-loop pause/resume.
    """
    builder = StateGraph(AgentState)
    builder.add_node("planner", planner_node)
    builder.add_node("repo_reader", repo_reader_node)
    builder.add_node("log_analyzer", log_analyzer_node)
    builder.add_node("claim_checker", claim_checker_node)
    builder.add_node("reward_hacking_auditor", reward_hacking_auditor_node)
    builder.add_node("critic", critic_node)
    builder.add_node("human_review", human_review_node)
    builder.add_node("final_report", final_report_node)

    builder.add_edge(START, "planner")
    builder.add_edge("planner", "repo_reader")
    builder.add_conditional_edges(
        "repo_reader",
        _route_after_repo_reader,
        {"log_analyzer": "log_analyzer", "claim_checker": "claim_checker"},
    )
    builder.add_edge("log_analyzer", "claim_checker")
    builder.add_edge("claim_checker", "reward_hacking_auditor")
    builder.add_edge("reward_hacking_auditor", "critic")
    builder.add_conditional_edges(
        "critic",
        _route_after_critic,
        {"claim_checker": "claim_checker", "human_review": "human_review"},
    )
    builder.add_conditional_edges(
        "human_review",
        _route_after_human,
        {"final_report": "final_report", "critic": "critic", END: END},
    )
    builder.add_edge("final_report", END)

    return builder.compile(checkpointer=checkpointer)


@contextmanager
def sqlite_checkpointer(db_path: str = "checkpoints.sqlite") -> Iterator[SqliteSaver]:
    """Context manager yielding a SqliteSaver bound to a persistent connection."""
    conn = sqlite3.connect(db_path, check_same_thread=False)
    try:
        yield SqliteSaver(conn)
    finally:
        conn.close()
