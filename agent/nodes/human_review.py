from __future__ import annotations

from langgraph.types import interrupt

from agent.state import AgentState


def _has_severe_issues(issues: list[dict]) -> bool:
    return any(i.get("severity") in {"high", "critical"} for i in issues)


def human_review_node(state: AgentState) -> dict:
    """Pause the graph for human approval when severe issues exist.

    The interrupt payload is what the CLI / API surfaces to the user.
    When the run resumes via Command(resume={...}), the returned dict
    is what `interrupt()` evaluates to.
    """
    issues = state.get("issues", []) or []
    severe = [i for i in issues if i.get("severity") in {"high", "critical"}]

    response = interrupt(
        {
            "stage": "human_review",
            "summary": f"Found {len(issues)} total issues ({len(severe)} severe).",
            "issues": severe[:10],
            "question": (
                "Approve final report? Reply with one of:\n"
                "  approved   - generate final report as-is\n"
                "  edit       - run another critic pass with your feedback\n"
                "  reject     - stop here\n"
                "Optionally include feedback text."
            ),
        }
    )

    # response may be a dict like {"status": "approved", "feedback": "..."}
    # or a string for convenience.
    if isinstance(response, str):
        status, feedback = response.strip().lower(), ""
    else:
        status = str(response.get("status", "approved")).lower()
        feedback = response.get("feedback", "") or ""

    if status not in {"approved", "edit", "reject"}:
        status = "approved"

    return {"approval_status": status, "human_feedback": feedback}
