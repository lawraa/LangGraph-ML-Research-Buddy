from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from agent.llm import get_llm
from agent.state import AgentState

MAX_CRITIC_ITERATIONS = 2


class _Verdict(BaseModel):
    needs_more_work: bool
    reason: str = ""
    missing_aspects: list[str] = Field(default_factory=list)


SYSTEM = """You are a meta-reviewer. Decide whether the review is thorough enough.
needs_more_work=true ONLY if there is a clear, specific gap that must be filled:
- claims extracted but never cross-checked
- training logs that obviously look suspicious but were not flagged
- reward-related code present but no reward-hacking audit findings
Be conservative: do NOT loop on stylistic nitpicks. If the review is reasonable, return false."""


def critic_node(state: AgentState) -> dict:
    iterations = state.get("critic_iterations", 0) + 1
    if iterations > MAX_CRITIC_ITERATIONS:
        return {
            "critic_iterations": iterations,
            "needs_more_work": False,
            "critic_feedback": "Max critic iterations reached; proceeding.",
        }

    claims = state.get("paper_claims", []) or []
    evidence = state.get("evidence", []) or []
    issues = state.get("issues", []) or []
    rh = state.get("reward_hacking_findings", []) or []
    log_analysis = state.get("log_analysis", "")

    payload = (
        f"Claims extracted: {len(claims)}\n"
        f"Evidence entries: {len(evidence)}\n"
        f"Issues found: {len(issues)}\n"
        f"Reward-hacking findings: {len(rh)}\n\n"
        f"Log analysis:\n{log_analysis}\n\n"
        f"Issues sample:\n"
        + "\n".join(f"- [{i['severity']}] {i['category']}: {i['description']}" for i in issues[:8])
    )
    llm = get_llm().with_structured_output(_Verdict)
    verdict: _Verdict = llm.invoke([SystemMessage(content=SYSTEM), HumanMessage(content=payload)])
    return {
        "critic_iterations": iterations,
        "needs_more_work": verdict.needs_more_work,
        "critic_feedback": verdict.reason
        + ("\nMissing: " + "; ".join(verdict.missing_aspects) if verdict.missing_aspects else ""),
    }
