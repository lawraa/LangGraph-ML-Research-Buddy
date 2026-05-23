from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from agent.llm import get_llm
from agent.state import AgentState


class Plan(BaseModel):
    plan: str = Field(description="A short paragraph describing the review approach.")
    focus_areas: list[str] = Field(
        description="3-6 bullets: what to look for (e.g., 'reward hacking in PPO loop', "
        "'unreported variance across seeds').",
        default_factory=list,
    )


SYSTEM = """You are a senior ML research engineer planning a review of an ML/RL experiment repo.
Given the user's request, produce a concrete plan: which artifacts to examine and what to look for.
Be specific to RL/ML pitfalls: reward hacking, unfair baselines, single-seed claims, data leakage,
missing ablations, unstable training, p-hacking, cherry-picked checkpoints."""


def planner_node(state: AgentState) -> dict:
    llm = get_llm().with_structured_output(Plan)
    msg = (
        f"User request:\n{state['user_request']}\n\n"
        f"Repo path: {state.get('repo_path', '(none)')}\n"
        "Produce the review plan."
    )
    result: Plan = llm.invoke([SystemMessage(content=SYSTEM), HumanMessage(content=msg)])
    return {"plan": result.plan, "focus_areas": result.focus_areas}
