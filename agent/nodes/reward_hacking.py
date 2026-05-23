from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from agent.llm import get_llm
from agent.state import AgentState

MAX_CODE_BYTES = 16000


class _Finding(BaseModel):
    severity: str = Field(description="low | medium | high | critical")
    description: str
    supporting_file: str | None = None
    suggested_fix: str = ""


class _Findings(BaseModel):
    findings: list[_Finding] = Field(default_factory=list)


SYSTEM = """You are an RL safety reviewer specializing in reward hacking.
Look at the reward/return curves and any reward-function code provided. Flag:
- specification gaming (agent optimizes proxy, not intent)
- unbounded reward (no cap; can explode)
- shortcut behavior visible in metrics (e.g., success rate 100% but episode_length suspiciously short)
- reward shaping that dominates the true objective
- gap between training reward and held-out eval reward
Only emit findings with concrete evidence (cite a column, a number, or a file)."""


def _reward_code_snippets(state: AgentState) -> str:
    files = state.get("files_found", []) or []
    relevant = []
    for f in files:
        if f["kind"] != "code":
            continue
        snip = f.get("snippet") or ""
        lower = (snip + " " + f["path"]).lower()
        if any(k in lower for k in ("reward", "return", "ppo", "policy", "loss")):
            relevant.append(f"--- {f['path']} ---\n{snip[:MAX_CODE_BYTES // 4]}")
    return "\n\n".join(relevant[:4]) if relevant else "(no reward-related code snippets)"


def _reward_stats(state: AgentState) -> str:
    tables = state.get("experiment_tables", []) or []
    lines = []
    for t in tables:
        for col, st in t.get("summary_stats", {}).items():
            if any(h in col.lower() for h in ("reward", "return", "success", "length")):
                lines.append(
                    f"{t['source_file']} :: {col} -> "
                    f"first={st['first']:.4g} final={st['final']:.4g} "
                    f"max={st['max']:.4g} std={st['std']:.4g}"
                )
        for flag in t.get("heuristic_flags", []):
            lines.append(f"FLAG :: {flag}")
    return "\n".join(lines) if lines else "(no reward/return metrics)"


def reward_hacking_auditor_node(state: AgentState) -> dict:
    code_snips = _reward_code_snippets(state)
    stats = _reward_stats(state)
    llm = get_llm().with_structured_output(_Findings)
    msg = f"Reward/return statistics:\n{stats}\n\nReward-relevant code:\n{code_snips}"
    result: _Findings = llm.invoke([SystemMessage(content=SYSTEM), HumanMessage(content=msg)])
    findings = [f.model_dump() for f in result.findings]

    existing_issues = state.get("issues", []) or []
    converted = [
        {
            "severity": f["severity"],
            "category": "reward_hacking",
            "description": f["description"],
            "supporting_file": f.get("supporting_file"),
            "suggested_fix": f.get("suggested_fix", ""),
        }
        for f in findings
    ]
    return {
        "reward_hacking_findings": findings,
        "issues": existing_issues + converted,
    }
