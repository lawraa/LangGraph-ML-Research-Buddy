from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from agent.llm import get_llm
from agent.state import AgentState

SYSTEM = """You write the final ML experiment review as crisp markdown.
Structure:
# Experiment Review
## TL;DR  (3-5 bullets)
## Experiment Summary
## Claim Audit  (markdown table: claim | evidence | confidence | verdict)
## Risks & Issues  (grouped by severity)
## Reward Hacking Assessment
## Recommended Next Experiments  (4-8 bullets)
Cite supporting files inline as `path/to/file`.
If the human reviewer left feedback, incorporate it visibly.
Be terse, concrete, and honest about uncertainty."""


def _table(claims: list[dict], evidence: list[dict]) -> str:
    by_claim = {e["claim"]: e for e in evidence}
    rows = ["| Claim | Evidence | Confidence | Verdict |", "|---|---|---|---|"]
    for c in claims:
        e = by_claim.get(c["claim"], {})
        verdict = "supported" if e.get("evidence_found") and e.get("confidence", 0) >= 0.7 else "weak"
        conf = e.get("confidence", 0.0)
        ev = (e.get("supporting_file") or e.get("notes") or "—").replace("\n", " ")
        rows.append(f"| {c['claim']} | {ev} | {conf:.2f} | {verdict} |")
    return "\n".join(rows) if claims else "(no claims extracted)"


def final_report_node(state: AgentState) -> dict:
    claims = state.get("paper_claims", []) or []
    evidence = state.get("evidence", []) or []
    issues = state.get("issues", []) or []
    rh = state.get("reward_hacking_findings", []) or []

    payload = (
        f"User request:\n{state.get('user_request', '')}\n\n"
        f"Plan:\n{state.get('plan', '')}\n\n"
        f"Repo summary:\n{state.get('repo_summary', '')}\n\n"
        f"Log analysis:\n{state.get('log_analysis', '')}\n\n"
        f"Claim audit (raw):\n{_table(claims, evidence)}\n\n"
        f"Issues:\n"
        + "\n".join(f"- [{i['severity']}] {i['category']}: {i['description']}" for i in issues)
        + "\n\nReward hacking findings:\n"
        + "\n".join(f"- [{f['severity']}] {f['description']}" for f in rh)
        + f"\n\nHuman reviewer feedback: {state.get('human_feedback') or '(none)'}"
        + f"\nApproval status: {state.get('approval_status')}"
    )
    llm = get_llm(temperature=0.2)
    resp = llm.invoke([SystemMessage(content=SYSTEM), HumanMessage(content=payload)])
    return {"final_report": resp.content}
