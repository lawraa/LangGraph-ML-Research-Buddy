from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from agent.llm import get_llm
from agent.state import AgentState

MAX_DOC_BYTES = 12000


class _PaperClaim(BaseModel):
    claim: str
    quoted_from: str = ""
    metric: str | None = None
    reported_value: str | None = None


class _Claims(BaseModel):
    claims: list[_PaperClaim] = Field(default_factory=list)


class _Evidence(BaseModel):
    claim: str
    supporting_file: str | None = None
    evidence_found: bool
    confidence: float = Field(ge=0.0, le=1.0)
    notes: str = ""


class _EvidenceList(BaseModel):
    evidence: list[_Evidence] = Field(default_factory=list)


EXTRACT_SYSTEM = """You are extracting empirical claims from ML/RL papers and READMEs.
A 'claim' is a quantitative or qualitative statement about results, e.g.
'achieves 95% success on task X', 'improves sample efficiency by 25%', 'matches SOTA'.
Ignore background / related-work sentences. Return concrete claims with the quoted
source sentence."""

CHECK_SYSTEM = """You are an ML reviewer checking each paper claim against training-log evidence.
For each claim, decide if the provided experiment tables and log analysis support it.
- evidence_found=true only if a specific column/file substantiates the number.
- A single-seed run is NOT strong evidence for a generalization claim.
- Be skeptical; output low confidence when evidence is weak or absent."""


def _collect_docs(state: AgentState) -> str:
    files = state.get("files_found", []) or []
    docs = [f for f in files if f["kind"] in {"paper", "readme"}]
    chunks = []
    used = 0
    for d in docs:
        snippet = d.get("snippet") or ""
        if not snippet:
            continue
        budget = MAX_DOC_BYTES - used
        if budget <= 0:
            break
        chunks.append(f"--- {d['path']} ---\n{snippet[:budget]}")
        used += len(snippet)
    return "\n\n".join(chunks) if chunks else "(no paper or README content found)"


def _evidence_payload(state: AgentState) -> str:
    tables = state.get("experiment_tables", []) or []
    if not tables:
        return "(no training logs)"
    lines = []
    for t in tables:
        lines.append(f"File: {t['source_file']} (n={t['n_rows']})")
        for col, st in t.get("summary_stats", {}).items():
            lines.append(
                f"  {col}: mean={st['mean']:.4g} std={st['std']:.4g} "
                f"final={st['final']:.4g} max={st['max']:.4g}"
            )
    log_analysis = state.get("log_analysis", "")
    if log_analysis:
        lines.append("\nLog analyst notes:\n" + log_analysis)
    return "\n".join(lines)


def claim_checker_node(state: AgentState) -> dict:
    docs = _collect_docs(state)

    # 1) Extract claims
    extractor = get_llm().with_structured_output(_Claims)
    claims_result: _Claims = extractor.invoke(
        [
            SystemMessage(content=EXTRACT_SYSTEM),
            HumanMessage(content=f"Extract empirical claims from:\n\n{docs}"),
        ]
    )
    claims = [c.model_dump() for c in claims_result.claims]

    if not claims:
        return {"paper_claims": [], "evidence": []}

    # 2) Check each claim against evidence
    evidence_payload = _evidence_payload(state)
    checker = get_llm().with_structured_output(_EvidenceList)
    claim_list_str = "\n".join(
        f"- {c['claim']} (metric={c.get('metric')}, value={c.get('reported_value')})"
        for c in claims
    )
    check_msg = (
        f"Claims:\n{claim_list_str}\n\n"
        f"Training-log evidence:\n{evidence_payload}\n\n"
        "Return one evidence entry per claim, in the same order."
    )
    check_result: _EvidenceList = checker.invoke(
        [SystemMessage(content=CHECK_SYSTEM), HumanMessage(content=check_msg)]
    )
    evidence = [e.model_dump() for e in check_result.evidence]

    # 3) Convert weak evidence into issues
    new_issues = []
    for e in evidence:
        if not e["evidence_found"] or e["confidence"] < 0.5:
            new_issues.append(
                {
                    "severity": "high" if not e["evidence_found"] else "medium",
                    "category": "unsupported_claim",
                    "description": f"Claim lacks strong evidence: {e['claim']}",
                    "supporting_file": e.get("supporting_file"),
                    "suggested_fix": e.get("notes", ""),
                }
            )

    existing_issues = state.get("issues", []) or []
    return {
        "paper_claims": claims,
        "evidence": evidence,
        "issues": existing_issues + new_issues,
    }
