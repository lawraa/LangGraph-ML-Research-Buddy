from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from agent.llm import get_llm
from agent.state import AgentState
from agent.tools.log_tools import analyze_csv_log

SYSTEM = """You are an ML training-log analyst. Given per-column statistics and heuristic flags
from one or more CSV training logs, write a concise (4-8 bullet) analysis of:
- whether training looks stable
- whether reported metrics look plausible
- variance across runs (if multiple logs are present)
- any red flags (e.g., loss not decreasing, reward exploding, single-seed runs)
Be terse and concrete; cite metric names and numbers."""


def log_analyzer_node(state: AgentState) -> dict:
    files = state.get("files_found", []) or []
    csv_files = [f for f in files if f["kind"] in {"csv", "log"} and f["path"].endswith(".csv")]
    tables: list[dict] = []
    for f in csv_files:
        summary = analyze_csv_log.invoke({"abs_path": f["abs_path"]})
        if "error" not in summary:
            tables.append(summary)

    if not tables:
        return {
            "experiment_tables": [],
            "log_analysis": "No CSV training logs were found in the repo.",
        }

    payload_lines = []
    for t in tables:
        payload_lines.append(f"File: {t['source_file']} (n={t['n_rows']})")
        for col, st in t.get("summary_stats", {}).items():
            payload_lines.append(
                f"  {col}: mean={st['mean']:.4g} std={st['std']:.4g} "
                f"min={st['min']:.4g} max={st['max']:.4g} first={st['first']:.4g} final={st['final']:.4g}"
            )
        for flag in t.get("heuristic_flags", []):
            payload_lines.append(f"  FLAG: {flag}")
    payload = "\n".join(payload_lines)

    llm = get_llm()
    resp = llm.invoke([SystemMessage(content=SYSTEM), HumanMessage(content=payload)])
    return {"experiment_tables": tables, "log_analysis": resp.content}
