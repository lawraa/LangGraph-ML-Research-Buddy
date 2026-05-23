from __future__ import annotations

from pathlib import Path

from agent.state import AgentState
from agent.tools.repo_tools import list_repo_files, read_file

MAX_INLINE_BYTES = 4000


def repo_reader_node(state: AgentState) -> dict:
    repo_path = state.get("repo_path", "")
    files = list_repo_files.invoke({"repo_path": repo_path})
    enriched = []
    for f in files:
        snippet = ""
        if f["kind"] in {"readme", "paper", "code", "config"} and f["bytes"] < MAX_INLINE_BYTES * 4:
            snippet = read_file.invoke({"abs_path": f["abs_path"]})[:MAX_INLINE_BYTES]
        f["snippet"] = snippet
        enriched.append(f)

    by_kind: dict[str, int] = {}
    for f in enriched:
        by_kind[f["kind"]] = by_kind.get(f["kind"], 0) + 1
    summary_lines = [f"Repo: {Path(repo_path).resolve()}"] if repo_path else []
    summary_lines.append("File counts by kind: " + ", ".join(f"{k}={v}" for k, v in by_kind.items()))
    return {
        "files_found": enriched,
        "repo_summary": "\n".join(summary_lines),
    }
