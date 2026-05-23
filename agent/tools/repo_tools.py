from __future__ import annotations

import os
from pathlib import Path

from langchain_core.tools import tool

_SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv", ".idea", ".mypy_cache"}
_CODE_EXT = {".py", ".ipynb", ".sh", ".yaml", ".yml", ".toml", ".json", ".cfg"}
_LOG_EXT = {".csv", ".tsv", ".jsonl", ".log"}
_DOC_EXT = {".md", ".rst", ".txt", ".tex"}
MAX_FILE_BYTES = 200_000


def _classify(p: Path) -> str:
    name = p.name.lower()
    if name in {"readme.md", "readme.rst", "readme.txt"}:
        return "readme"
    if "paper" in name or name.endswith(".tex") or "claim" in name:
        return "paper"
    suf = p.suffix.lower()
    if suf in _LOG_EXT:
        return "log" if suf != ".csv" else "csv"
    if suf in _CODE_EXT:
        return "code"
    if suf in _DOC_EXT:
        return "paper"
    return "other"


def _walk(root: Path):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS]
        for fn in filenames:
            yield Path(dirpath) / fn


@tool
def list_repo_files(repo_path: str) -> list[dict]:
    """List files in a repo, classified by kind (code, log, csv, paper, readme, other)."""
    root = Path(repo_path).expanduser().resolve()
    if not root.exists():
        return []
    out = []
    for p in _walk(root):
        try:
            size = p.stat().st_size
        except OSError:
            continue
        out.append(
            {
                "path": str(p.relative_to(root)),
                "abs_path": str(p),
                "kind": _classify(p),
                "bytes": size,
            }
        )
    return out


@tool
def read_file(abs_path: str, max_bytes: int = MAX_FILE_BYTES) -> str:
    """Read a text file. Truncates to max_bytes if too long."""
    p = Path(abs_path).expanduser().resolve()
    if not p.exists() or not p.is_file():
        return f"[file not found: {abs_path}]"
    try:
        data = p.read_bytes()[:max_bytes]
        return data.decode("utf-8", errors="replace")
    except Exception as exc:  # pragma: no cover
        return f"[error reading {abs_path}: {exc}]"


@tool
def list_csv_logs(repo_path: str) -> list[dict]:
    """List CSV-style training logs in a repo."""
    files = list_repo_files.invoke({"repo_path": repo_path})
    return [f for f in files if f["kind"] in {"csv", "log"}]
