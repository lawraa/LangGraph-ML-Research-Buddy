"""TraceRecorder — captures every LLM call (prompt + response + node tag).

Attached to the graph via `RunnableConfig.callbacks`. Each `on_chat_model_start`
event records the messages; the matching `on_llm_end` event records the response.
LangGraph injects the current node name into `metadata["langgraph_node"]`, so the
trace is fully attributable to the node that issued the call.

Usage:
    recorder = TraceRecorder(thread_id="demo-001")
    config = {"configurable": {"thread_id": "demo-001"}, "callbacks": [recorder]}
    for ev in graph.stream(initial, config=config, ...):
        ...
    recorder.write(Path("traces") / "demo-001")
"""
from __future__ import annotations

import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import BaseMessage


def _serialize_message(m: BaseMessage) -> dict:
    return {
        "role": m.__class__.__name__,
        "content": m.content if isinstance(m.content, str) else str(m.content),
    }


def _serialize_generation(gen) -> dict:
    text = getattr(gen, "text", None)
    msg = getattr(gen, "message", None)
    out: dict[str, Any] = {}
    if text is not None:
        out["text"] = text
    if msg is not None:
        out["message"] = _serialize_message(msg)
        # capture tool_calls if present (structured output goes through these)
        tool_calls = getattr(msg, "tool_calls", None)
        if tool_calls:
            out["tool_calls"] = [
                {"name": tc.get("name"), "args": tc.get("args")} for tc in tool_calls
            ]
    return out


class TraceRecorder(BaseCallbackHandler):
    """Records prompts/responses for every chat-model call in a graph run."""

    def __init__(self, thread_id: str):
        self.thread_id = thread_id
        self.events: list[dict] = []
        self._open: dict[UUID, dict] = {}

    # --- chat models (anthropic, openai, ollama) ---
    def on_chat_model_start(
        self,
        serialized: dict,
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict | None = None,
        **kwargs: Any,
    ) -> None:
        flat_messages = [_serialize_message(m) for batch in messages for m in batch]
        record = {
            "id": str(uuid.uuid4()),
            "run_id": str(run_id),
            "started_at": datetime.now(timezone.utc).isoformat(),
            "_start_perf": time.perf_counter(),
            "node": (metadata or {}).get("langgraph_node"),
            "step": (metadata or {}).get("langgraph_step"),
            "tags": tags or [],
            "model": (
                (serialized or {}).get("kwargs", {}).get("model")
                or (serialized or {}).get("name")
            ),
            "messages": flat_messages,
            "response": None,
            "duration_s": None,
        }
        self._open[run_id] = record

    # Fallback for non-chat LLMs (kept for completeness)
    def on_llm_start(self, serialized, prompts, *, run_id, parent_run_id=None, tags=None, metadata=None, **kwargs):
        record = {
            "id": str(uuid.uuid4()),
            "run_id": str(run_id),
            "started_at": datetime.now(timezone.utc).isoformat(),
            "_start_perf": time.perf_counter(),
            "node": (metadata or {}).get("langgraph_node"),
            "step": (metadata or {}).get("langgraph_step"),
            "tags": tags or [],
            "model": (serialized or {}).get("name"),
            "messages": [{"role": "Prompt", "content": p} for p in prompts],
            "response": None,
            "duration_s": None,
        }
        self._open[run_id] = record

    def on_llm_end(self, response, *, run_id: UUID, parent_run_id: UUID | None = None, **kwargs: Any) -> None:
        record = self._open.pop(run_id, None)
        if record is None:
            return
        gens = []
        for batch in getattr(response, "generations", []) or []:
            for g in batch:
                gens.append(_serialize_generation(g))
        record["response"] = gens
        usage = getattr(response, "llm_output", None) or {}
        if usage:
            record["llm_output"] = {
                k: v for k, v in usage.items() if isinstance(v, (str, int, float, dict, list, bool))
            }
        record["duration_s"] = round(time.perf_counter() - record.pop("_start_perf"), 3)
        self.events.append(record)

    def on_llm_error(self, error, *, run_id: UUID, parent_run_id: UUID | None = None, **kwargs: Any) -> None:
        record = self._open.pop(run_id, None)
        if record is None:
            return
        record["response"] = [{"error": repr(error)}]
        record["duration_s"] = round(time.perf_counter() - record.pop("_start_perf"), 3)
        self.events.append(record)

    # --- output ---
    def write(self, out_dir: Path, graph=None, final_state: dict | None = None) -> dict[str, Path]:
        """Write trace.json, report.md, and graph.mmd into `out_dir`.

        Returns a dict of {artifact_name: path}.
        """
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        trace_path = out_dir / "trace.json"
        report_path = out_dir / "report.md"
        mermaid_path = out_dir / "graph.mmd"

        # --- trace.json ---
        trace_payload = {
            "thread_id": self.thread_id,
            "event_count": len(self.events),
            "events": self.events,
            "final_state_keys": list((final_state or {}).keys()),
        }
        trace_path.write_text(json.dumps(trace_payload, indent=2, default=str))

        # --- graph.mmd ---
        mermaid_src = ""
        if graph is not None:
            try:
                mermaid_src = graph.get_graph().draw_mermaid()
                mermaid_path.write_text(mermaid_src)
            except Exception as exc:  # pragma: no cover
                mermaid_path.write_text(f"%% could not render: {exc}\n")

        # --- report.md ---
        report_path.write_text(self._build_report_md(mermaid_src, final_state))

        # --- graph.png (best effort) ---
        artifacts: dict[str, Path] = {
            "trace": trace_path,
            "report": report_path,
            "mermaid": mermaid_path,
        }
        if graph is not None:
            try:
                png_bytes = graph.get_graph().draw_mermaid_png()
                png_path = out_dir / "graph.png"
                png_path.write_bytes(png_bytes)
                artifacts["png"] = png_path
            except Exception:
                pass

        return artifacts

    def _build_report_md(self, mermaid_src: str, final_state: dict | None) -> str:
        lines: list[str] = []
        lines.append(f"# Run report — `{self.thread_id}`\n")
        lines.append(f"- LLM calls recorded: **{len(self.events)}**")
        total = sum(e.get("duration_s") or 0 for e in self.events)
        lines.append(f"- Total LLM wall time: **{total:.2f}s**\n")

        if mermaid_src:
            lines.append("## Graph\n")
            lines.append("```mermaid")
            lines.append(mermaid_src.strip())
            lines.append("```\n")

        # Group events by node
        by_node: dict[str, list[dict]] = {}
        order: list[str] = []
        for ev in self.events:
            node = ev.get("node") or "(unknown)"
            if node not in by_node:
                order.append(node)
                by_node[node] = []
            by_node[node].append(ev)

        lines.append("## LLM calls per node\n")
        for node in order:
            evs = by_node[node]
            lines.append(f"### `{node}`  ({len(evs)} call{'s' if len(evs) != 1 else ''})\n")
            for i, ev in enumerate(evs, 1):
                lines.append(f"#### Call {i} — model `{ev.get('model')}` ({ev.get('duration_s')}s)\n")
                for m in ev["messages"]:
                    role = m["role"].replace("Message", "").lower() or "message"
                    lines.append(f"**{role}:**\n")
                    lines.append("```")
                    lines.append(_truncate(m["content"], 4000))
                    lines.append("```\n")
                resp = ev.get("response") or []
                for r in resp:
                    if "error" in r:
                        lines.append(f"**error:** `{r['error']}`\n")
                        continue
                    msg = r.get("message", {})
                    content = msg.get("content") or r.get("text") or ""
                    lines.append("**assistant:**\n")
                    lines.append("```")
                    lines.append(_truncate(content, 4000) or "(empty content — see tool_calls below)")
                    lines.append("```\n")
                    if r.get("tool_calls"):
                        lines.append("**tool_calls (structured output):**\n")
                        lines.append("```json")
                        lines.append(json.dumps(r["tool_calls"], indent=2, default=str))
                        lines.append("```\n")

        if final_state:
            lines.append("## Final state (selected keys)\n")
            interesting = [
                "plan",
                "focus_areas",
                "repo_summary",
                "log_analysis",
                "paper_claims",
                "evidence",
                "issues",
                "reward_hacking_findings",
                "critic_feedback",
                "approval_status",
                "human_feedback",
                "final_report",
            ]
            for k in interesting:
                if k not in final_state or final_state[k] in (None, "", [], {}):
                    continue
                v = final_state[k]
                lines.append(f"### `{k}`\n")
                if isinstance(v, str):
                    lines.append("```")
                    lines.append(_truncate(v, 6000))
                    lines.append("```\n")
                else:
                    lines.append("```json")
                    lines.append(_truncate(json.dumps(v, indent=2, default=str), 6000))
                    lines.append("```\n")
        return "\n".join(lines)


def _truncate(s: str, max_len: int) -> str:
    if s is None:
        return ""
    s = str(s)
    if len(s) <= max_len:
        return s
    return s[:max_len] + f"\n... [truncated {len(s) - max_len} chars]"
