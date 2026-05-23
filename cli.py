"""CLI entrypoint for the LangGraph ML Experiment Review agent.

Usage:
    python cli.py --repo sample_data/example_experiment \\
        --request "Review this RL experiment for reward hacking and unsupported claims" \\
        --thread my-run-001

If the graph pauses for human review you'll be prompted interactively. You can
also resume a previous run by re-running with the same --thread argument.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from pathlib import Path

from dotenv import load_dotenv
from langgraph.types import Command

from agent.graph import build_graph, sqlite_checkpointer
from agent.llm import required_api_key_env


def _print_event(event: dict) -> None:
    for node, payload in event.items():
        if node == "__interrupt__":
            continue
        keys = list(payload.keys()) if isinstance(payload, dict) else []
        print(f"  ✓ {node}  ->  updated: {keys}", file=sys.stderr)


def _prompt_human(interrupt_payload) -> dict:
    item = interrupt_payload[0] if isinstance(interrupt_payload, (list, tuple)) else interrupt_payload
    value = getattr(item, "value", item)
    print("\n=== HUMAN REVIEW REQUIRED ===", file=sys.stderr)
    print(json.dumps(value, indent=2, default=str), file=sys.stderr)
    print("=============================", file=sys.stderr)
    status = input("Decision [approved / edit / reject] (default: approved): ").strip().lower() or "approved"
    feedback = ""
    if status in {"edit", "reject"}:
        feedback = input("Optional feedback: ").strip()
    return {"status": status, "feedback": feedback}


def _stream_until_pause(graph, stream_input, config):
    """Stream events until the graph either ends or hits an interrupt.

    Returns the interrupt payload if paused, else None.
    """
    interrupt_payload = None
    for event in graph.stream(stream_input, config=config, stream_mode="updates"):
        if "__interrupt__" in event:
            interrupt_payload = event["__interrupt__"]
            break
        _print_event(event)
    return interrupt_payload


def run(repo: str, request: str, thread_id: str, db_path: str) -> None:
    with sqlite_checkpointer(db_path) as cp:
        graph = build_graph(checkpointer=cp)
        config = {"configurable": {"thread_id": thread_id}}

        snapshot = graph.get_state(config)
        if snapshot.next:
            print(f"[resuming thread {thread_id} at: {snapshot.next}]", file=sys.stderr)
            stream_input = None  # placeholder; we'll resume with a Command below
            # If resuming directly into a paused interrupt, we need user input first.
            # Pull the pending interrupt from the snapshot if present.
            if snapshot.tasks and any(t.interrupts for t in snapshot.tasks):
                interrupts = [i for t in snapshot.tasks for i in t.interrupts]
                resume_value = _prompt_human(interrupts)
                stream_input = Command(resume=resume_value)
            else:
                stream_input = None
        else:
            print(f"[starting fresh thread {thread_id}]", file=sys.stderr)
            stream_input = {
                "user_request": request,
                "repo_path": str(Path(repo).resolve()),
                "issues": [],
                "critic_iterations": 0,
            }

        while True:
            interrupt_payload = _stream_until_pause(graph, stream_input, config)
            if interrupt_payload is None:
                break
            resume_value = _prompt_human(interrupt_payload)
            stream_input = Command(resume=resume_value)

        final_state = graph.get_state(config).values
        report = final_state.get("final_report")
        if report:
            print("\n" + "=" * 72)
            print(report)
            print("=" * 72)
        else:
            next_nodes = graph.get_state(config).next
            print(f"\n[no final report — run ended at: {next_nodes}]", file=sys.stderr)


def main():
    load_dotenv()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", required=True, help="Path to the experiment repo to review")
    p.add_argument(
        "--request",
        default="Review this ML/RL experiment for reward hacking, unsupported claims, "
        "unstable runs, and missing baselines. Produce a final report.",
    )
    p.add_argument("--thread", default=None, help="Thread id for checkpointing (auto if omitted)")
    p.add_argument("--db", default=os.environ.get("CHECKPOINT_DB", "checkpoints.sqlite"))
    args = p.parse_args()

    key_env = required_api_key_env()
    if not os.environ.get(key_env):
        provider = os.environ.get("LLM_PROVIDER", "anthropic")
        print(
            f"ERROR: {key_env} not set (LLM_PROVIDER={provider}). "
            "Copy .env.example to .env and fill it in.",
            file=sys.stderr,
        )
        sys.exit(2)

    thread = args.thread or f"run-{uuid.uuid4().hex[:8]}"
    run(args.repo, args.request, thread, args.db)


if __name__ == "__main__":
    main()
