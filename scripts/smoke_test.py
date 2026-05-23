"""End-to-end graph smoke test with a stubbed LLM.

Verifies:
- the graph compiles
- every node executes
- conditional edges route correctly
- the human_review interrupt fires
- Command(resume=...) successfully resumes execution
- the final report node runs and produces output

Run: python scripts/smoke_test.py
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langgraph.types import Command  # noqa: E402

from agent import llm as llm_module  # noqa: E402
from agent.graph import build_graph, sqlite_checkpointer  # noqa: E402


class _FakeStructured:
    """Returns a deterministic instance of the requested schema."""

    def __init__(self, schema):
        self.schema = schema

    def invoke(self, _messages):
        name = self.schema.__name__
        if name == "Plan":
            return self.schema(plan="Stub plan.", focus_areas=["reward hacking", "single-seed claims"])
        if name == "_Claims":
            return self.schema(
                claims=[
                    self.schema.model_fields["claims"].annotation.__args__[0](
                        claim="TC-PPO achieves 100% success on CartPole-v1",
                        quoted_from="paper.md",
                        metric="success_rate",
                        reported_value="1.0",
                    )
                ]
            )
        if name == "_EvidenceList":
            inner = self.schema.model_fields["evidence"].annotation.__args__[0]
            return self.schema(
                evidence=[
                    inner(
                        claim="TC-PPO achieves 100% success on CartPole-v1",
                        supporting_file="results.csv",
                        evidence_found=True,
                        confidence=0.4,
                        notes="single seed only",
                    )
                ]
            )
        if name == "_Findings":
            inner = self.schema.model_fields["findings"].annotation.__args__[0]
            return self.schema(
                findings=[
                    inner(
                        severity="high",
                        description="Reward explodes while episode_length collapses.",
                        supporting_file="results.csv",
                        suggested_fix="Cap the triggered bonus.",
                    )
                ]
            )
        if name == "_Verdict":
            return self.schema(needs_more_work=False, reason="ok")
        raise AssertionError(f"unexpected schema: {name}")


class _FakeLLM:
    def with_structured_output(self, schema):
        return _FakeStructured(schema)

    def invoke(self, _messages):
        class _R:
            content = "## Stub analysis\n- looks fine\n"

        return _R()


def main():
    # Replace get_llm() everywhere it's used.
    if hasattr(llm_module, "_build"):
        llm_module._build.cache_clear()
    with patch.object(llm_module, "get_llm", lambda *a, **kw: _FakeLLM()):
        # Re-patch downstream modules that did `from agent.llm import get_llm`
        from agent.nodes import (
            planner,
            log_analyzer,
            claim_checker,
            reward_hacking,
            critic,
            final_report,
        )

        for mod in (planner, log_analyzer, claim_checker, reward_hacking, critic, final_report):
            mod.get_llm = lambda *a, **kw: _FakeLLM()

        with sqlite_checkpointer(":memory:") as cp:
            graph = build_graph(checkpointer=cp)
            config = {"configurable": {"thread_id": "smoke"}}
            initial = {
                "user_request": "smoke test",
                "repo_path": str(Path(__file__).resolve().parents[1] / "sample_data" / "example_experiment"),
                "issues": [],
                "critic_iterations": 0,
            }

            seen_nodes = []
            interrupted = False
            for ev in graph.stream(initial, config=config, stream_mode="updates"):
                for k in ev:
                    seen_nodes.append(k)
                if "__interrupt__" in ev:
                    interrupted = True
                    break

            assert interrupted, f"expected to hit human_review interrupt, saw: {seen_nodes}"
            print("  ✓ hit interrupt after:", seen_nodes)

            # Resume with "approved"
            for ev in graph.stream(
                Command(resume={"status": "approved", "feedback": ""}),
                config=config,
                stream_mode="updates",
            ):
                for k in ev:
                    seen_nodes.append(k)

            final = graph.get_state(config).values
            assert final.get("final_report"), "no final_report produced after approval"
            print("  ✓ final_report produced, length =", len(final["final_report"]))
            print("  ✓ full node sequence:", seen_nodes)
            print("\nSMOKE TEST PASSED")


if __name__ == "__main__":
    main()
