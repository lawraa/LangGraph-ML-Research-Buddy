"""Run cli.run() with a stubbed LLM + auto-approval, then inspect trace artifacts.

This exercises the *actual* CLI code path that the user will run, so the trace
files written here are byte-for-byte what `python cli.py ...` would produce.
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cli  # noqa: E402
from agent import llm as llm_module  # noqa: E402
from agent.nodes import (  # noqa: E402
    claim_checker,
    critic,
    final_report,
    log_analyzer,
    planner,
    reward_hacking,
)


class _FakeStructured:
    def __init__(self, schema):
        self.schema = schema

    def invoke(self, _msgs):
        n = self.schema.__name__
        if n == "Plan":
            return self.schema(plan="Stub.", focus_areas=["reward hacking", "single-seed"])
        if n == "_Claims":
            Inner = self.schema.model_fields["claims"].annotation.__args__[0]
            return self.schema(claims=[Inner(claim="100% success", quoted_from="paper.md")])
        if n == "_EvidenceList":
            Inner = self.schema.model_fields["evidence"].annotation.__args__[0]
            return self.schema(
                evidence=[Inner(claim="100% success", evidence_found=True, confidence=0.4, notes="single seed")]
            )
        if n == "_Findings":
            Inner = self.schema.model_fields["findings"].annotation.__args__[0]
            return self.schema(
                findings=[Inner(severity="high", description="Reward explodes; episode_length collapses.")]
            )
        if n == "_Verdict":
            return self.schema(needs_more_work=False, reason="ok")
        raise AssertionError(n)


class _FakeLLM:
    def with_structured_output(self, schema):
        return _FakeStructured(schema)

    def invoke(self, msgs):
        class R:
            content = "## Stub analysis\n- reward looks suspicious\n"

        return R()


def _fake_llm(*a, **kw):
    return _FakeLLM()


def main():
    llm_module._build.cache_clear()
    with patch.object(llm_module, "get_llm", _fake_llm), patch.object(
        planner, "get_llm", _fake_llm
    ), patch.object(log_analyzer, "get_llm", _fake_llm), patch.object(
        claim_checker, "get_llm", _fake_llm
    ), patch.object(reward_hacking, "get_llm", _fake_llm), patch.object(
        critic, "get_llm", _fake_llm
    ), patch.object(final_report, "get_llm", _fake_llm), patch.object(
        cli, "_prompt_human", lambda _payload: {"status": "approved", "feedback": ""}
    ):
        repo = str(Path(__file__).resolve().parents[1] / "sample_data" / "example_experiment")
        cli.run(
            repo=repo,
            request="smoke test",
            thread_id="verify-001",
            db_path=":memory:",
            trace_root=Path("traces"),
        )

    out = Path("traces") / "verify-001"
    print("\n--- traces/verify-001/ contents ---")
    for p in sorted(out.iterdir()):
        print(f"  {p.name}  ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
