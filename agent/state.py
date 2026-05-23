from __future__ import annotations

from typing import Annotated, Optional, TypedDict

from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


class FileSummary(BaseModel):
    path: str
    kind: str = Field(description="One of: code, log, csv, paper, readme, config, other")
    bytes: int
    snippet: str = Field(default="", description="First few hundred chars")


class ExperimentTable(BaseModel):
    source_file: str
    columns: list[str]
    n_rows: int
    summary_stats: dict = Field(default_factory=dict)
    detected_metrics: list[str] = Field(default_factory=list)


class PaperClaim(BaseModel):
    claim: str
    quoted_from: str = Field(default="", description="Verbatim sentence from the source")
    metric: Optional[str] = None
    reported_value: Optional[str] = None


class Evidence(BaseModel):
    claim: str
    supporting_file: Optional[str] = None
    evidence_found: bool
    confidence: float = Field(ge=0.0, le=1.0)
    notes: str = ""


class Issue(BaseModel):
    severity: str = Field(description="low | medium | high | critical")
    category: str = Field(
        description="reward_hacking | unfair_baseline | missing_ablation | "
        "unstable_training | unsupported_claim | data_leakage | other"
    )
    description: str
    supporting_file: Optional[str] = None
    suggested_fix: str = ""


class CriticVerdict(BaseModel):
    needs_more_work: bool
    reason: str = ""
    missing_aspects: list[str] = Field(default_factory=list)


class AgentState(TypedDict, total=False):
    # Inputs
    user_request: str
    repo_path: str

    # Planner output
    plan: str
    focus_areas: list[str]

    # Repo reader
    files_found: list[dict]
    repo_summary: str

    # Log analyzer
    experiment_tables: list[dict]
    log_analysis: str

    # Claim checker
    paper_claims: list[dict]
    evidence: list[dict]

    # Reward hacking auditor
    reward_hacking_findings: list[dict]

    # Aggregated issues
    issues: list[dict]

    # Critic / reflection loop
    critic_feedback: str
    critic_iterations: int
    needs_more_work: bool

    # Human-in-the-loop
    human_feedback: Optional[str]
    approval_status: Optional[str]  # "approved" | "edit" | "reject"

    # Final
    final_report: str

    # Messages (for tool-calling node)
    messages: Annotated[list, add_messages]
