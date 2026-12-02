from typing import Literal

from pydantic import BaseModel, Field


class PlanStep(BaseModel):
    description: str = Field(min_length=5, max_length=240)
    tool: Literal[
        "get_repo_metadata", "get_repo_tree", "select_repo_files", "read_repo_file", "scan_source_code"
    ]
    target: str = Field(
        min_length=5,
        max_length=100,
        description="One of the five workflow targets specified in the planner prompt; never a guessed path",
    )
    rationale: str = Field(min_length=5, max_length=300)


class Plan(BaseModel):
    goal: str
    steps: list[PlanStep] = Field(min_length=5, max_length=5)


class FileSelection(BaseModel):
    paths: list[str] = Field(min_length=1, max_length=5)
    rationale: str = Field(min_length=5, max_length=1000)


class Finding(BaseModel):
    title: str
    severity: Literal["low", "medium", "high", "critical"]
    file_path: str
    line: int = Field(ge=1)
    evidence: str
    explanation: str
    recommendation: str


class AnalysisReport(BaseModel):
    repository: str
    goal: str
    status: Literal["complete", "partial", "failed"]
    summary: str
    findings: list[Finding] = Field(default_factory=list, max_length=10)
    limitations: list[str] = Field(default_factory=list, max_length=10)
    recovery_events: list[str] = Field(default_factory=list, max_length=10)
