from typing import TypedDict

from .schemas import AnalysisReport, Plan


class AgentState(TypedDict, total=False):
    goal: str
    repo_url: str
    owner: str
    repo: str
    metadata: dict
    tree: list[str]
    selected_files: list[str]
    source_files: list[dict]
    plan: Plan
    completed_steps: list[str]
    tool_results: list[dict]
    findings: list[dict]
    errors: list[str]
    recovery_events: list[str]
    replan_count: int
    excluded_paths: list[str]
    steps: list[dict]
    report: AnalysisReport
