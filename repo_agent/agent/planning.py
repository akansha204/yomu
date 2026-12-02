"""Validate the visible, pre-tree plan against the graph's actual workflow."""

from __future__ import annotations

import re

from pydantic import BaseModel

from ..schemas import Plan, PlanStep

PLAN_STAGES = (
    ("get_repo_metadata", "repository URL"),
    ("get_repo_tree", "default branch from repository metadata"),
    ("select_repo_files", "up to 1500 file paths returned by the repository tree"),
    ("read_repo_file", "up to five paths selected from the repository tree"),
    ("scan_source_code", "successfully read Go source files"),
)

# The tree has not been fetched when the plan is shown. Do not present a guessed
# filename as a known repository file, including in narrative fields.
_FILE_REFERENCE = re.compile(
    r"(?:\b[\w.-]+/)+[\w.-]+|\b[\w.-]+\.(?:go|py|js|jsx|ts|tsx|java|rs|c|cc|cpp|h|"
    r"hpp|cs|rb|php|sh|yaml|yml|json|toml|xml|md)\b",
    re.IGNORECASE,
)
_SCAN_DIRECTORY_CLAIM = re.compile(
    r"\b(?:search|locate|discover|find|crawl|traverse|enumerate)\b|"
    r"\bscan\b.{0,50}\b(?:directories|directory|folders|folder|file paths|tree|repository files)\b",
    re.IGNORECASE,
)
_TREE_OVERCLAIM = re.compile(
    r"\b(?:directories|directory|folders|folder)\b|"
    r"\b(?:all|every|complete|entire)\b.{0,30}\bfiles\b",
    re.IGNORECASE,
)
_READ_SELECTION_CLAIM = re.compile(
    r"\b(?:select|choose|identify|find|locate|rank|pick)\b", re.IGNORECASE
)


def validate_plan(candidate: object, goal: str) -> Plan:
    """Accept goal-specific selection prose only when actions match the graph."""
    raw = candidate.model_dump() if isinstance(candidate, BaseModel) else candidate
    plan = Plan.model_validate(raw)
    if plan.goal != goal:
        raise ValueError("Plan goal differs from the requested goal")
    if tuple((step.tool, step.target) for step in plan.steps) != PLAN_STAGES:
        raise ValueError("Plan tool order or target differs from the executable workflow")
    for step in plan.steps:
        if _FILE_REFERENCE.search(step.description) or _FILE_REFERENCE.search(step.rationale):
            raise ValueError("Plan names a file before the repository tree is available")
    tree_step = plan.steps[1]
    if _TREE_OVERCLAIM.search(f"{tree_step.description} {tree_step.rationale}"):
        raise ValueError("Tree fetch returns a bounded list of file paths, not all entries")
    read_step = plan.steps[3]
    if _READ_SELECTION_CLAIM.search(f"{read_step.description} {read_step.rationale}"):
        raise ValueError("File selection is a separate stage before source reads")
    scan_step = plan.steps[-1]
    if _SCAN_DIRECTORY_CLAIM.search(f"{scan_step.description} {scan_step.rationale}"):
        raise ValueError("Source scanner only applies deterministic Go heuristics to read text")
    canonical = fallback_plan(goal)
    for index in (0, 1, 3, 4):
        if (
            plan.steps[index].description != canonical.steps[index].description
            or plan.steps[index].rationale != canonical.steps[index].rationale
        ):
            raise ValueError("Fixed workflow stages must use canonical descriptions and rationales")
    return plan


def fallback_plan(goal: str) -> Plan:
    """A truthful plan when structured model planning is unavailable or invalid."""
    return Plan(
        goal=goal,
        steps=[
            PlanStep(
                description="Fetch repository metadata",
                tool="get_repo_metadata",
                target=PLAN_STAGES[0][1],
                rationale="Identify the repository and its default branch for later reads.",
            ),
            PlanStep(
                description="Fetch up to 1500 file paths from the default branch",
                tool="get_repo_tree",
                target=PLAN_STAGES[1][1],
                rationale="Provide a bounded set of real file paths for selection.",
            ),
            PlanStep(
                description="Select up to five relevant paths from the fetched tree",
                tool="select_repo_files",
                target=PLAN_STAGES[2][1],
                rationale="Use the analysis goal to choose paths that the tree actually returned.",
            ),
            PlanStep(
                description="Read up to five selected repository files",
                tool="read_repo_file",
                target=PLAN_STAGES[3][1],
                rationale="Retrieve source text at the selected and validated paths.",
            ),
            PlanStep(
                description="If reads succeed, apply static heuristics to Go source",
                tool="scan_source_code",
                target=PLAN_STAGES[4][1],
                rationale="Collect review leads from source text that was successfully read.",
            ),
        ],
    )
