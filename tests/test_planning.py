from __future__ import annotations

import pytest

from repo_agent.agent.graph import build_graph
from repo_agent.agent.planning import PLAN_STAGES, fallback_plan, validate_plan
from repo_agent.schemas import AnalysisReport, FileSelection

GOAL = "Review concurrency and cancellation behavior"


def adaptive_plan() -> dict:
    plan = fallback_plan(GOAL).model_dump()
    plan["steps"][2]["description"] = "Select paths relevant to concurrency and cancellation"
    plan["steps"][2]["rationale"] = "Prioritize source that may explain goroutine lifetime."
    return plan


def test_valid_goal_adaptive_plan_keeps_canonical_execution_contract() -> None:
    plan = validate_plan(adaptive_plan(), GOAL)
    assert tuple((step.tool, step.target) for step in plan.steps) == PLAN_STAGES
    assert "concurrency" in plan.steps[2].description


@pytest.mark.parametrize(
    "mutation",
    [
        lambda plan: plan["steps"][1].update(tool="run_shell"),
        lambda plan: plan["steps"][2].update(target="src/guessed.go"),
        lambda plan: plan["steps"].reverse(),
        lambda plan: plan["steps"][2].update(description="Select src/guessed.go for cancellation"),
        lambda plan: plan["steps"][1].update(description="Identify all files and directories"),
        lambda plan: plan["steps"][3].update(description="Select up to five candidate Go paths"),
        lambda plan: plan["steps"][4].update(rationale="Search directories for Go files"),
        lambda plan: plan["steps"][4].update(description="Locate cancellation logic"),
        lambda plan: plan["steps"][4].update(description="Scan repository directories"),
        lambda plan: plan["steps"][1].update(description="Fetch bounded file paths"),
    ],
)
def test_invalid_plans_are_rejected(mutation) -> None:
    candidate = adaptive_plan()
    mutation(candidate)
    with pytest.raises((ValueError, TypeError)):
        validate_plan(candidate, GOAL)


class FakeRunnable:
    def __init__(self, response):
        self.response = response
        self.prompts = []

    async def ainvoke(self, messages):
        self.prompts.append(messages)
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


class FakeModel:
    def __init__(self, plan_response, selected_paths=None):
        self.structured_calls = []
        self.plan = FakeRunnable(plan_response)
        self.selection = FakeRunnable(
            FileSelection(paths=selected_paths or ["main.go"], rationale="Relevant source file")
        )
        self.report = FakeRunnable(
            AnalysisReport(
                repository="owner/repo",
                goal=GOAL,
                status="complete",
                summary="Reviewed available source.",
            )
        )

    def with_structured_output(self, schema, **kwargs):
        self.structured_calls.append((schema.__name__, kwargs))
        return {
            "Plan": self.plan,
            "FileSelection": self.selection,
            "AnalysisReport": self.report,
        }[schema.__name__]


class FakeGroqModel(FakeModel):
    pass


FakeGroqModel.__module__ = "langchain_groq.chat_models"


class FakeGitHub:
    def __init__(self):
        self.calls = []

    def parse_repo_url(self, url):
        self.calls.append("parse_repo_url")
        return "owner", "repo"

    async def get_repo_metadata(self, owner, repo):
        self.calls.append("get_repo_metadata")
        return {"full_name": "owner/repo", "default_branch": "main", "language": "Go"}

    async def get_repo_tree(self, owner, repo, branch):
        self.calls.append("get_repo_tree")
        return ["main.go", "other.go"]

    async def read_repo_file(self, owner, repo, branch, path):
        self.calls.append(("read_repo_file", path))
        return {"path": path, "source": "package main\n", "retrieval": "github_contents_api"}


def initial_state():
    return {"goal": GOAL, "repo_url": "https://github.com/owner/repo"}


@pytest.mark.asyncio
async def test_graph_shows_adaptive_plan_before_repository_access() -> None:
    model = FakeModel(adaptive_plan())
    github = FakeGitHub()
    app = build_graph(model, github)
    events = app.astream(initial_state(), stream_mode="updates")
    first = await anext(events)
    assert list(first) == ["plan"]
    assert github.calls == []
    assert "concurrency" in first["plan"]["plan"].steps[2].description
    prompt = model.plan.prompts[0]
    assert "Canonical plan (JSON)" in prompt[1].content
    assert "Plan JSON schema" in prompt[1].content
    assert "Only the select_repo_files description" in prompt[0].content
    assert "hypothetical filenames" in prompt[0].content
    assert model.structured_calls == [
        ("Plan", {}),
        ("FileSelection", {}),
        ("AnalysisReport", {}),
    ]
    nodes = ["plan"]
    async for event in events:
        nodes.extend(event)
    assert nodes == [
        "plan",
        "metadata",
        "tree",
        "select_repo_files",
        "read_files",
        "scan",
        "report",
    ]
    assert github.calls == [
        "parse_repo_url",
        "get_repo_metadata",
        "get_repo_tree",
        ("read_repo_file", "main.go"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mutation",
    [
        lambda plan: plan["steps"][0].update(tool="run_shell"),
        lambda plan: plan["steps"][2].update(target="src/guessed.go"),
        lambda plan: plan["steps"].reverse(),
        lambda plan: plan["steps"][2].update(description="Select src/guessed.go for cancellation"),
        lambda plan: plan["steps"][1].update(description="Identify all files and directories"),
        lambda plan: plan["steps"][3].update(description="Select up to five candidate Go paths"),
        lambda plan: plan["steps"][4].update(description="Locate cancellation logic"),
        lambda plan: plan["steps"][4].update(description="Scan repository directories"),
    ],
)
async def test_graph_uses_truthful_fallback_plan(mutation) -> None:
    candidate = adaptive_plan()
    mutation(candidate)
    model = FakeModel(candidate)
    github = FakeGitHub()
    app = build_graph(model, github)
    events = app.astream(initial_state(), stream_mode="updates")
    first = await anext(events)
    assert first["plan"]["steps"][-1]["status"] == "fallback"
    assert first["plan"]["plan"] == fallback_plan(GOAL)
    assert github.calls == []
    async for _ in events:
        pass
    assert ("read_repo_file", "main.go") in github.calls


@pytest.mark.asyncio
async def test_groq_uses_json_mode_only_for_planner() -> None:
    model = FakeGroqModel(adaptive_plan())
    github = FakeGitHub()
    app = build_graph(model, github)
    assert model.structured_calls == [
        ("Plan", {"method": "json_mode"}),
        ("FileSelection", {}),
        ("AnalysisReport", {}),
    ]
    result = await app.ainvoke(initial_state())
    assert result["steps"][0]["status"] == "ok"


@pytest.mark.asyncio
async def test_graph_falls_back_when_model_unavailable() -> None:
    model = FakeModel(RuntimeError("model unavailable"))
    github = FakeGitHub()
    result = await build_graph(model, github).ainvoke(initial_state())
    assert result["plan"] == fallback_plan(GOAL)
    assert result["steps"][0]["status"] == "fallback"


@pytest.mark.asyncio
async def test_graph_only_reads_paths_validated_against_tree() -> None:
    model = FakeModel(adaptive_plan(), selected_paths=["invented.go", "other.go"])
    github = FakeGitHub()
    result = await build_graph(model, github).ainvoke(initial_state())
    assert result["selected_files"] == ["other.go"]
    assert ("read_repo_file", "other.go") in github.calls
    assert ("read_repo_file", "invented.go") not in github.calls
