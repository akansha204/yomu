from __future__ import annotations

import pytest

from repo_agent.agent import model as model_module
from repo_agent.agent.graph import build_graph
from repo_agent.agent.planning import PLAN_STAGES, fallback_plan, validate_plan
from repo_agent.schemas import AnalysisReport, FileSelection, Finding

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
        if isinstance(self.response, list):
            response, *remaining = self.response
            self.response = remaining
            return response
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
    model_name = "openai/gpt-oss-20b"


FakeGroqModel.__module__ = "langchain_groq.chat_models"


class FakeGitHub:
    def __init__(self, tree=None, read_errors=None, tree_error=None, source="package main\n"):
        self.calls = []
        self.tree = ["main.go", "other.go"] if tree is None else tree
        self.read_errors = set(read_errors or [])
        self.tree_error = tree_error
        self.source = source

    def parse_repo_url(self, url):
        self.calls.append("parse_repo_url")
        return "owner", "repo"

    async def get_repo_metadata(self, owner, repo):
        self.calls.append("get_repo_metadata")
        return {"full_name": "owner/repo", "default_branch": "main", "language": "Go"}

    async def get_repo_tree(self, owner, repo, branch):
        self.calls.append("get_repo_tree")
        if self.tree_error:
            raise self.tree_error
        return self.tree

    async def read_repo_file(self, owner, repo, branch, path):
        self.calls.append(("read_repo_file", path))
        if path in self.read_errors:
            raise OSError(f"read failed for {path}")
        return {"path": path, "source": self.source, "retrieval": "github_contents_api"}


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
    selection_prompt = model.selection.prompts[0]
    assert "Do not call tools" in selection_prompt[0].content
    assert "Planning steps:" not in selection_prompt[1].content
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
async def test_groq_gpt_oss_uses_strict_json_schema_for_all_structured_calls() -> None:
    model = FakeGroqModel(adaptive_plan())
    github = FakeGitHub()
    app = build_graph(model, github)
    assert model.structured_calls == [
        ("Plan", {"method": "json_schema", "strict": True}),
        ("FileSelection", {"method": "json_schema", "strict": True}),
        ("AnalysisReport", {"method": "json_schema", "strict": True}),
    ]
    result = await app.ainvoke(initial_state())
    assert result["steps"][0]["status"] == "ok"


def test_groq_gpt_oss_model_uses_hidden_reasoning_format(monkeypatch) -> None:
    captured = {}
    monkeypatch.setenv("CHAT_MODEL", "groq:openai/gpt-oss-20b")

    def fake_init_chat_model(model_name, **kwargs):
        captured["model_name"] = model_name
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(model_module, "init_chat_model", fake_init_chat_model)

    model_module.create_model()

    assert captured == {
        "model_name": "groq:openai/gpt-oss-20b",
        "temperature": 0,
        "reasoning_format": "hidden",
    }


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


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "selection_response",
    [RuntimeError("selection unavailable"), FileSelection(paths=["invented.go"], rationale="No evidence")],
)
async def test_file_selection_failure_routes_to_partial_report(selection_response) -> None:
    model = FakeModel(adaptive_plan())
    model.selection.response = selection_response
    github = FakeGitHub()

    result = await build_graph(model, github).ainvoke(initial_state())

    assert result["report"].status == "partial"
    assert result["selected_files"] == ["main.go", "other.go"]
    assert "select_repo_files" in result["completed_steps"]
    assert "read_repo_file" in result["completed_steps"]
    assert any(isinstance(call, tuple) for call in github.calls)
    selection_step = next(step for step in result["steps"] if step["step"] == "select_repo_files")
    assert selection_step["status"] == "fallback"
    assert len(result["source_files"]) == 2


@pytest.mark.asyncio
async def test_report_prompt_uses_bounded_evidence_instead_of_full_sources() -> None:
    model = FakeModel(adaptive_plan())
    github = FakeGitHub(source="package main\n" + ("// long source line\n" * 1_000))

    await build_graph(model, github).ainvoke(initial_state())

    report_prompt = model.report.prompts[0][1].content
    assert "Read file paths (JSON)" in report_prompt
    assert "long source line" not in report_prompt
    assert "recovery_events" in model.report.prompts[0][0].content
    assert len(report_prompt) < 5_000


@pytest.mark.asyncio
async def test_report_caps_scan_matches_and_discloses_omitted_matches() -> None:
    model = FakeModel(adaptive_plan())
    github = FakeGitHub(source="package main\n" + "func f() { go work() }\n" * 20)

    result = await build_graph(model, github).ainvoke(initial_state())

    assert len(result["findings"]) > 10
    assert "included 10 of" in " ".join(result["report"].limitations).lower()
    assert "matches omitted" in model.report.prompts[0][1].content


@pytest.mark.asyncio
async def test_report_failure_returns_partial_report_with_bounded_error_detail() -> None:
    model = FakeModel(adaptive_plan())
    model.report.response = RuntimeError("provider parse failure " + "x" * 2_000)

    result = await build_graph(model, FakeGitHub()).ainvoke(initial_state())

    assert result["report"].status == "partial"
    failure_detail = next(
        limitation
        for limitation in result["report"].limitations
        if limitation.startswith("Report generation failed:")
    )
    assert len(failure_detail) < 340
    assert failure_detail.endswith("...")
    assert result["steps"][-1]["status"] == "fallback"


@pytest.mark.asyncio
async def test_report_keeps_finding_matching_exact_scanner_evidence() -> None:
    source = "package main\nfunc f() { time.Sleep(time.Second) }\n"
    model = FakeModel(adaptive_plan())
    finding = Finding(
        title="Unbounded sleep in worker",
        severity="low",
        file_path="main.go",
        line=2,
        evidence="func f() { time.Sleep(time.Second) }",
        explanation="The worker blocks for a fixed duration.",
        recommendation="Consider using cancellation-aware waiting.",
    )
    model.report.response.findings = [finding]

    result = await build_graph(model, FakeGitHub(source=source)).ainvoke(initial_state())

    assert result["report"].findings == [finding]
    assert result["report"].status == "complete"


@pytest.mark.asyncio
async def test_report_rejects_real_source_evidence_not_emitted_by_scanner() -> None:
    source = "package main\nfunc f() { time.Sleep(time.Second) }\n"
    model = FakeModel(adaptive_plan())
    model.report.response.findings = [
        Finding(
            title="Unsupported finding",
            severity="low",
            file_path="main.go",
            line=1,
            evidence="package main",
            explanation="This is copied from source but was not a scanner match.",
            recommendation="Review the package declaration.",
        )
    ]

    result = await build_graph(model, FakeGitHub(source=source)).ainvoke(initial_state())

    assert result["report"].findings == []
    assert result["report"].status == "partial"
    assert any("exact scanner evidence" in item for item in result["report"].limitations)


@pytest.mark.asyncio
async def test_file_selection_fallback_prefers_production_go_files() -> None:
    model = FakeModel(adaptive_plan())
    model.selection.response = RuntimeError("selection unavailable")
    github = FakeGitHub(tree=["internal/worker_test.go", "internal/worker.go"])

    result = await build_graph(model, github).ainvoke(initial_state())

    assert result["selected_files"] == ["internal/worker.go"]
    assert ("read_repo_file", "internal/worker_test.go") not in github.calls


@pytest.mark.asyncio
async def test_empty_tree_routes_to_partial_report_without_fake_completions() -> None:
    model = FakeModel(adaptive_plan())
    github = FakeGitHub(tree=[])
    app = build_graph(model, github)
    events = app.astream(initial_state(), stream_mode="updates")
    nodes = []
    async for event in events:
        nodes.extend(event)
    result = await app.ainvoke(initial_state())
    assert nodes == ["plan", "metadata", "tree", "select_repo_files", "report"]
    assert result["report"].status == "partial"
    assert result["completed_steps"] == ["get_repo_metadata", "get_repo_tree"]
    assert "read_repo_file" not in result["completed_steps"]
    assert "scan_source_code" not in result["completed_steps"]


@pytest.mark.asyncio
async def test_failed_read_replans_once_and_preserves_state() -> None:
    model = FakeModel(adaptive_plan())
    model.selection.response = [
        FileSelection(paths=["first.go"], rationale="Inspect first source candidate"),
        FileSelection(paths=["second.go"], rationale="Use remaining source candidate"),
    ]
    github = FakeGitHub(tree=["first.go", "second.go"], read_errors={"first.go"})
    app = build_graph(model, github)
    result = await app.ainvoke(initial_state())

    assert [step["step"] for step in result["steps"]] == [
        "plan",
        "get_repo_metadata",
        "get_repo_tree",
        "select_repo_files",
        "read_repo_file",
        "replan",
        "select_repo_files",
        "read_repo_file",
        "scan_source_code",
        "report",
    ]
    assert result["replan_count"] == 1
    assert [item["path"] for item in result["source_files"]] == ["second.go"]
    assert "Could not read first.go: read failed for first.go" in result["errors"]
    assert any("excluded during one replan" in item for item in result["recovery_events"])
    assert result["completed_steps"].count("read_repo_file") == 1
    assert "scan_source_code" in result["completed_steps"]


@pytest.mark.asyncio
async def test_replan_limit_routes_to_partial_report_after_second_read_failure() -> None:
    model = FakeModel(adaptive_plan())
    model.selection.response = [
        FileSelection(paths=["first.go"], rationale="Inspect first source candidate"),
        FileSelection(paths=["second.go"], rationale="Inspect remaining source candidate"),
    ]
    github = FakeGitHub(
        tree=["first.go", "second.go"], read_errors={"first.go", "second.go"}
    )
    app = build_graph(model, github)
    result = await app.ainvoke(initial_state())

    assert result["replan_count"] == 1
    assert [call for call in github.calls if isinstance(call, tuple)] == [
        ("read_repo_file", "first.go"),
        ("read_repo_file", "second.go"),
    ]
    assert result["report"].status == "partial"
    assert "read_repo_file" not in result["completed_steps"]
    assert "scan_source_code" not in result["completed_steps"]


@pytest.mark.asyncio
async def test_tree_failure_routes_to_report_without_file_selection() -> None:
    model = FakeModel(adaptive_plan())
    github = FakeGitHub(tree_error=OSError("tree unavailable"))
    app = build_graph(model, github)
    result = await app.ainvoke(initial_state())

    assert [step["step"] for step in result["steps"]] == [
        "plan", "get_repo_metadata", "get_repo_tree", "select_repo_files", "report"
    ]
    tree_step = next(step for step in result["steps"] if step["step"] == "get_repo_tree")
    assert tree_step["status"] == "failed"
    assert "get_repo_tree" not in result["completed_steps"]
    assert result["report"].status == "partial"
    assert any("tree unavailable" in error for error in result["errors"])
    assert not any(isinstance(call, tuple) for call in github.calls)
