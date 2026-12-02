import json
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def load_example(name: str) -> dict:
    return json.loads((EXAMPLES / name).read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("filename", "status"),
    [
        ("normal_run.json", "complete"),
        ("recovered_run.json", "complete"),
        ("unrecoverable_run.json", "partial"),
    ],
)
def test_sample_run_has_plan_trace_and_structured_report(filename, status) -> None:
    sample = load_example(filename)

    assert sample["plan"]
    assert sample["steps"]
    assert sample["report"]["status"] == status
    assert isinstance(sample["report"]["findings"], list)


def test_recovered_sample_records_fallback_after_retries() -> None:
    sample = load_example("recovered_run.json")
    read_results = [
        item for item in sample["tool_results"] if item.get("tool") == "read_repo_file"
    ]

    assert any(
        item["retrieval"] == "raw_github_fallback" and item["primary_attempts"] == 3
        for item in read_results
    )
    assert any("raw GitHub fallback" in event for event in sample["recovery_events"])


def test_unrecoverable_sample_records_one_replan_and_partial_result() -> None:
    sample = load_example("unrecoverable_run.json")

    assert sample["replan_count"] == 1
    assert sample["source_file_paths"] == []
    assert any(step["step"] == "replan" for step in sample["steps"])
    assert sample["report"]["status"] == "partial"
