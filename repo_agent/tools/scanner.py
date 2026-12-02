"""Deterministic, evidence-producing checks; these are hints, not proof of bugs."""

from __future__ import annotations

import re


RULES: list[tuple[str, str, str, str]] = [
    (
        r"\bcontext\.Background\(\)",
        "Review context lifetime",
        "medium",
        "Check whether this work should inherit cancellation or a deadline from its caller.",
    ),
    (
        r"\btime\.Sleep\(",
        "Fixed sleep in source",
        "low",
        "Consider a timer or context-aware wait if this runs in a request or worker lifecycle.",
    ),
    (
        r"http\.DefaultClient",
        "Default HTTP client",
        "low",
        "Consider a configured client with an explicit timeout and transport settings.",
    ),
    (
        r"\bgo\s+func\s*\(",
        "Unscoped goroutine",
        "medium",
        "Check that the goroutine has a cancellation path and that its lifetime is bounded.",
    ),
]


def scan_source_code(path: str, source: str) -> list[dict[str, str | int]]:
    findings: list[dict[str, str | int]] = []
    for line_number, line in enumerate(source.splitlines(), start=1):
        for pattern, title, severity, recommendation in RULES:
            if re.search(pattern, line):
                findings.append(
                    {
                        "title": title,
                        "severity": severity,
                        "file_path": path,
                        "line": line_number,
                        "evidence": line.strip()[:300],
                        "explanation": (
                            "Static heuristic matched this source line. Verify surrounding code "
                            "before treating it as an issue."
                        ),
                        "recommendation": recommendation,
                    }
                )
    return findings
