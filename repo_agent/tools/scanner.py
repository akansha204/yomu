"""Lightweight Go source heuristics that report review leads with exact evidence.

These rules intentionally avoid claiming to prove defects. Use gofmt, go vet,
staticcheck, govulncheck, and tests for authoritative repository checks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Rule:
    rule_id: str
    pattern: re.Pattern[str]
    title: str
    severity: str
    explanation: str
    recommendation: str
    confidence: str = "medium"


def _rule(
    rule_id: str,
    pattern: str,
    title: str,
    severity: str,
    explanation: str,
    recommendation: str,
    confidence: str = "medium",
) -> Rule:
    return Rule(
        rule_id,
        re.compile(pattern),
        title,
        severity,
        explanation,
        recommendation,
        confidence,
    )


# Patterns are scoped to recognizable Go syntax. They are review hints, not AST
# checks; keeping each rule narrow makes evidence and false positives inspectable.
RULES: tuple[Rule, ...] = (
    _rule(
        "GO001",
        r"\bcontext\.Background\s*\(\)",
        "Background context used",
        "low",
        "A Background context has no cancellation or deadline and can detach work from its caller.",
        "For request- or job-scoped work, consider propagating the caller context.",
    ),
    _rule(
        "GO002",
        r"\bcontext\.TODO\s*\(\)",
        "TODO context remains",
        "low",
        "context.TODO commonly marks a context decision that has not yet been made.",
        "Confirm this is intentional; use a caller context or Background at a true process root.",
    ),
    _rule(
        "GO003",
        r"\btime\.Sleep\s*\(",
        "Uninterruptible sleep",
        "low",
        "time.Sleep cannot stop early when a request or worker is cancelled.",
        "For cancellable work, use a timer selected against ctx.Done().",
    ),
    _rule(
        "GO004",
        r"\bhttp\.DefaultClient\b|\bhttp\.Get\s*\(",
        "Default HTTP client",
        "medium",
        "The package default client has no timeout; a request can wait indefinitely.",
        "Use a configured http.Client with a timeout and request-scoped context.",
        "high",
    ),
    _rule(
        "GO005",
        r"\bhttp\.ListenAndServe\s*\([^\n]*,\s*nil\s*\)",
        "HTTP server without explicit timeouts",
        "medium",
        "ListenAndServe with a nil handler uses the default server, which has no read/write/idle timeouts.",
        "Construct http.Server with appropriate timeouts and a deliberate handler.",
    ),
    _rule(
        "GO006",
        r"\bcontext\.With(?:Cancel|Timeout|Deadline)\s*\(",
        "Context cancellation function to review",
        "low",
        "Creating a derived context returns a cancellation function that must be called to release resources.",
        "Check that the returned cancel function is called on every path, commonly with defer.",
    ),
    _rule(
        "GO007",
        r"\bgo\s+(?:func\s*\(|[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*\s*\()",
        "Goroutine lifecycle to review",
        "low",
        "A goroutine is launched; this line alone cannot show whether it terminates or is synchronized.",
        "Verify cancellation, completion signaling, shared-state synchronization, and error handling.",
    ),
    _rule(
        "GO008",
        r"\b(?:sync\.Mutex|sync\.RWMutex)\b",
        "Manual lock usage to review",
        "low",
        "Manual locking can deadlock or leave state unlocked on an early return or panic.",
        "Review lock/unlock pairing and critical-section scope; prefer defer Unlock after Lock.",
    ),
    _rule(
        "GO009",
        r"\b(?:os\.ReadFile|os\.WriteFile|ioutil\.ReadFile|ioutil\.WriteFile)\s*\(",
        "Whole-file I/O to review",
        "low",
        "Whole-file reads and writes allocate or process the full file in memory.",
        "Confirm file size is bounded; stream large or untrusted files where practical.",
    ),
    _rule(
        "GO010",
        r"\b(?:os\.Open|os\.Create)\s*\(",
        "File handle lifecycle to review",
        "low",
        "Opening a file requires closing it on all paths to avoid descriptor leaks.",
        "Check the error and close the returned file, generally with defer after a successful open.",
    ),
    _rule(
        "GO011",
        r"\b(?:log\.Fatal(?:f|ln)?|os\.Exit)\s*\(",
        "Process exit in code path",
        "medium",
        "Immediate process exit skips deferred cleanup and is usually unsuitable in libraries or workers.",
        "Return the error to the caller; reserve process exit for the CLI boundary.",
        "high",
    ),
    _rule(
        "GO012",
        r"\b(?:InsecureSkipVerify\s*:\s*true|tls\.InsecureSkipVerify\s*=\s*true)",
        "TLS certificate verification disabled",
        "high",
        "Disabling certificate verification permits untrusted certificates and weakens server authentication.",
        "Keep verification enabled; configure a trusted CA or explicit verification policy instead.",
        "high",
    ),
    _rule(
        "GO013",
        r"\b(?:math/rand|math/rand/v2)\b",
        "Non-cryptographic randomness imported",
        "low",
        "math/rand is predictable and is not suitable for secrets, tokens, or security decisions.",
        "If values are security-sensitive, use crypto/rand; otherwise this may be appropriate.",
    ),
    _rule(
        "GO014",
        r"\b(?:panic\s*\(|Must[A-Z]\w*\s*\()",
        "Panic or Must-style failure path",
        "low",
        "This call may panic on an error condition rather than returning an error to the caller.",
        "Check whether failure is truly unrecoverable at this boundary; prefer explicit error handling.",
    ),
    _rule(
        "GO015",
        r"\b(?:ioutil\.ReadAll|io\.ReadAll)\s*\(",
        "Unbounded stream read",
        "low",
        "ReadAll consumes the stream before returning and may use unbounded memory for large input.",
        "Bound untrusted input with io.LimitReader or stream it incrementally.",
    ),
    _rule(
        "GO016",
        r"\b(?:fmt\.Print(?:f|ln)?|print|println)\s*\(",
        "Direct console output",
        "low",
        "Direct stdout/stderr output can bypass structured logging and make libraries noisy.",
        "Use an injected logger or return data to the caller when this is library or service code.",
    ),
)

_GO_SUFFIXES = (".go",)


def _without_comments(line: str, in_block_comment: bool) -> tuple[str, bool]:
    """Remove // and /* */ comments while preserving quoted strings and raw strings."""
    out: list[str] = []
    i = 0
    quote: str | None = None
    escaped = False
    while i < len(line):
        if in_block_comment:
            end = line.find("*/", i)
            if end < 0:
                return "".join(out), True
            i = end + 2
            in_block_comment = False
            continue
        char = line[i]
        if quote:
            out.append(char)
            if quote == '"' and char == "\\" and not escaped:
                escaped = True
            elif char == quote and not escaped:
                quote = None
            else:
                escaped = False
            i += 1
            continue
        if line.startswith("//", i):
            break
        if line.startswith("/*", i):
            in_block_comment = True
            i += 2
            continue
        if char in ('"', "'", "`"):
            quote = char
        out.append(char)
        i += 1
    return "".join(out), in_block_comment


def scan_source_code(path: str, source: str) -> list[dict[str, str | int]]:
    """Return evidence-backed Go review hints for a single source file.

    Non-Go paths are ignored. Findings include stable rule IDs and confidence so
    callers can present heuristics without implying they are confirmed defects.
    """
    if not path.lower().endswith(_GO_SUFFIXES):
        return []

    findings: list[dict[str, str | int]] = []
    in_block_comment = False
    for line_number, original_line in enumerate(source.splitlines(), start=1):
        code, in_block_comment = _without_comments(original_line, in_block_comment)
        for rule in RULES:
            match = rule.pattern.search(code)
            if not match:
                continue
            findings.append(
                {
                    "rule_id": rule.rule_id,
                    "title": rule.title,
                    "severity": rule.severity,
                    "confidence": rule.confidence,
                    "file_path": path,
                    "line": line_number,
                    "evidence": original_line.strip()[:300],
                    "explanation": rule.explanation,
                    "recommendation": rule.recommendation,
                }
            )
    return findings
