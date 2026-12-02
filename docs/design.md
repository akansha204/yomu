# Design write-up

## Goal and approach

Repo Agent reviews a public GitHub repository for a user-supplied goal and returns a structured report with source evidence. It uses Python for API access, validation, scanning, and recovery; LangGraph coordinates those steps through typed shared state. A chat model proposes the visible plan, selects files from the fetched tree, and summarizes validated scan results.

The plan is shown before repository tools run. Its operations and targets follow the graph’s fixed workflow, while the file-selection rationale can adapt to the goal. Python validates model output and uses a canonical plan if validation or generation fails. File selection is a separate step after tree retrieval, so the model can only choose paths that exist in that repository tree. The tree is capped at 1,500 paths and each selection at five files to bound API and prompt use.

## Evidence and recovery

The scanner applies deterministic Go heuristics and emits exact file, line, and source evidence. Findings are review leads, not confirmed defects. Before reporting, Python accepts a model finding only when its path, line, and evidence match a scanner record and the evidence remains at that source line. Invalid claims are removed and the report is marked partial. If report generation fails, the agent produces a partial report from scanner evidence.

GitHub reads retry transient network errors and selected server or rate-limit responses up to three attempts per endpoint. Source reads then try `raw.githubusercontent.com` if the Contents API fails. If every selected file fails, the graph allows one re-selection with failed paths excluded; a second failure produces a partial report. Earlier state and recovery events remain in the JSON execution trace.

## Limits and next steps

The scanner currently covers selected Go patterns, ignores comments, and does not execute repository code. It can miss defects and may flag code that is safe in context. It is not a substitute for `go vet`, `staticcheck`, `govulncheck`, or project tests. The agent currently supports public GitHub repositories and reads at most five files per selection.

With more time, I would add language-aware analyzers, evaluate precision and recall on labeled repositories with known issues, and add checkpoint persistence for interrupted runs. The current tests combine mocked HTTP behavior for controlled failure cases with live Pony repository runs; injected failures originate in the agent, while repository content is fetched from GitHub.
