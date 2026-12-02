# Design notes

## Decisions

- **Python and LangGraph:** Python gives concise API and schema code. LangGraph represents the run as explicit nodes and edges over shared typed state, making planning, execution, and recovery traceable.
- **Plan then execute:** The model creates a validated plan before repository access. After retrieving the tree, it chooses up to five relevant files from actual repository paths. A fixed upper bound limits API calls and prompt size.
- **Tools do the work:** GitHub API reads and deterministic scans are ordinary Python functions. The model selects and interprets; application code performs network I/O, checks results, and records outcomes.
- **Evidence first:** Findings carry a file path, line, and exact source snippet. Static rules are labelled as heuristics; a match is not treated as proof of a defect.
- **Recovery:** Transient GitHub responses get bounded exponential retries. Source reads have a raw-content fallback. If all selected files fail, the planner gets one re-selection attempt. A report-generation failure falls back to a partial deterministic report.
- **No dataset or training:** The agent gathers public repository data at run time. Synthetic goals and mocked HTTP responses exercise expected and failure paths.

## Limitations

The source scanner applies evidence-producing Go heuristics for context lifetime, HTTP client/server defaults, goroutine and lock review, file and stream handling, process exits, TLS verification, randomness, panic paths, and direct console output. It ignores comments, limits findings to `.go` files, and includes a stable rule ID and confidence label. These checks are review leads, not confirmed defects or a replacement for `go vet`, `staticcheck`, `govulncheck`, or tests; repository code is never executed. Model output can still miss issues or overstate implications, so each finding needs human review. The agent caps the tree and source size and reads at most five files per selection. It currently reviews public GitHub repositories only.

## With more time

Add language-aware analyzers, richer test coverage against repositories with known issues, a second independent evidence-validation pass, checkpoint persistence for resuming interrupted runs, and provider-specific model evaluation. Measure precision and recall on a small labelled set rather than relying only on anecdotal runs.
