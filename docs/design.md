# Design notes

## Decisions

- **Python and LangGraph:** Python gives concise API and schema code. LangGraph represents the run as explicit nodes and edges over shared typed state, making planning, execution, and recovery traceable.
- **Plan then execute:** The model receives a canonical five-stage plan before repository access and may adapt only the file-selection description and rationale to the goal. Python checks the fixed stages, operation order, and targets, then falls back to the canonical plan when model output is invalid or unavailable. No plan step can name a file before the tree is fetched. The tree tool returns at most 1500 file paths. A separate model step chooses up to five relevant paths from that list; Python validates them before source reads. The scanner then applies generic deterministic Go heuristics to successfully read text. These bounds limit API calls and prompt size.
- **Tools do the work:** GitHub API reads and deterministic scans are ordinary Python functions. The model selects and interprets; application code performs network I/O, checks results, and records outcomes.
- **Evidence first:** Findings carry a file path, line, and exact source snippet. Static rules are labelled as heuristics; a match is not treated as proof of a defect.
- **Report validation:** Model findings are kept only when file path, line, and evidence exactly match a deterministic scanner record and the snippet is still present at that source line. Rejected claims are reported as a limitation and downgrade a previously complete report to partial. Execution JSON records completed operations, selection/exclusion paths, replans, tool attempts, recovery events, and final status.
- **Recovery:** Transient GitHub Contents API and raw-content responses get at most two exponential-backoff retries (three attempts total); non-retryable HTTP statuses move directly to fallback or an error. A source read falls back to `raw.githubusercontent.com`, and execution logs record attempts for each endpoint. If every selected file fails, the planner gets one re-selection attempt with failed paths excluded. Earlier state is retained, and a second all-file failure returns a partial report. A report-generation failure also falls back to a partial deterministic report with bounded error detail. The CLI can inject repeated primary-read timeouts to demonstrate retry exhaustion and raw fallback.
- **No dataset or training:** The agent gathers public repository data at run time. Synthetic goals and mocked HTTP responses exercise expected and failure paths.

## Limitations

The source scanner applies evidence-producing Go heuristics for context lifetime, HTTP client/server defaults, goroutine and lock review, file and stream handling, process exits, TLS verification, randomness, panic paths, and direct console output. It ignores comments, limits findings to `.go` files, and includes a stable rule ID and confidence label. These checks are review leads, not confirmed defects or a replacement for `go vet`, `staticcheck`, `govulncheck`, or tests; repository code is never executed. Model output can still miss issues or overstate implications, so each finding needs human review. The agent caps the tree and source size and reads at most five files per selection. It currently reviews public GitHub repositories only.

## With more time

Add language-aware analyzers, richer test coverage against repositories with known issues, a second independent evidence-validation pass, checkpoint persistence for resuming interrupted runs, and provider-specific model evaluation. Measure precision and recall on a small labelled set rather than relying only on anecdotal runs.
