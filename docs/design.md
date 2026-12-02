# Design notes

## Decisions

- **Python and LangGraph:** Python gives concise API and schema code. LangGraph represents the run as explicit nodes and edges over shared typed state, making planning, execution, and recovery traceable.
- **Plan then execute:** The model creates a validated plan before repository access. After retrieving the tree, it chooses up to five relevant files from actual repository paths. A fixed upper bound limits API calls and prompt size.
- **Tools do the work:** GitHub API reads and deterministic scans are ordinary Python functions. The model selects and interprets; application code performs network I/O, checks results, and records outcomes.
- **Evidence first:** Findings carry a file path, line, and exact source snippet. Static rules are labelled as heuristics; a match is not treated as proof of a defect.
- **Recovery:** Transient GitHub responses get bounded exponential retries. Source reads have a raw-content fallback. If all selected files fail, the planner gets one re-selection attempt. A report-generation failure falls back to a partial deterministic report.
- **No dataset or training:** The agent gathers public repository data at run time. Synthetic goals and mocked HTTP responses exercise expected and failure paths.

## Limitations

The source checks are intentionally small heuristics, not a full static analyzer. Model output may miss issues or overstate implications, so each finding needs human review. The first implementation caps the tree and source size, reads at most five files per selection, and is strongest on Go concurrency patterns. It reads public GitHub repositories only and does not execute repository code.

## With more time

Add language-aware analyzers, richer test coverage against repositories with known issues, a second independent evidence-validation pass, checkpoint persistence for resuming interrupted runs, and provider-specific model evaluation. Measure precision and recall on a small labelled set rather than relying only on anecdotal runs.
