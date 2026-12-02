# Repo Agent

A small agent that investigates a public GitHub repository and produces an evidence-backed code review. 

## Current status

The first end-to-end implementation is in place. It uses a LangGraph plan-and-execute workflow, GitHub API tools, a deterministic evidence-producing scanner, a raw-file fallback, and a partial-report fallback. The assignment does not require model training or a supplied dataset.

## Intended behavior

1. Accept a goal and GitHub repository URL.
2. Generate and show a structured plan before tool execution.
3. Fetch repository metadata and a bounded file tree.
4. Choose relevant files, inspect source, and run deterministic checks.
5. Recover from a transient read failure using bounded retries and a raw-file fallback.
6. Return a structured report with file, line, and source evidence.

Static scan matches are review hints, not confirmed defects. The final report must retain that distinction.

## Setup

Python 3.11 or newer is required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,groq]'
cp .env.example .env
```

Set `GROQ_API_KEY` and `CHAT_MODEL` in `.env`; for example, `CHAT_MODEL=groq:openai/gpt-oss-20b`. The Groq integration is included by the `groq` extra. `GITHUB_TOKEN` is optional for public repositories but increases GitHub API rate limits. Never commit `.env`.

## Configure a model

The default setup uses Groq. To use OpenAI instead, install `python -m pip install -e '.[openai]'`, set `OPENAI_API_KEY`, and set `CHAT_MODEL=openai:<model-name>`. Other LangChain chat providers can be used by installing their official integration and setting the matching provider-qualified `CHAT_MODEL` value.

## Run

```bash
repo-agent https://github.com/owner/repo
repo-agent https://github.com/owner/repo --goal "Focus on goroutine lifecycle and cancellation"
repo-agent https://github.com/owner/repo --fail-first-read
```

Run `repo-agent --help` to see all options. The `--fail-first-read` flag is a demo switch that injects a primary-read timeout so the live raw-file fallback can be observed.

The CLI prints the plan before executing repository tools. Each run saves a Markdown report and JSON execution trace under `reports/` (the directory is ignored by Git).

`--fail-first-read` injects timeouts for all configured attempts on the first file's GitHub Contents API read. The CLI then uses the raw-file endpoint, and the trace records primary and fallback attempt counts. Both endpoints allow at most two retries (three total attempts) for transient network errors and HTTP 408, 429, 500, 502, 503, or 504 responses. The agent preserves earlier state and allows one file-selection replan if every selected file fails; after that it returns a partial report.

## Architecture and design

See the [architecture diagram](docs/architecture.md) and [one-page design write-up](docs/design.md). LangGraph state moves through named nodes, and edges control the next step. The visible plan is validated before it is shown. After fetching a bounded list of file paths, a separate model step selects relevant paths; Python validates those paths and executes source reads and scans. See the [LangGraph graph API](https://docs.langchain.com/oss/python/langgraph/graph-api) and [quickstart](https://docs.langchain.com/oss/python/langgraph/quickstart).

## Evaluation

Run the automated suite with `pytest`. It covers normal execution, transient retry and raw fallback, failed-read replanning and retry limits, report-provider failure, and rejection of model findings that do not exactly match deterministic scanner evidence. Each CLI run writes a JSON trace with the plan, step statuses, completed operations, selected and excluded paths, tool attempts, recovery events, and final report status. Live Pony runs exercise ordinary retrieval, successful replan, and unrecoverable reads; injected failures are local to Yomu.

Three tracked Pony run logs are available in [`examples/`](examples/): [normal completion](examples/normal_run.json), [read recovery after retry exhaustion](examples/recovered_run.json), and [unrecoverable reads with one replan and a partial report](examples/unrecoverable_run.json). The failures in the latter two samples were injected in Yomu; repository metadata/tree and the successfully recovered source reads came from Pony.
