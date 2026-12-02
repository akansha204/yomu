# Architecture

```mermaid
flowchart TD
    A[User goal + GitHub URL] --> B[LLM planner]
    B --> C[Visible plan]
    C --> D[GitHub metadata + tree tools]
    D --> E[LLM selects relevant files]
    E --> F[GitHub contents API]
    F -->|timeout / API failure| G[Bounded retry + raw file fallback]
    G -->|all selected files fail| H[One replan with other paths]
    F --> I[Deterministic source scan]
    G --> I
    H --> E
    I --> J[LLM evidence-based report]
    J --> K[Markdown report + JSON trace]
    D -->|metadata/tree failure| J
```

LangGraph carries a typed `AgentState` through nodes. Each node returns a partial state update. The graph edges make execution order and recovery routing visible. The GitHub tools are read-only; analysis results are persisted locally under `reports/`.
