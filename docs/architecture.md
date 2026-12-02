# Architecture

```mermaid
flowchart TD
    U[User goal and GitHub URL] --> P[Plan node<br/>LLM output validated]
    P --> M[Repository metadata node]
    M --> T[Repository tree node<br/>bounded path list]
    T --> S[File selection node<br/>LLM paths validated against tree]
    S -->|valid paths| R[Read files node]
    S -->|no valid paths| Q[Report node]
    R -->|Contents API retry policy<br/>then raw file fallback| X{Any source files read?}
    X -->|yes| C[Deterministic scan node]
    C --> Q
    X -->|no, replan available| RP[One replan node<br/>exclude failed paths]
    RP --> S
    X -->|no, replan used| Q
    M -->|metadata error fallback| T
    T -->|tree error or empty result| S
    Q -->|LLM report validated against scan evidence<br/>or deterministic partial fallback| O[Markdown report and JSON trace]
```

LangGraph carries typed `AgentState` between nodes; each node returns a partial state update. Retry and raw-content fallback run inside the GitHub read tool. Conditional graph edges route empty selections and failed reads to the appropriate report or one-replan path. GitHub access is read-only, and run artifacts are saved locally under `reports/`.
