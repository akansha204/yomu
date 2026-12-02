from __future__ import annotations

import argparse
import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from .agent.graph import build_graph
from .agent.model import create_model
from .tools.github import GitHubTools

console = Console()


def _markdown_report(report) -> str:
    lines = [
        f"# Repository analysis: {report.repository}",
        "",
        f"**Status:** {report.status}  ",
        f"**Goal:** {report.goal}",
        "",
        "## Summary",
        "",
        report.summary,
        "",
        "## Findings",
        "",
    ]
    if not report.findings:
        lines.append("No evidence-backed findings were produced.")
    for item in report.findings:
        lines.extend(
            [
                f"### [{item.severity.upper()}] {item.title}",
                "",
                f"Location: `{item.file_path}:{item.line}`",
                f"Evidence: `{item.evidence}`",
                "",
                item.explanation,
                "",
                f"Recommendation: {item.recommendation}",
                "",
            ]
        )
    if report.limitations:
        lines.extend(["## Limitations", "", *[f"- {item}" for item in report.limitations], ""])
    if report.recovery_events:
        lines.extend(["## Recovery history", "", *[f"- {item}" for item in report.recovery_events], ""])
    return "\n".join(lines)


async def run(repo_url: str, goal: str, fail_first_read: bool) -> int:
    load_dotenv()
    try:
        model = create_model()
    except RuntimeError as exc:
        console.print(f"[red]{exc}[/red]")
        return 2

    github = GitHubTools(fail_first_read=fail_first_read)
    app = build_graph(model, github)
    initial = {
        "goal": goal,
        "repo_url": repo_url,
        "completed_steps": [],
        "tool_results": [],
        "source_files": [],
        "findings": [],
        "errors": [],
        "recovery_events": [],
        "replan_count": 0,
        "excluded_paths": [],
        "steps": [],
    }
    final_state = None
    console.print(Panel(f"[bold]Goal[/bold]\n{goal}\n\n[bold]Repository[/bold]\n{repo_url}", title="Repo Agent"))
    try:
        async for event in app.astream(initial, stream_mode="updates"):
            for node, update in event.items():
                final_state = {**(final_state or initial), **update}
                if node == "plan":
                    table = Table(title="Plan (shown before tool execution)")
                    table.add_column("#", style="cyan", width=3)
                    table.add_column("Step")
                    table.add_column("Operation", style="green")
                    table.add_column("Why")
                    for number, step in enumerate(update["plan"].steps, start=1):
                        table.add_row(str(number), step.description, step.tool, step.rationale)
                    console.print(table)
                elif update.get("steps"):
                    trace = update["steps"][-1]
                    console.print(f"[dim]→ {trace['step']}: {trace.get('status', 'planned')}[/dim]")
        if not final_state or "report" not in final_state:
            console.print("[red]Agent ended without a report.[/red]")
            return 1
        report = final_state["report"]
        console.print(Panel(Markdown(_markdown_report(report)), title=f"Final report · {report.status}"))

        output_dir = Path("reports")
        output_dir.mkdir(exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        slug = report.repository.replace("/", "-")
        (output_dir / f"{stamp}-{slug}.md").write_text(_markdown_report(report), encoding="utf-8")
        log = {
            "goal": goal,
            "repo_url": repo_url,
            "plan": final_state.get("plan").model_dump() if final_state.get("plan") else None,
            "steps": final_state.get("steps", []),
            "completed_steps": final_state.get("completed_steps", []),
            "tool_results": final_state.get("tool_results", []),
            "selected_files": final_state.get("selected_files", []),
            "excluded_paths": final_state.get("excluded_paths", []),
            "replan_count": final_state.get("replan_count", 0),
            "errors": final_state.get("errors", []),
            "recovery_events": final_state.get("recovery_events", []),
            "report": report.model_dump(),
        }
        (output_dir / f"{stamp}-{slug}.json").write_text(
            json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        console.print(f"\n[green]Saved report and execution log in {output_dir}/[/green]")
        return 0 if report.status.lower() == "complete" else 1
    finally:
        await github.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze a public GitHub repository with an agent.")
    parser.add_argument("repo_url", help="Public GitHub URL, e.g. https://github.com/golang/go")
    parser.add_argument(
        "--goal",
        default="Review the repository for potential code quality, concurrency, and architecture issues. Cite exact source evidence and suggest practical improvements.",
        help="High-level analysis goal for the agent.",
    )
    parser.add_argument(
        "--fail-first-read",
        action="store_true",
        help="Exhaust bounded Contents API retries for the first source file, then demonstrate raw fallback.",
    )
    args = parser.parse_args()
    raise SystemExit(asyncio.run(run(args.repo_url, args.goal, args.fail_first_read)))


if __name__ == "__main__":
    main()
