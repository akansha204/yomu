"""Small, bounded GitHub API client with a raw-content fallback."""

from __future__ import annotations

import asyncio
import base64
import os
import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

import httpx


class GitHubToolError(RuntimeError):
    """A GitHub request failed after the configured recovery attempts."""


@dataclass
class GitHubTools:
    token: str | None = None
    timeout_seconds: float = 8.0
    max_retries: int = 2
    fail_first_read: bool = False

    def __post_init__(self) -> None:
        self.token = self.token or os.getenv("GITHUB_TOKEN")
        self._read_failure_injected = False
        self._client = httpx.AsyncClient(
            timeout=self.timeout_seconds,
            headers={
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
                **({"Authorization": f"Bearer {self.token}"} if self.token else {}),
            },
        )

    async def close(self) -> None:
        await self._client.aclose()

    @staticmethod
    def parse_repo_url(repo_url: str) -> tuple[str, str]:
        match = re.fullmatch(r"https?://github\.com/([^/]+)/([^/#?]+?)/?", repo_url.strip())
        if not match:
            raise ValueError("Expected a GitHub repository URL, e.g. https://github.com/owner/repo")
        owner, repo = match.groups()
        return owner, repo.removesuffix(".git")

    async def _get_json(self, url: str) -> dict[str, Any]:
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = await self._client.get(url)
                if response.status_code in (408, 429, 500, 502, 503, 504):
                    response.raise_for_status()
                response.raise_for_status()
                payload = response.json()
                if not isinstance(payload, dict):
                    raise GitHubToolError("GitHub returned an unexpected JSON shape")
                return payload
            except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as exc:
                last_error = exc
                status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
                retryable = status is None or status in (408, 429, 500, 502, 503, 504)
                if not retryable or attempt >= self.max_retries:
                    break
                await asyncio.sleep(0.15 * (2**attempt))
            except ValueError as exc:
                last_error = exc
                break
        raise GitHubToolError(f"GitHub API request failed: {last_error}") from last_error

    async def get_repo_metadata(self, owner: str, repo: str) -> dict[str, Any]:
        data = await self._get_json(f"https://api.github.com/repos/{owner}/{repo}")
        return {
            "full_name": data.get("full_name", f"{owner}/{repo}"),
            "description": data.get("description"),
            "default_branch": data.get("default_branch", "main"),
            "language": data.get("language"),
            "stars": data.get("stargazers_count", 0),
            "html_url": data.get("html_url", f"https://github.com/{owner}/{repo}"),
        }

    async def get_repo_tree(self, owner: str, repo: str, branch: str) -> list[str]:
        data = await self._get_json(
            f"https://api.github.com/repos/{owner}/{repo}/git/trees/{quote(branch, safe='')}?recursive=1"
        )
        entries = data.get("tree")
        if not isinstance(entries, list):
            raise GitHubToolError("GitHub returned no repository tree")
        paths = [item["path"] for item in entries if item.get("type") == "blob" and "path" in item]
        return paths[:1500]

    async def read_repo_file(self, owner: str, repo: str, branch: str, path: str) -> dict[str, Any]:
        """Read through Contents API, falling back to raw.githubusercontent.com."""
        api_url = (
            f"https://api.github.com/repos/{owner}/{repo}/contents/"
            f"{quote(path, safe='/')}?ref={quote(branch, safe='')}"
        )
        try:
            if self.fail_first_read and not self._read_failure_injected:
                self._read_failure_injected = True
                raise httpx.TimeoutException("Injected timeout for recovery demonstration")
            data = await self._get_json(api_url)
            content = data.get("content")
            if not isinstance(content, str):
                raise GitHubToolError(f"Contents API did not return file content for {path}")
            source = base64.b64decode(content).decode("utf-8", errors="replace")
            return {"path": path, "source": source, "retrieval": "github_contents_api"}
        except (GitHubToolError, httpx.TimeoutException, httpx.TransportError) as primary_error:
            raw_url = f"https://raw.githubusercontent.com/{owner}/{repo}/{quote(branch, safe='')}/{quote(path, safe='/')}"
            try:
                response = await self._client.get(raw_url)
                response.raise_for_status()
                return {"path": path, "source": response.text, "retrieval": "raw_github_fallback"}
            except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as fallback_error:
                raise GitHubToolError(
                    f"Could not read {path}; primary and raw fallback failed: {fallback_error}"
                ) from primary_error
