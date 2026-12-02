import base64

import httpx
import pytest

from repo_agent.tools.github import GitHubToolError, GitHubTools


def test_parse_repo_url() -> None:
    assert GitHubTools.parse_repo_url("https://github.com/golang/go.git") == ("golang", "go")
    with pytest.raises(ValueError):
        GitHubTools.parse_repo_url("https://example.com/not-a-repository")


@pytest.mark.asyncio
async def test_read_uses_contents_api_and_decodes_base64() -> None:
    source = "package main\n"

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "api.github.com"
        return httpx.Response(
            200,
            json={
                "content": base64.b64encode(source.encode()).decode(),
                "encoding": "base64",
            },
        )

    tools = GitHubTools()
    await tools._client.aclose()
    tools._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        result = await tools.read_repo_file("owner", "repo", "main", "main.go")
        assert result == {
            "path": "main.go",
            "source": source,
            "retrieval": "github_contents_api",
            "primary_attempts": 1,
        }
    finally:
        await tools.close()


@pytest.mark.asyncio
async def test_injected_timeout_recovers_through_raw_fallback() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "raw.githubusercontent.com"
        return httpx.Response(200, text="package main\n")

    tools = GitHubTools(fail_first_read=True)
    await tools._client.aclose()
    tools._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        result = await tools.read_repo_file("owner", "repo", "main", "main.go")
        assert result["retrieval"] == "raw_github_fallback"
        assert result["source"] == "package main\n"
        assert result["primary_attempts"] == tools.max_retries + 1
        assert result["fallback_attempts"] == 1
        assert tools._read_failure_injected is True
    finally:
        await tools.close()


@pytest.mark.asyncio
async def test_transient_primary_failure_retries_then_succeeds(monkeypatch) -> None:
    calls = 0

    async def no_wait(_seconds: float) -> None:
        return None

    monkeypatch.setattr("repo_agent.tools.github.asyncio.sleep", no_wait)

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        assert request.url.host == "api.github.com"
        if calls == 1:
            return httpx.Response(503, json={"message": "temporary"})
        return httpx.Response(
            200,
            json={
                "content": base64.b64encode(b"package main\n").decode(),
                "encoding": "base64",
            },
        )

    tools = GitHubTools(max_retries=2)
    await tools._client.aclose()
    tools._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        result = await tools.read_repo_file("owner", "repo", "main", "main.go")
        assert result["retrieval"] == "github_contents_api"
        assert result["primary_attempts"] == 2
        assert calls == 2
    finally:
        await tools.close()


@pytest.mark.asyncio
async def test_non_retryable_primary_error_falls_back_without_retries() -> None:
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request.url.host)
        if request.url.host == "api.github.com":
            return httpx.Response(404, json={"message": "not found"})
        return httpx.Response(200, text="package main\n")

    tools = GitHubTools(max_retries=3)
    await tools._client.aclose()
    tools._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        result = await tools.read_repo_file("owner", "repo", "main", "main.go")
        assert result["retrieval"] == "raw_github_fallback"
        assert result["primary_attempts"] == 1
        assert result["fallback_attempts"] == 1
        assert requests == ["api.github.com", "raw.githubusercontent.com"]
    finally:
        await tools.close()


@pytest.mark.asyncio
async def test_primary_and_fallback_failure_returns_bounded_error() -> None:
    # This case is injected, so the primary retry loop does not sleep or call the transport.
    requests = 0
    tools = GitHubTools(fail_first_read=True, max_retries=2)
    await tools._client.aclose()

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        return httpx.Response(503, text="unavailable")

    tools._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(GitHubToolError, match="primary and raw fallback failed"):
            await tools.read_repo_file("owner", "repo", "main", "main.go")
        assert tools._read_failure_injected is True
        assert requests == tools.max_retries + 1
    finally:
        await tools.close()


@pytest.mark.asyncio
async def test_transient_raw_fallback_failure_retries_then_succeeds(monkeypatch) -> None:
    calls = 0

    async def no_wait(_seconds: float) -> None:
        return None

    monkeypatch.setattr("repo_agent.tools.github.asyncio.sleep", no_wait)

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        assert request.url.host == "raw.githubusercontent.com"
        if calls == 1:
            return httpx.Response(503, text="temporary")
        return httpx.Response(200, text="package main\n")

    tools = GitHubTools(fail_first_read=True, max_retries=2)
    await tools._client.aclose()
    tools._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        result = await tools.read_repo_file("owner", "repo", "main", "main.go")
        assert result["retrieval"] == "raw_github_fallback"
        assert result["primary_attempts"] == 3
        assert result["fallback_attempts"] == 2
        assert calls == 2
    finally:
        await tools.close()
