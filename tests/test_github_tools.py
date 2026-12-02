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
    finally:
        await tools.close()
