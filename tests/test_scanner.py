from repo_agent.tools.scanner import scan_source_code


def test_scanner_returns_location_and_evidence() -> None:
    findings = scan_source_code(
        "worker.go",
        "package worker\nfunc run() {\n  time.Sleep(time.Second)\n}\n",
    )
    assert len(findings) == 1
    assert findings[0]["file_path"] == "worker.go"
    assert findings[0]["line"] == 3
    assert findings[0]["evidence"] == "time.Sleep(time.Second)"
