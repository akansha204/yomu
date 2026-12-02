from repo_agent.tools.scanner import scan_source_code


def test_scanner_returns_location_and_evidence() -> None:
    findings = scan_source_code(
        "worker.go",
        "package worker\nfunc run() {\n  time.Sleep(time.Second)\n}\n",
    )
    sleep = next(item for item in findings if item["rule_id"] == "GO003")
    assert sleep["file_path"] == "worker.go"
    assert sleep["line"] == 3
    assert sleep["evidence"] == "time.Sleep(time.Second)"
    assert sleep["confidence"] == "medium"


def test_scanner_covers_common_go_review_patterns() -> None:
    source = """package main
import "net/http"
func handler() {
    go work()
    http.Get("https://example.com")
    http.ListenAndServe(":8080", nil)
    os.Exit(1)
    cfg := &tls.Config{InsecureSkipVerify: true}
}
"""
    findings = scan_source_code("main.go", source)
    ids = {item["rule_id"] for item in findings}
    assert {"GO004", "GO005", "GO007", "GO011", "GO012"} <= ids
    assert all(item["line"] > 0 and item["evidence"] for item in findings)


def test_scanner_ignores_comments_but_not_string_literals() -> None:
    source = """package main
// time.Sleep(time.Second) is only mentioned here
/*
http.Get("https://example.com")
*/
const note = "time.Sleep is discussed in this string"
time.Sleep(time.Second) // deliberate delay
"""
    findings = scan_source_code("main.go", source)
    assert len(findings) == 1
    assert findings[0]["rule_id"] == "GO003"
    assert findings[0]["line"] == 7


def test_scanner_skips_non_go_files() -> None:
    assert scan_source_code("README.md", "time.Sleep(time.Second)") == []


def test_scanner_does_not_match_unrelated_identifiers() -> None:
    findings = scan_source_code("example.go", "package example\nfunc background() {}\n")
    assert findings == []
