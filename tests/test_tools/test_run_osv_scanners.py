# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — OSV scanner regression tests

"""Preserve additional OSV scanner commands and blocking failure decisions."""

from __future__ import annotations

from datetime import date, timedelta
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib


def _repo_root() -> Path:
    """Locate the checkout containing the scanner policy and source."""
    return Path(__file__).resolve().parents[2]


def _load_tool() -> Any:
    """Load the production OSV packet module from the checkout."""
    tool_path = _repo_root() / "tools" / "security_scan" / "run_osv_scanners.py"
    spec = importlib.util.spec_from_file_location("run_osv_scanners", tool_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_manifest_tool() -> Any:
    """Load the scanner catalogue used by the security packet builder."""
    tool_path = _repo_root() / "tools" / "security_scanner_manifest.py"
    spec = importlib.util.spec_from_file_location("security_scanner_manifest", tool_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_manifest_osv_command_uses_packet_runner_and_v2_pin() -> None:
    """Keep the security catalogue bound to the OSV v2 packet entry point."""
    manifest_tool = _load_manifest_tool()
    manifest = manifest_tool.build_scanner_manifest()
    scanners = {scanner["name"]: scanner for scanner in manifest["scanners"]}

    assert scanners["osv-scanner"]["pinned_version"] == "osv-scanner==2.7.0"
    assert scanners["osv-scanner"]["command"] == (
        "python tools/security_scan/run_osv_scanners.py --output-dir security/ci-security-packet"
    )
    input_paths = {entry["path"] for entry in scanners["osv-scanner"]["inputs"]}
    assert "tools/security_scan/osv-scanner.toml" in input_paths


def test_osv_config_has_no_vulnerability_exceptions() -> None:
    """Require the committed OSV configuration to contain no suppressions."""
    config = tomllib.loads(
        (_repo_root() / "tools" / "security_scan" / "osv-scanner.toml").read_text(encoding="utf-8")
    )

    assert config.get("IgnoredVulns", []) == []


def test_semgrep_overrides_remove_mcp_waivers() -> None:
    """Patched scanner dependencies must replace, not coexist with, MCP waivers."""
    config = tomllib.loads(
        (_repo_root() / "tools" / "security_scan" / "osv-scanner.toml").read_text(encoding="utf-8")
    )
    ignored = {entry["id"]: entry for entry in config.get("IgnoredVulns", [])}
    overrides = (_repo_root() / "requirements" / "semgrep-overrides.txt").read_text(
        encoding="utf-8"
    )

    for ghsa in ("GHSA-vj7q-gjh5-988w", "GHSA-jpw9-pfvf-9f58", "GHSA-hvrp-rf83-w775"):
        assert ghsa not in ignored
    assert "click==8.4.2" in overrides
    assert "mcp==1.30.0" in overrides


def test_semgrep_hash_lock_materializes_security_overrides() -> None:
    """The installed scanner lock must not silently ignore its safe overrides."""
    locked = (_repo_root() / "requirements" / "semgrep.txt").read_text(encoding="utf-8")

    assert "click==8.4.2" in locked
    assert "mcp==1.30.0" in locked
    assert "click==8.1.8" not in locked
    assert "mcp==1.23.3" not in locked


def test_runner_writes_osv_report_and_summary(tmp_path: Path) -> None:
    """Retain scanner JSON and bind commands to every supported tracked lock."""
    tool = _load_tool()
    calls: list[list[str]] = []

    def fake_run(
        command: list[str],
        *,
        cwd: Path,
        capture_output: bool,
        text: bool,
        timeout: int,
        check: bool,
    ) -> subprocess.CompletedProcess[str]:
        """Supply the retained scanner response for this process contract."""
        del cwd, capture_output, text, timeout, check
        calls.append(command)
        output_path = Path(command[command.index("--output-file") + 1])
        output_path.write_text(
            json.dumps(
                {
                    "results": [
                        {
                            "packages": [
                                {
                                    "package": {"name": "example", "ecosystem": "PyPI"},
                                    "vulnerabilities": [],
                                }
                            ]
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    summary = tool.run_osv_scanner(
        repo_root=_repo_root(),
        output_dir=tmp_path / "packet",
        run_command=fake_run,
    )

    from tools.security_scan.locked_dependency_inventory import inventory_locks

    expected_locks = [
        value
        for lock in inventory_locks(_repo_root())
        if lock.ecosystem in {"rust", "npm", "go"}
        for value in ("--lockfile", lock.path)
    ]
    assert calls == [
        [
            "osv-scanner",
            "scan",
            "source",
            "--config",
            "tools/security_scan/osv-scanner.toml",
            "--format",
            "json",
            "--all-packages",
            "--all-vulns",
            "--no-call-analysis",
            "go",
            "--output-file",
            f"{tmp_path / 'packet' / 'security' / 'osv_scanner.json'}",
            "--experimental-no-default-plugins",
            "--experimental-plugins",
            "lockfile",
            *expected_locks,
        ]
    ]
    assert summary["passed"] is True
    assert summary["attempts"] == 1
    assert summary["package_count"] == 1
    assert summary["vulnerability_count"] == 0
    assert (
        json.loads(
            (tmp_path / "packet" / "security" / "osv_scanner_summary.json").read_text(
                encoding="utf-8"
            )
        )["passed"]
        is True
    )


def test_runner_fails_when_osv_report_is_missing(tmp_path: Path) -> None:
    """Reject successful process exits when the audit artifact is absent."""
    tool = _load_tool()

    def fake_run(
        command: list[str],
        *,
        cwd: Path,
        capture_output: bool,
        text: bool,
        timeout: int,
        check: bool,
    ) -> subprocess.CompletedProcess[str]:
        """Supply the retained scanner response for this process contract."""
        del cwd, capture_output, text, timeout, check
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    summary = tool.run_osv_scanner(
        repo_root=_repo_root(),
        output_dir=tmp_path / "packet",
        run_command=fake_run,
    )

    assert summary["passed"] is False
    assert summary["validation_errors"] == ["missing OSV report artifact"]


def test_runner_counts_vulnerabilities_as_blocking(tmp_path: Path) -> None:
    """Keep reported advisories blocking regardless of scanner exit status."""
    tool = _load_tool()

    def fake_run(
        command: list[str],
        *,
        cwd: Path,
        capture_output: bool,
        text: bool,
        timeout: int,
        check: bool,
    ) -> subprocess.CompletedProcess[str]:
        """Supply the retained scanner response for this process contract."""
        del cwd, capture_output, text, timeout, check
        output_path = Path(command[command.index("--output-file") + 1])
        output_path.write_text(
            json.dumps(
                {
                    "results": [
                        {
                            "packages": [
                                {
                                    "package": {"name": "example", "ecosystem": "PyPI"},
                                    "vulnerabilities": [{"id": "GHSA-test"}],
                                }
                            ]
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(command, 1, stdout="", stderr="")

    summary = tool.run_osv_scanner(
        repo_root=_repo_root(),
        output_dir=tmp_path / "packet",
        run_command=fake_run,
    )

    assert summary["passed"] is False
    assert summary["package_count"] == 1
    assert summary["vulnerability_count"] == 1
    assert summary["validation_errors"] == []


def test_runner_retries_transient_osv_resolver_failure(tmp_path: Path) -> None:
    """Accept a retry only after a successful scanner exit and audited results."""
    tool = _load_tool()
    calls = 0
    sleeps: list[float] = []

    def fake_run(
        command: list[str],
        *,
        cwd: Path,
        capture_output: bool,
        text: bool,
        timeout: int,
        check: bool,
    ) -> subprocess.CompletedProcess[str]:
        """Supply the retained scanner response for this process contract."""
        del cwd, capture_output, text, timeout, check
        nonlocal calls
        calls += 1
        output_path = Path(command[command.index("--output-file") + 1])
        if calls == 1:
            output_path.write_text(json.dumps({"results": []}), encoding="utf-8")
            return subprocess.CompletedProcess(
                command,
                127,
                stdout="",
                stderr="rpc error: code = Unavailable desc = service unavailable",
            )
        output_path.write_text(
            json.dumps(
                {
                    "results": [
                        {
                            "packages": [
                                {
                                    "package": {"name": "example", "ecosystem": "PyPI"},
                                    "vulnerabilities": [],
                                }
                            ]
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    summary = tool.run_osv_scanner(
        repo_root=_repo_root(),
        output_dir=tmp_path / "packet",
        run_command=fake_run,
        sleep=sleeps.append,
    )

    assert summary["passed"] is True
    assert summary["attempts"] == 2
    assert summary["package_count"] == 1
    assert sleeps == [5]


_PICOMATCH = {
    "id": "GHSA-fc5q-39xc-vjpf",
    "aliases": ["CVE-2026-112366"],
    "affected": [
        {
            "package": {"ecosystem": "npm", "name": "picomatch"},
            "ranges": [
                {"type": "SEMVER", "events": [{"introduced": "0"}, {"last_affected": "4.0.7"}]}
            ],
        }
    ],
}


_REVIEW_BY = date(2026, 12, 1)
_SYNTHETIC_NPM_EXCEPTION = """[[exception]]
lock = "studio/frontend/package-lock.json"
package = "picomatch"
version = "4.0.7"
advisory = "GHSA-fc5q-39xc-vjpf"
vulnerable_range = "<=4.0.7"
reason = "dev_only_fix_unreleased"
review_by = "2026-12-01"
rationale = "Synthetic dev-only record exercising the OSV npm exception gate."
"""


def _osv_checkout(tmp_path: Path) -> Path:
    """Create a minimal tracked checkout with the real Studio lock and one npm exception record."""
    checkout = tmp_path / "checkout"
    req_dir = checkout / "requirements"
    req_dir.mkdir(parents=True)
    for req_file in (_repo_root() / "requirements").glob("*.txt"):
        (req_dir / req_file.name).write_bytes(req_file.read_bytes())
    lock_rel = Path("studio") / "frontend" / "package-lock.json"
    table_rel = Path("tools") / "security_scan" / "npm_advisory_exceptions.toml"
    (checkout / lock_rel).parent.mkdir(parents=True)
    (checkout / lock_rel).write_bytes((_repo_root() / lock_rel).read_bytes())
    (checkout / table_rel).parent.mkdir(parents=True)
    (checkout / table_rel).write_text(_SYNTHETIC_NPM_EXCEPTION, encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=checkout, check=True)
    subprocess.run(["git", "add", "requirements", str(lock_rel)], cwd=checkout, check=True)
    return checkout


def _osv_on_the_studio_lock(
    checkout: Path, *vulnerabilities: dict[str, Any], returncode: int
) -> Any:
    """Return a scanner stand-in that reports ``vulnerabilities`` on the checkout's Studio lock."""

    def fake_run(
        command: list[str],
        *,
        cwd: Path,
        capture_output: bool,
        text: bool,
        timeout: int,
        check: bool,
    ) -> subprocess.CompletedProcess[str]:
        """Write the report the real scanner gives for picomatch 4.0.7 in the Studio lock."""
        del cwd, capture_output, text, timeout, check
        output_path = Path(command[command.index("--output-file") + 1])
        lock = checkout / "studio" / "frontend" / "package-lock.json"
        package = {"name": "picomatch", "version": "4.0.7", "ecosystem": "npm"}
        result = {
            "source": {"path": str(lock), "type": "lockfile"},
            "packages": [{"package": package, "vulnerabilities": list(vulnerabilities)}],
        }
        output_path.write_text(json.dumps({"results": [result]}), encoding="utf-8")
        return subprocess.CompletedProcess(command, returncode, stdout="", stderr="")

    return fake_run


def _registry_without_a_fix(url: str, limit: int) -> bytes:
    """Answer the npm registry read with picomatch releases that are all inside the range."""
    assert url == "https://registry.npmjs.org/picomatch" and limit > 1024
    return json.dumps({"versions": {"4.0.6": {}, "4.0.7": {}}}).encode("utf-8")


_ON_REVIEW = {"read": _registry_without_a_fix, "today": _REVIEW_BY - timedelta(days=1)}


def test_runner_passes_a_finding_the_npm_records_name_and_prove(tmp_path: Path) -> None:
    """OSV's picomatch finding passes on exit 1 through a matching record and lock."""
    tool = _load_tool()
    checkout = _osv_checkout(tmp_path)
    summary = tool.run_osv_scanner(
        repo_root=checkout,
        output_dir=tmp_path / "packet",
        run_command=_osv_on_the_studio_lock(checkout, _PICOMATCH, returncode=1),
        decision_options=_ON_REVIEW,
    )
    assert summary["passed"] is True
    assert summary["vulnerability_ids"] == ["GHSA-fc5q-39xc-vjpf"]
    decision = summary["npm_advisory_exceptions"]
    assert decision["passed"] is True and decision["blocked"] == []
    assert decision["accepted"][0]["lock"] == "studio/frontend/package-lock.json"


def test_runner_keeps_an_unnamed_finding_blocking_beside_an_accepted_one(tmp_path: Path) -> None:
    """One finding no record names blocks the run, whatever the other finding's record proves."""
    tool = _load_tool()
    checkout = _osv_checkout(tmp_path)
    other = {**_PICOMATCH, "id": "GHSA-2222-3333-4444"}
    summary = tool.run_osv_scanner(
        repo_root=checkout,
        output_dir=tmp_path / "packet",
        run_command=_osv_on_the_studio_lock(checkout, _PICOMATCH, other, returncode=1),
        decision_options=_ON_REVIEW,
    )
    assert summary["passed"] is False
    assert [item["id"] for item in summary["npm_advisory_exceptions"]["blocked"]] == [
        "GHSA-2222-3333-4444"
    ]


def test_runner_needs_the_findings_exit_status_for_an_exception(tmp_path: Path) -> None:
    """A report with findings and exit 0 is inconsistent and is not judged by the records."""
    tool = _load_tool()
    checkout = _osv_checkout(tmp_path)
    summary = tool.run_osv_scanner(
        repo_root=checkout,
        output_dir=tmp_path / "packet",
        run_command=_osv_on_the_studio_lock(checkout, _PICOMATCH, returncode=0),
        decision_options=_ON_REVIEW,
    )
    assert summary["passed"] is False and summary["npm_advisory_exceptions"] is None


def test_runner_records_an_expired_record_as_blocking(tmp_path: Path) -> None:
    """A record past its review date stops the decision; the summary keeps the reason."""
    tool = _load_tool()
    checkout = _osv_checkout(tmp_path)
    summary = tool.run_osv_scanner(
        repo_root=checkout,
        output_dir=tmp_path / "packet",
        run_command=_osv_on_the_studio_lock(checkout, _PICOMATCH, returncode=1),
        decision_options={"read": _registry_without_a_fix, "today": _REVIEW_BY + timedelta(days=1)},
    )
    assert summary["passed"] is False
    assert summary["npm_advisory_exceptions"] == {
        "passed": False,
        "error": "ValueError: npm advisory exception requires renewed review.",
    }
