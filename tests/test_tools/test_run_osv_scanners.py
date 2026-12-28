# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — OSV scanner regression tests

"""Preserve additional OSV scanner commands and blocking failure decisions."""

from __future__ import annotations

from collections.abc import Callable
from datetime import date, timedelta
import functools
import json
import os
import shlex
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest

from tools import security_scanner_manifest
from tools.security_scan import run_osv_scanners
from tools.security_scan.locked_dependency_inventory import inventory_locks

#: Takes the part of the command line of OSV-Scanner 2.7 that the runner uses, refuses any other
#: and answers from the files beside it.
SCANNER = """
import argparse, json, pathlib, sys

parser = argparse.ArgumentParser(allow_abbrev=False)
parser.add_argument("scan", choices=["scan"])
parser.add_argument("source", choices=["source"])
parser.add_argument("--config", type=pathlib.Path, required=True)
parser.add_argument("--format", choices=["json"], required=True)
parser.add_argument("--all-packages", action="store_true")
parser.add_argument("--all-vulns", action="store_true")
parser.add_argument("--no-call-analysis", choices=["go"])
parser.add_argument("--output-file", type=pathlib.Path, required=True)
parser.add_argument("--experimental-no-default-plugins", action="store_true")
parser.add_argument("--experimental-plugins", choices=["lockfile"])
parser.add_argument("--lockfile", type=pathlib.Path, action="append", required=True)
options = parser.parse_args()
missing = [str(path) for path in options.lockfile if not path.is_file()]
if missing:
    parser.error(f"no such lock: {missing}")
folder = pathlib.Path(__file__).parent
with (folder / "calls.txt").open("a", encoding="utf-8") as calls:
    calls.write(json.dumps(sys.argv[1:]) + "\\n")
turn = len((folder / "calls.txt").read_text(encoding="utf-8").splitlines()) - 1
answer = json.loads((folder / "answers.json").read_text(encoding="utf-8"))[turn]
if answer["report"] is not None:
    options.output_file.write_text(json.dumps(answer["report"]), encoding="utf-8")
sys.stderr.write(answer["stderr"])
sys.exit(answer["status"])
"""


def _repo_root() -> Path:
    """Locate the checkout containing the scanner policy and source."""
    return Path(__file__).resolve().parents[2]


def _answer(
    status: int, *vulnerabilities: dict[str, Any], report: bool = True, stderr: str = ""
) -> dict[str, Any]:
    """Return one scripted scan of a package with ``vulnerabilities``."""
    package = {"name": "example", "ecosystem": "PyPI"}
    results = [{"packages": [{"package": package, "vulnerabilities": list(vulnerabilities)}]}]
    return {"status": status, "stderr": stderr, "report": {"results": results} if report else None}


def _scanner_on_path(folder: Path, *answers: dict[str, Any]) -> dict[str, str]:
    """Put a program ``osv-scanner`` with prepared answers first on the search path.

    Returns
    -------
    dict of str to str
        The environment that finds it.
    """
    folder.mkdir()
    (folder / "scanner.py").write_text(SCANNER, encoding="utf-8")
    (folder / "answers.json").write_text(json.dumps(answers), encoding="utf-8")
    command = shlex.join([sys.executable, "-I", str(folder / "scanner.py")])
    program = folder / "osv-scanner"
    program.write_text(f'#!/bin/sh\nexec {command} "$@"\n', encoding="utf-8")
    program.chmod(0o755)
    return {**os.environ, "PATH": os.pathsep.join([str(folder), os.environ["PATH"]])}


def _process(environment: dict[str, str]) -> Callable[..., subprocess.CompletedProcess[str]]:
    """Return the real process start in ``environment``."""
    return functools.partial(subprocess.run, env=environment)


def _calls(folder: Path) -> list[list[str]]:
    """Return the command lines the program received."""
    lines = (folder / "calls.txt").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def test_manifest_osv_command_uses_packet_runner_and_v2_pin() -> None:
    """Keep the security catalogue bound to the OSV v2 packet entry point."""
    manifest = security_scanner_manifest.build_scanner_manifest()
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
    """The command keeps the report and names every supported tracked lock to the scanner."""
    packet = tmp_path / "packet"
    ended = subprocess.run(
        [
            sys.executable,
            "tools/security_scan/run_osv_scanners.py",
            "--output-dir",
            str(packet),
        ],
        cwd=_repo_root(),
        env=_scanner_on_path(tmp_path / "bin", _answer(0)),
        capture_output=True,
        text=True,
        check=False,
    )
    assert ended.returncode == 0, ended.stdout + ended.stderr
    summary = json.loads(ended.stdout)
    expected_locks = [
        value
        for lock in inventory_locks(_repo_root())
        if lock.ecosystem in {"rust", "npm", "go"}
        for value in ("--lockfile", lock.path)
    ]
    assert _calls(tmp_path / "bin") == [
        [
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
            str(packet / "security" / "osv_scanner.json"),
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
    written = (packet / "security" / "osv_scanner_summary.json").read_text(encoding="utf-8")
    assert json.loads(written) == summary


def test_runner_fails_when_osv_report_is_missing(tmp_path: Path) -> None:
    """A scanner that ends well without a report does not pass, and the command says so."""
    ended = subprocess.run(
        [
            sys.executable,
            "tools/security_scan/run_osv_scanners.py",
            "--output-dir",
            str(tmp_path / "packet"),
        ],
        cwd=_repo_root(),
        env=_scanner_on_path(tmp_path / "bin", _answer(0, report=False)),
        capture_output=True,
        text=True,
        check=False,
    )
    assert ended.returncode == 1, ended.stderr
    summary = json.loads(ended.stdout)
    assert summary["passed"] is False
    assert summary["validation_errors"] == ["missing OSV report artifact"]


@pytest.mark.parametrize("status", [0, 1])
def test_runner_counts_vulnerabilities_as_blocking(tmp_path: Path, status: int) -> None:
    """A reported advisory blocks whatever the scanner's exit status is."""
    environment = _scanner_on_path(tmp_path / "bin", _answer(status, {"id": "GHSA-test"}))
    summary = run_osv_scanners.run_osv_scanner(
        repo_root=_repo_root(),
        output_dir=tmp_path / "packet",
        run_command=_process(environment),
    )
    assert summary["passed"] is False
    assert summary["package_count"] == 1
    assert summary["vulnerability_count"] == 1
    assert summary["validation_errors"] == []


def test_runner_retries_transient_osv_resolver_failure(tmp_path: Path) -> None:
    """The scan is repeated after a failure of the service, and its second answer counts."""
    refusal = "rpc error: code = Unavailable desc = service unavailable"
    waits: list[float] = []
    summary = run_osv_scanners.run_osv_scanner(
        repo_root=_repo_root(),
        output_dir=tmp_path / "packet",
        run_command=_process(
            _scanner_on_path(tmp_path / "bin", _answer(127, stderr=refusal), _answer(0))
        ),
        sleep=waits.append,
    )
    assert summary["passed"] is True
    assert summary["attempts"] == len(_calls(tmp_path / "bin")) == 2
    assert summary["package_count"] == 1
    assert waits == [5]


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


def _scan_of_the_studio_lock(
    tmp_path: Path, *vulnerabilities: dict[str, Any], status: int, today: date
) -> dict[str, Any]:
    """Run the scan of a checkout whose Studio lock has ``vulnerabilities`` in picomatch 4.0.7."""
    checkout = _osv_checkout(tmp_path)
    lock = checkout / "studio" / "frontend" / "package-lock.json"
    package = {"name": "picomatch", "version": "4.0.7", "ecosystem": "npm"}
    result = {
        "source": {"path": str(lock), "type": "lockfile"},
        "packages": [{"package": package, "vulnerabilities": list(vulnerabilities)}],
    }
    answer = {"status": status, "stderr": "", "report": {"results": [result]}}
    return run_osv_scanners.run_osv_scanner(
        repo_root=checkout,
        output_dir=tmp_path / "packet",
        run_command=_process(_scanner_on_path(tmp_path / "bin", answer)),
        decision_options={"read": _registry_without_a_fix, "today": today},
    )


def _registry_without_a_fix(url: str, limit: int) -> bytes:
    """Answer the npm registry read with picomatch releases that are all inside the range."""
    assert url == "https://registry.npmjs.org/picomatch" and limit > 1024
    return json.dumps({"versions": {"4.0.6": {}, "4.0.7": {}}}).encode("utf-8")


def test_runner_passes_a_finding_the_npm_records_name_and_prove(tmp_path: Path) -> None:
    """OSV's picomatch finding passes on exit 1 through a matching record and lock."""
    summary = _scan_of_the_studio_lock(
        tmp_path, _PICOMATCH, status=1, today=_REVIEW_BY - timedelta(days=1)
    )
    assert summary["passed"] is True
    assert summary["vulnerability_ids"] == ["GHSA-fc5q-39xc-vjpf"]
    decision = summary["npm_advisory_exceptions"]
    assert decision["passed"] is True and decision["blocked"] == []
    assert decision["accepted"][0]["lock"] == "studio/frontend/package-lock.json"


def test_runner_keeps_an_unnamed_finding_blocking_beside_an_accepted_one(tmp_path: Path) -> None:
    """One finding no record names blocks the run, whatever the other finding's record proves."""
    other = {**_PICOMATCH, "id": "GHSA-2222-3333-4444"}
    summary = _scan_of_the_studio_lock(
        tmp_path, _PICOMATCH, other, status=1, today=_REVIEW_BY - timedelta(days=1)
    )
    assert summary["passed"] is False
    assert [item["id"] for item in summary["npm_advisory_exceptions"]["blocked"]] == [
        "GHSA-2222-3333-4444"
    ]


def test_runner_needs_the_findings_exit_status_for_an_exception(tmp_path: Path) -> None:
    """A report with findings and exit 0 is inconsistent and is not judged by the records."""
    summary = _scan_of_the_studio_lock(
        tmp_path, _PICOMATCH, status=0, today=_REVIEW_BY - timedelta(days=1)
    )
    assert summary["passed"] is False and summary["npm_advisory_exceptions"] is None


def test_runner_records_an_expired_record_as_blocking(tmp_path: Path) -> None:
    """A record past its review date stops the decision; the summary keeps the reason."""
    summary = _scan_of_the_studio_lock(
        tmp_path, _PICOMATCH, status=1, today=_REVIEW_BY + timedelta(days=1)
    )
    assert summary["passed"] is False
    assert summary["npm_advisory_exceptions"] == {
        "passed": False,
        "error": "ValueError: npm advisory exception requires renewed review.",
    }
