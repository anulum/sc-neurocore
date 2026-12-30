# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the security packet of the CI

"""Build the security packet with its real manifest, plans and index, as a program on laid-out hosts."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from tests.scanner_host_support import host, surroundings
from tools.host_limits import time_limit
from tools.security_scan import ci_security_packet
from tools.security_scanner_manifest import build_scanner_manifest

ROOT = Path(__file__).resolve().parents[2]
RELEASE_MANIFEST = "security/release_artifacts_manifest.json"
LICENCE_MATRIX = "security/model_data_license_matrix.json"


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    """Return a checkout with its own tools and release files; the rest are links to this one."""
    root = tmp_path / "tree"
    shutil.copytree(ROOT / "tools", root / "tools", ignore=shutil.ignore_patterns("__pycache__"))
    (root / "security").mkdir()
    for name in (RELEASE_MANIFEST, LICENCE_MATRIX):
        shutil.copy2(ROOT / name, root / name)
    for entry in ROOT.iterdir():
        if entry.name not in {"tools", "security", ".git"}:
            (root / entry.name).symlink_to(entry)
    return root


def run(folder: Path, script: Path, *options: str) -> subprocess.CompletedProcess[str]:
    """Run a program of the packet on a laid-out host, where it starts no scanner."""
    ran = subprocess.run(
        [str(folder / "python/python"), "-B", str(script), *options],
        capture_output=True,
        text=True,
        env=surroundings(folder),
        timeout=time_limit(120),
        check=False,
    )
    assert not (folder / "started").exists()
    return ran


def packet(folder: Path, root: Path, *options: str) -> tuple[int, dict[str, Any]]:
    """Build the packet of a tree; return the exit status and the printed summary."""
    ran = run(
        folder,
        root / "tools/security_scan/ci_security_packet.py",
        "--output-dir",
        str(folder / "packet"),
        *options,
    )
    assert ran.stderr == ""
    summary = json.loads(ran.stdout)
    assert isinstance(summary, dict)
    return ran.returncode, summary


@pytest.mark.parametrize("heavy", [(), ("--include-heavy",)])
def test_the_packet_holds_the_plans_of_its_host(tmp_path: Path, heavy: tuple[str, ...]) -> None:
    """The two plans in the packet are what their own programs say, heavy scanners included."""
    some = host(tmp_path / "some", "mypy", on_path=("cargo-deny", "trivy"))
    status, summary = packet(some, ROOT, "--fail-on-missing-required", *heavy)
    assert status == 0
    folder = some / "packet"
    manifest = json.loads((folder / "security_scanner_manifest.json").read_text(encoding="utf-8"))
    assert manifest == build_scanner_manifest()
    for name in ("security_scanner_manifest.json", "model_data_license_matrix.json"):
        assert (folder / name).read_bytes() == (folder / "security" / name).read_bytes()
    assert (folder / LICENCE_MATRIX).read_bytes() == (ROOT / LICENCE_MATRIX).read_bytes()
    for name, options in (
        ("python_code_scanner_plan", ()),
        ("rust_supply_chain_scanner_plan", heavy),
    ):
        alone = run(some, ROOT / f"tools/security_scan/{name}.py", *options)
        written = json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
        assert written == json.loads(alone.stdout)
    index = json.loads(
        (folder / "release_security_artifact_index.json").read_text(encoding="utf-8")
    )
    artifacts = json.loads((ROOT / RELEASE_MANIFEST).read_text(encoding="utf-8"))["artifacts"]
    assert summary["schema_version"] == ci_security_packet.CI_SECURITY_PACKET_SCHEMA_VERSION
    assert summary["output_dir"] == str(folder.resolve())
    assert summary["artifact_paths"] == [
        {"id": entry["id"], "path": str(folder / entry["path"])}
        for entry in sorted(artifacts, key=lambda entry: entry["id"])
    ]
    assert summary["missing_required"] == summary["missing_required_scanner_inputs"] == []
    optional = {entry["id"] for entry in artifacts if not entry["required"]}
    assert set(summary["missing_optional"]) == set(index["missing_optional"]) == optional


def test_a_missing_required_report_fails_only_on_request(tmp_path: Path, tree: Path) -> None:
    """A report that the release needs and that no lane has written stops the guarded build."""
    release = json.loads((tree / RELEASE_MANIFEST).read_text(encoding="utf-8"))
    for entry in release["artifacts"]:
        entry["required"] = entry["required"] or entry["id"] == "mypy"
    (tree / RELEASE_MANIFEST).write_text(json.dumps(release), encoding="utf-8")
    bare = host(tmp_path / "bare")
    assert packet(bare, tree)[0] == 0
    status, summary = packet(bare, tree, "--fail-on-missing-required")
    assert (status, summary["missing_required"]) == (1, ["mypy"])
    assert summary["missing_required_scanner_inputs"] == []
    assert summary["invalid_vulnerability_status"] == []


def test_a_missing_scanner_input_fails_only_on_request(tmp_path: Path, tree: Path) -> None:
    """Without the Cargo lock and the Semgrep rules both plans name the scanners that need them."""
    (tree / "Cargo.lock").unlink()
    (tree / ".semgrep.yml").unlink()
    expected = sorted(
        {
            (
                "python_code_scanner_plan"
                if entry["name"] == "semgrep"
                else "rust_supply_chain_scanner_plan",
                entry["name"],
                tuple(
                    sorted(
                        source["path"]
                        for source in entry["inputs"]
                        if source["required"] and source["path"] in {"Cargo.lock", ".semgrep.yml"}
                    )
                ),
            )
            for entry in build_scanner_manifest()["scanners"]
            if any(
                source["required"] and source["path"] in {"Cargo.lock", ".semgrep.yml"}
                for source in entry["inputs"]
            )
        }
    )
    assert {name for _, name, _ in expected} >= {"semgrep", "cargo-audit"}
    bare = host(tmp_path / "bare")
    assert packet(bare, tree, "--include-heavy")[0] == 0
    status, summary = packet(bare, tree, "--include-heavy", "--fail-on-missing-required")
    assert (status, summary["missing_required"]) == (1, [])
    assert [
        (entry["plan"], entry["scanner"], tuple(entry["inputs"]))
        for entry in summary["missing_required_scanner_inputs"]
    ] == expected


def test_a_python_report_of_a_release_alone_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A report without the audited profiles counts as invalid in the summary and in the index."""
    (tmp_path / "security").mkdir()
    (tmp_path / "security/pip_audit.json").write_text('{"dependencies":[],"fixes":[]}')
    options = ["--output-dir", str(tmp_path)]
    assert ci_security_packet.main(options) == 0
    capsys.readouterr()
    assert ci_security_packet.main([*options, "--fail-on-missing-required"]) == 1
    summary = json.loads(capsys.readouterr().out)
    assert summary["missing_required"] == []
    assert summary["invalid_vulnerability_status"] == ["pip_audit"]
    index = json.loads((tmp_path / "release_security_artifact_index.json").read_text())
    assert index["invalid_vulnerability_status"] == ["pip_audit"]


@pytest.mark.parametrize(
    ("name", "content", "reason"),
    [
        (LICENCE_MATRIX, None, "missing model data license matrix source: "),
        (RELEASE_MANIFEST, None, "[Errno 2] No such file or directory: "),
        (RELEASE_MANIFEST, "{", "Expecting property name enclosed in double quotes"),
        (RELEASE_MANIFEST, "{}", "invalid release artifact manifest"),
    ],
)
def test_a_tree_without_usable_release_files_has_no_packet(
    tmp_path: Path, tree: Path, name: str, content: str | None, reason: str
) -> None:
    """The program names the reason in one line and writes no index."""
    if content is None:
        (tree / name).unlink()
    else:
        (tree / name).write_text(content, encoding="utf-8")
    bare = host(tmp_path / "bare")
    script = tree / "tools/security_scan/ci_security_packet.py"
    ran = run(bare, script, "--output-dir", str(bare / "packet"))
    assert (ran.returncode, ran.stdout) == (1, "")
    assert ran.stderr.startswith(f"failed to build CI security packet: {reason}")
    assert ran.stderr.count("\n") == 1
    assert not (bare / "packet/release_security_artifact_index.json").exists()
