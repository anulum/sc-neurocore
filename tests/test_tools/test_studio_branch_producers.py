# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio branch producer checks

"""Test the command on actual evidence-limit test runs and damaged copies of their records."""

from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

from coverage import CoverageData
import pytest

from tools.host_limits import time_limit
from tools.studio_branch_gate import check_report_pair

ROOT = Path(__file__).resolve().parents[2]
LIMITS = "src/sc_neurocore/studio/platform/evidence_limits.py"
MIGRATION = "src/sc_neurocore/studio/platform/jobs_ledger_public_error.py"
TEST = "tests/test_studio_evidence_limits.py"


def _measure(directory: Path, *inputs: str, record: str = LIMITS) -> Path:
    """Collect an isolated pytest session with the repository's branch settings."""
    directory.mkdir()
    database = directory / ".coverage"
    before = "".join(
        f"{sha256((ROOT / name).read_bytes()).hexdigest()}  {name}\n" for name in inputs
    )
    (directory / "before").write_text(before, encoding="utf-8")
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join((str(ROOT / "src"), str(ROOT))),
        PYTEST_ADDOPTS="-p no:cacheprovider",
        COVERAGE_RCFILE=str(ROOT / "tests/studio_raw_branches.coveragerc"),
        COVERAGE_FILE=str(database),
        STUDIO_BRANCH_SOURCES=record,
    )
    for command in (
        ["run", "-m", "pytest", "-q", f"--junitxml={directory / 'cases.xml'}", TEST],
        ["combine", str(directory)],
    ):
        subprocess.run(
            [sys.executable, "-m", "coverage", *command],
            cwd=ROOT,
            env=env,
            check=True,
            timeout=time_limit(180),
        )
    data = CoverageData(basename=str(database))
    data.read()
    assert data.has_arcs() and data.measured_files() == {record}
    assert data.lines(record)
    return directory


def _check(
    output: Path, *directories: Path, sources: tuple[str, ...] = (LIMITS,)
) -> subprocess.CompletedProcess[str]:
    """Run the same command for the clean control and for every refused measurement."""
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.studio_branch_gate",
            *(part for source in sources for part in ("--source", source)),
            *(part for path in directories for part in ("--producer", str(path))),
            "--output",
            str(output),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=time_limit(90),
    )


@pytest.fixture(scope="module")
def completed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Establish a passing control whose private copies can lose a single property."""
    root = tmp_path_factory.mktemp("accepted")
    producer = _measure(root / "limits", LIMITS)
    output = root / "reports"
    accepted = _check(output, producer)
    assert accepted.returncode == 0, accepted.stderr
    assert f"{LIMITS}: 0 registered lines, 0 registered branches" in accepted.stdout
    raw = json.loads((output / "raw.json").read_bytes())
    approved = json.loads((output / "approved.json").read_bytes())
    assert raw["files"] == approved["files"]
    summary = raw["files"][LIMITS]["summary"]
    assert summary["covered_branches"] == summary["num_branches"] > 0
    assert summary["covered_lines"] == summary["num_statements"] > 0
    return producer


@pytest.mark.parametrize(
    ("attribute", "value"),
    [("tests", "0"), ("failures", "1"), ("errors", "1"), ("skipped", "1")],
)
def test_suite_totals_must_describe_every_success(
    completed: Path, tmp_path: Path, attribute: str, value: str
) -> None:
    """A second complete producer cannot compensate for a damaged suite total."""
    producer = shutil.copytree(completed, tmp_path / "inconsistent")
    record = producer / "cases.xml"
    tree = ET.parse(record)
    (suite,) = tree.findall("testsuite")
    assert suite.get(attribute) != value
    suite.set(attribute, value)
    tree.write(record)
    _refuse_cases(tmp_path / "reports", completed, producer)


@pytest.mark.parametrize("mark", ["failure", "error", "skipped"])
def test_case_outcome_overrules_clean_totals(completed: Path, tmp_path: Path, mark: str) -> None:
    """Even the last case must be checked when every aggregate claims success."""
    producer = shutil.copytree(completed, tmp_path / "inconsistent")
    record = producer / "cases.xml"
    tree = ET.parse(record)
    cases = tree.findall("testsuite/testcase")
    assert len(cases) > 1
    ET.SubElement(cases[-1], mark)
    tree.write(record)
    _refuse_cases(tmp_path / "reports", completed, producer)


def test_empty_run_with_consistent_counts(completed: Path, tmp_path: Path) -> None:
    """A copied measurement cannot qualify an empty test selection."""
    producer = shutil.copytree(completed, tmp_path / "inconsistent")
    record = producer / "cases.xml"
    tree = ET.parse(record)
    (suite,) = tree.findall("testsuite")
    for case in suite.findall("testcase"):
        suite.remove(case)
    suite.set("tests", "0")
    tree.write(record)
    _refuse_cases(tmp_path / "reports", completed, producer)


def test_a_record_that_declares_an_entity_is_refused(completed: Path, tmp_path: Path) -> None:
    """The record of the cases comes from outside, so its reader expands no entity."""
    producer = shutil.copytree(completed, tmp_path / "declared")
    record = producer / "cases.xml"
    head, body = record.read_text(encoding="utf-8").split("?>", 1)
    record.write_text(f'{head}?><!DOCTYPE r [<!ENTITY e "x">]>{body}', encoding="utf-8")
    refused = _check(tmp_path / "reports", completed, producer)
    assert refused.returncode == 1 and not refused.stdout
    assert "Studio branch check failed: EntitiesForbidden(name='e'" in refused.stderr
    assert "Traceback" not in refused.stderr
    assert not (tmp_path / "reports").exists()


def _refuse_cases(output: Path, complete: Path, incomplete: Path) -> None:
    """Require a refusal naming the failing producer and no staged publication."""
    refused = _check(output, complete, incomplete)
    assert refused.returncode == 1 and not refused.stdout
    assert f"{incomplete.name}: incomplete or unsuccessful pytest run" in refused.stderr
    assert not output.exists()


def test_unrelated_trace_cannot_hide_behind_a_complete_run(completed: Path, tmp_path: Path) -> None:
    """Both runs pass, but the second records only the tests instead of the selected module."""
    foreign = _measure(tmp_path / "unrelated", LIMITS, record=TEST)
    output = tmp_path / "reports"
    refused = _check(output, completed, foreign)
    assert refused.returncode == 1, refused.stdout
    assert "no executed branch data" in refused.stderr and str(foreign) in refused.stderr
    assert not output.exists()


def test_all_declared_sources_must_appear_in_the_union(tmp_path: Path) -> None:
    """Recording just the evidence budget cannot certify the unseen migration."""
    sources = (LIMITS, MIGRATION)
    incomplete = _measure(tmp_path / "missing", *sources)
    output = tmp_path / "reports"
    refused = _check(output, incomplete, sources=sources)
    assert refused.returncode == 1, refused.stdout
    assert "wrong files measured" in refused.stderr
    assert not output.exists()


@pytest.fixture(scope="module")
def transferred(completed: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Replay one intact transfer and verify that no evidence was modified."""
    original = completed.parent / "reports"
    destination = shutil.copytree(original, tmp_path_factory.mktemp("transfer") / "reports")
    check_report_pair(destination, [LIMITS])
    assert {p.name: p.read_bytes() for p in destination.iterdir()} == {
        p.name: p.read_bytes() for p in original.iterdir()
    }
    return destination


@pytest.fixture
def received(transferred: Path, tmp_path: Path) -> Path:
    """Give each refusal its own copy of the verified transfer."""
    return shutil.copytree(transferred, tmp_path / "received")


@pytest.mark.parametrize("field", ["executed_lines", "executed_branches"])
def test_matching_losses_in_both_reports(received: Path, field: str) -> None:
    """Two views can agree on an incomplete account of the same trace."""
    lost = []
    for name in ("raw", "approved"):
        path = received / f"{name}.json"
        report = json.loads(path.read_bytes())
        lost.append(report["files"][LIMITS][field].pop())
        path.write_text(json.dumps(report), encoding="utf-8")
    assert lost[0] == lost[1]
    with pytest.raises(ValueError, match="raw report differs from replay"):
        check_report_pair(received, [LIMITS])


def test_lost_report_total(received: Path) -> None:
    """A file with all its observations cannot replace the overall counts."""
    path = received / "approved.json"
    report = json.loads(path.read_bytes())
    assert report["totals"].pop("covered_lines") > 0
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="approved report differs from replay"):
        check_report_pair(received, [LIMITS])


def test_fractional_count_type(received: Path) -> None:
    """Python number equality must not conceal an altered field type."""
    path = received / "raw.json"
    report = json.loads(path.read_bytes())
    summary = report["files"][LIMITS]["summary"]
    assert type(summary["covered_branches"]) is int
    summary["covered_branches"] = float(summary["covered_branches"])
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="raw report differs from replay"):
        check_report_pair(received, [LIMITS])


def test_transfer_with_a_different_trace(received: Path) -> None:
    """Reusing both JSON files must not bless a truncated trace."""
    trace = received / "trace"
    trace.write_bytes(trace.read_bytes()[:-1])
    with pytest.raises(ValueError, match="disagrees with trace or sources"):
        check_report_pair(received, [LIMITS])


@pytest.mark.parametrize(
    ("name", "key", "value", "message"),
    [
        ("approved", "version", "", "coverage versions differ"),
        ("raw", "branch_coverage", False, "disagrees with trace or sources"),
        ("approved", "source_sha256", {}, "disagrees with trace or sources"),
    ],
)
def test_mixed_report_metadata(
    received: Path, name: str, key: str, value: object, message: str
) -> None:
    """The pair must agree on the tool version, measurement mode and selected files."""
    path = received / f"{name}.json"
    report = json.loads(path.read_bytes())
    report["meta"][key] = value
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        check_report_pair(received, [LIMITS])


def test_missing_report_file_record(received: Path) -> None:
    """A source named in the digests also needs a measurement in each view."""
    path = received / "approved.json"
    report = json.loads(path.read_bytes())
    del report["files"][LIMITS]
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="disagrees with trace or sources"):
        check_report_pair(received, [LIMITS])


@pytest.mark.parametrize(
    ("name", "field", "message"),
    [
        ("raw", "executed_branches", "unexpected change in executed branches"),
        ("approved", "executed_branches", "unexpected change in executed branches"),
        ("approved", "executed_lines", "unexplained exclusions or residual misses"),
    ],
)
def test_unlicensed_changes_even_when_totals_agree(
    received: Path, name: str, field: str, message: str
) -> None:
    """Remove an observed line or edge while leaving the passing totals untouched."""
    path = received / f"{name}.json"
    report = json.loads(path.read_bytes())
    report["files"][LIMITS][field].pop()
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        check_report_pair(received, [LIMITS])


@pytest.mark.parametrize(
    ("view", "target", "reason"),
    [
        ("raw", "excluded_lines", "raw gaps differ"),
        ("approved", "missing_lines", "residual misses"),
        ("approved", "missing_branches", "residual misses"),
        ("approved", "excluded_lines", "unexplained exclusions"),
    ],
)
def test_real_execution_cannot_be_excused_or_reported_missing(
    received: Path, view: str, target: str, reason: str
) -> None:
    """Contradict an observed outcome with an exclusion or a residual miss."""
    path = received / f"{view}.json"
    report = json.loads(path.read_bytes())
    entry = report["files"][LIMITS]
    observed = "executed_branches" if target == "missing_branches" else "executed_lines"
    entry[target].append(entry[observed][-1])
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match=reason):
        check_report_pair(received, [LIMITS])
