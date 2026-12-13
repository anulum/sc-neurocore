# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — reviewed PyPI advisory exceptions on CI-only locks

"""Check that a PyPI advisory is accepted only on a CI-only lock with no released fix."""

from __future__ import annotations

import json
import subprocess
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from tools.security_scan.python_advisory_exceptions import (
    EXCEPTION_FILE,
    PythonAdvisoryException,
    apply_python_exceptions,
    ci_only_lock,
    load_python_exceptions,
    unaccepted_findings,
)
from tools.security_scan.python_dependency_audit import run_dependency_audit

REPO = Path(__file__).resolve().parents[2]
_TODAY = date(2026, 12, 11)
_RECORD = PythonAdvisoryException(
    lock="requirements/ci-optics.txt",
    package="orjson",
    version="3.13.0",
    advisory="PYSEC-2026-4404",
    review_by=date(2026, 12, 18),
    rationale="No fixed release.",
)


def _table(path: Path, **changes: str) -> Path:
    """Write a one-record exception table.

    Parameters
    ----------
    path : pathlib.Path
        Destination file.
    **changes : str
        Fields that replace the valid record's values.

    Returns
    -------
    pathlib.Path
        The written table.
    """
    row = {
        "lock": "requirements/ci-optics.txt",
        "package": "orjson",
        "version": "3.13.0",
        "advisory": "PYSEC-2026-4404",
        "reason": "ci_only_fix_unreleased",
        "review_by": "2026-12-18",
        "rationale": "No fixed release.",
    }
    row.update(changes)
    body = "".join(f'{key} = "{value}"\n' for key, value in row.items())
    path.write_text("[[exception]]\n" + body, encoding="utf-8")
    return path


def _dependency(
    *, fix_versions: list[str] | None = None, profiles: list[str] | None = None
) -> dict[str, Any]:
    """Build an aggregated pip-audit dependency carrying one orjson finding.

    Parameters
    ----------
    fix_versions : list of str, optional
        Fixed versions pip-audit reports for the finding.
    profiles : list of str, optional
        Locks that pin the package.

    Returns
    -------
    dict of str to object
        The dependency record.
    """
    return {
        "name": "orjson",
        "version": "3.13.0",
        "profiles": profiles or ["requirements/ci-optics.txt"],
        "vulns": [
            {
                "id": "PYSEC-2026-4404",
                "fix_versions": fix_versions or [],
                "aliases": ["CVE-2026-111186", "GHSA-gxwc-9pfr-x84p"],
            }
        ],
    }


def test_the_committed_table_is_valid_for_its_review_period() -> None:
    """The repository's records validate until their own review date."""
    records = load_python_exceptions(REPO / EXCEPTION_FILE, today=_TODAY)
    assert {record.advisory for record in records} == {
        "PYSEC-2026-4403",
        "PYSEC-2026-4404",
        "PYSEC-2026-4405",
        "PYSEC-2026-4406",
    }
    assert {record.lock for record in records} == {"requirements/ci-optics.txt"}


def test_an_unfixed_ci_only_finding_is_accepted_by_identifier_or_alias() -> None:
    """A matching record accepts the finding; nothing else remains blocking."""
    for advisory in ("PYSEC-2026-4404", "CVE-2026-111186"):
        record = PythonAdvisoryException(
            lock=_RECORD.lock,
            package=_RECORD.package,
            version=_RECORD.version,
            advisory=advisory,
            review_by=_RECORD.review_by,
            rationale=_RECORD.rationale,
        )
        accepted, errors = apply_python_exceptions([_dependency()], (record,))
        assert errors == []
        assert [entry["finding"] for entry in accepted] == ["PYSEC-2026-4404"]
        assert unaccepted_findings([_dependency()], accepted) == []


@pytest.mark.parametrize(
    ("dependency", "message"),
    [
        (_dependency(fix_versions=["3.13.1"]), "now lists a fixed release"),
        (
            _dependency(profiles=["requirements/ci-optics.txt", "requirements/runtime.txt"]),
            "outside CI locks",
        ),
        ({**_dependency(), "version": "3.12.0"}, "matches no locked finding"),
        ({**_dependency(), "vulns": [{"id": "PYSEC-2026-9", "fix_versions": []}]}, "no locked"),
    ],
    ids=["fixed", "runtime-lock", "other-version", "other-advisory"],
)
def test_a_record_that_no_longer_applies_blocks(dependency: dict[str, Any], message: str) -> None:
    """A fixed, widened or stale record cannot accept anything and blocks the audit."""
    accepted, errors = apply_python_exceptions([dependency], (_RECORD,))
    assert accepted == []
    assert len(errors) == 1 and message in errors[0]
    assert unaccepted_findings([dependency], accepted) == [
        f"orjson {dependency['version']} {dependency['vulns'][0]['id']}"
    ]


def test_another_version_in_a_runtime_lock_or_another_ci_lock_blocks() -> None:
    """Every lock pinning the package must be CI-only, and the record must name its lock."""
    runtime = {**_dependency(), "version": "3.12.0", "profiles": ["requirements/runtime.txt"]}
    accepted, errors = apply_python_exceptions([_dependency(), runtime], (_RECORD,))
    assert accepted == [] and len(errors) == 1 and "outside CI locks" in errors[0]
    other_lock = PythonAdvisoryException(
        lock="requirements/ci-quantum.txt",
        package=_RECORD.package,
        version=_RECORD.version,
        advisory=_RECORD.advisory,
        review_by=_RECORD.review_by,
        rationale=_RECORD.rationale,
    )
    accepted, errors = apply_python_exceptions([_dependency()], (other_lock,))
    assert accepted == [] and len(errors) == 1 and "matches no locked finding" in errors[0]


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"reason": "vendor_fix_unreleased"}, "reason is unsupported"),
        ({"lock": "requirements/runtime.txt"}, "CI-only lock"),
        ({"lock": "requirements/../ci-optics.txt"}, "CI-only lock"),
        ({"advisory": "not-an-advisory"}, "identifier is invalid"),
        ({"package": "OrJSON"}, "must be canonical"),
        ({"review_by": "2026-12-10"}, "renewed review"),
        ({"review_by": "2026-12-26"}, "renewed review"),
        ({"rationale": " "}, "fields are invalid"),
    ],
)
def test_invalid_records_are_refused(tmp_path: Path, changes: dict[str, str], message: str) -> None:
    """Each field is checked before any record can accept a finding."""
    with pytest.raises(ValueError, match=message):
        load_python_exceptions(_table(tmp_path / "table.toml", **changes), today=_TODAY)


def test_the_table_shape_and_duplicates_are_refused(tmp_path: Path) -> None:
    """Only an exception array of distinct records is accepted."""
    path = tmp_path / "table.toml"
    path.write_text('note = "x"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="table is invalid"):
        load_python_exceptions(path, today=_TODAY)
    single = _table(tmp_path / "single.toml").read_text(encoding="utf-8")
    path.write_text(single + "\n" + single, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicated"):
        load_python_exceptions(path, today=_TODAY)
    assert ci_only_lock("requirements/ci-optics.txt")
    assert not ci_only_lock("requirements/ci-.txt")


def _audit(tmp_path: Path, table: str | None, vulns: list[dict[str, Any]]) -> dict[str, Any]:
    """Run the dependency audit over the real locks with a stand-in pip-audit.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Private checkout and packet directory.
    table : str or None
        Exception table text, or None for no table.
    vulns : list of dict
        Findings the stand-in reports for orjson 3.13.0.

    Returns
    -------
    dict of str to object
        The audit report.
    """
    checkout = tmp_path / "checkout"
    checkout.mkdir(parents=True)
    (checkout / "requirements").symlink_to(REPO / "requirements", target_is_directory=True)
    if table is not None:
        (checkout / EXCEPTION_FILE).parent.mkdir(parents=True)
        (checkout / EXCEPTION_FILE).write_text(table, encoding="utf-8")

    def pip_audit(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        """Report every queried requirement, with the findings for orjson."""
        query = Path(command[command.index("--requirement") + 1])
        output = Path(command[command.index("--output") + 1])
        dependencies = []
        for line in query.read_text(encoding="utf-8").splitlines():
            name, version = line.split("==")
            found = vulns if (name, version) == ("orjson", "3.13.0") else []
            dependencies.append({"name": name, "version": version, "vulns": found})
        output.write_text(json.dumps({"dependencies": dependencies}), encoding="utf-8")
        status = 1 if any(dependency["vulns"] for dependency in dependencies) else 0
        return subprocess.CompletedProcess(command, status, "", "")

    return run_dependency_audit(
        repo_root=checkout, output_dir=tmp_path / "packet", run_command=pip_audit
    )


def test_the_audit_passes_only_with_every_finding_accepted(tmp_path: Path) -> None:
    """The committed records accept the orjson findings and nothing else."""
    table = (REPO / EXCEPTION_FILE).read_text(encoding="utf-8")
    findings = [
        {"id": f"PYSEC-2026-{number}", "fix_versions": [], "aliases": []}
        for number in (4403, 4404, 4405, 4406)
    ]
    accepted = _audit(tmp_path / "accepted", table, findings)
    assert accepted["passed"] is True and accepted["exception_errors"] == []
    assert len(accepted["accepted_advisories"]) == 4
    blocked = _audit(tmp_path / "unreviewed", None, findings)
    assert blocked["passed"] is False and blocked["accepted_advisories"] == []
    extra = findings + [{"id": "PYSEC-2026-9999", "fix_versions": [], "aliases": []}]
    assert _audit(tmp_path / "extra", table, extra)["passed"] is False
    stale = _audit(tmp_path / "stale", table, findings[:3])
    assert stale["passed"] is False and len(stale["exception_errors"]) == 1
    invalid = _audit(tmp_path / "invalid", "exception = 1\n", findings)
    assert invalid["exception_errors"] == ["Python advisory exceptions are invalid."]
