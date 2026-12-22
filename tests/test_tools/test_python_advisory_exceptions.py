# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — reviewed PyPI advisory exceptions on CI-only locks

"""Check that a PyPI advisory is accepted only on a CI-only lock with no released fix."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pytest

from tools.security_scan.python_advisory_exceptions import (
    EXCEPTION_FILE,
    PythonAdvisoryException,
    apply_python_exceptions,
    ci_only_lock,
    development_lock,
    load_python_exceptions,
    review_findings,
    unaccepted_findings,
)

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
    records = load_python_exceptions(REPO / EXCEPTION_FILE, today=date(2026, 12, 22))
    assert {(record.package, record.lock, record.advisory) for record in records} == {
        ("orjson", "requirements/ci-optics.txt", "PYSEC-2026-4403"),
        ("orjson", "requirements/ci-optics.txt", "PYSEC-2026-4404"),
        ("orjson", "requirements/ci-optics.txt", "PYSEC-2026-4405"),
        ("orjson", "requirements/ci-optics.txt", "PYSEC-2026-4406"),
        ("pillow", "requirements/workstation.txt", "CVE-2026-137940"),
    }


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
            "in another lock",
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
    assert accepted == [] and len(errors) == 1 and "in another lock" in errors[0]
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
        ({"lock": "requirements/runtime.txt"}, "not covered by its reason"),
        ({"lock": "requirements/workstation.txt"}, "not covered by its reason"),
        ({"lock": "requirements/../ci-optics.txt"}, "not covered by its reason"),
        (
            {"lock": "requirements/runtime.txt", "reason": "development_fix_unreleased"},
            "not covered by its reason",
        ),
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


def test_a_development_record_covers_the_workstation_but_no_released_profile(
    tmp_path: Path,
) -> None:
    """The wider reason reaches the contributor's lock, and stops at every other one."""
    path = _table(
        tmp_path / "table.toml",
        lock="requirements/workstation.txt",
        reason="development_fix_unreleased",
    )
    records = load_python_exceptions(path, today=_TODAY)
    locks = ["requirements/ci-optics.txt", "requirements/workstation.txt"]
    accepted, errors = apply_python_exceptions([_dependency(profiles=locks)], records)
    assert errors == []
    assert unaccepted_findings([_dependency(profiles=locks)], accepted) == []
    for released in ("runtime", "release", "build", "hub"):
        assert not development_lock(f"requirements/{released}.txt")
        widened = _dependency(profiles=[*locks, f"requirements/{released}.txt"])
        accepted, errors = apply_python_exceptions([widened], records)
        assert accepted == []
        assert len(errors) == 1 and "in another lock" in errors[0]


def _checkout(root: Path, table: str | None) -> Path:
    """Write a repository that holds at most the table of records.

    Parameters
    ----------
    root : pathlib.Path
        Directory to create.
    table : str or None
        Text of the table, or None for a repository without one.

    Returns
    -------
    pathlib.Path
        The repository.
    """
    root.mkdir()
    if table is not None:
        (root / EXCEPTION_FILE).parent.mkdir(parents=True)
        (root / EXCEPTION_FILE).write_text(table, encoding="utf-8")
    return root


def test_the_committed_records_accept_the_open_findings_and_nothing_else(tmp_path: Path) -> None:
    """One finding more, one less, no table or an unreadable one leaves the audit blocked."""
    day = date(2026, 12, 22)
    table = (REPO / EXCEPTION_FILE).read_text(encoding="utf-8")
    committed = _checkout(tmp_path / "committed", table)
    found = [
        {"id": f"PYSEC-2026-{number}", "fix_versions": [], "aliases": []}
        for number in (4403, 4404, 4405, 4406)
    ]
    orjson = {**_dependency(), "vulns": found}
    pillow = {
        "name": "pillow",
        "version": "13.0.0",
        "vulns": [
            {"id": "GHSA-rr9w-vmjp-9cg9", "fix_versions": [], "aliases": ["CVE-2026-137940"]}
        ],
        "profiles": ["requirements/ci-optics.txt", "requirements/workstation.txt"],
    }
    accepted, errors = review_findings(committed, [orjson, pillow], today=day)
    assert errors == [] and len(accepted) == 5
    assert unaccepted_findings([orjson, pillow], accepted) == []

    new = {"id": "PYSEC-2026-9999", "fix_versions": [], "aliases": []}
    widened = {**orjson, "vulns": [*found, new]}
    accepted, errors = review_findings(committed, [widened, pillow], today=day)
    assert errors == []
    assert unaccepted_findings([widened, pillow], accepted) == ["orjson 3.13.0 PYSEC-2026-9999"]

    fewer = {**orjson, "vulns": found[:3]}
    accepted, errors = review_findings(committed, [fewer, pillow], today=day)
    assert len(accepted) == 4 and len(errors) == 1

    unreviewed = _checkout(tmp_path / "unreviewed", None)
    assert review_findings(unreviewed, [orjson]) == ([], [])
    invalid = _checkout(tmp_path / "invalid", "exception = 1\n")
    assert review_findings(invalid, [orjson]) == (
        [],
        ["Python advisory exceptions are invalid."],
    )


def test_the_records_lapse_after_their_review_date(tmp_path: Path) -> None:
    """Without a date the current day decides, and a day after the review nothing is accepted."""
    committed = _checkout(
        tmp_path / "committed", _table(tmp_path / "table.toml").read_text("utf-8")
    )
    orjson = _dependency()
    assert review_findings(committed, [orjson], today=date(2026, 12, 18))[1] == []
    lapsed: tuple[list[dict[str, str]], list[str]] = (
        [],
        ["Python advisory exceptions are invalid."],
    )
    assert review_findings(committed, [orjson], today=date(2026, 12, 19)) == lapsed
    assert review_findings(committed, [orjson]) == lapsed
