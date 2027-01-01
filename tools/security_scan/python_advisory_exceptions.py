# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — PyPI advisories on CI-only locks without a released fix

"""Accept a named PyPI advisory outside the released profiles while no fixed release exists.

A record accepts one pip-audit advisory on one package of one lock, until its review date
and for at most two weeks per review, when:

- every committed lock that pins the package is one its reason covers;
- the record names that exact locked version, and its lock is one of those locks;
- pip-audit reports the advisory, by identifier or alias, with no fixed version.

Two reasons exist. ``ci_only_fix_unreleased`` covers the CI-only ``requirements/ci-*.txt``
locks. ``development_fix_unreleased`` covers these and ``requirements/workstation.txt``,
the environment of a contributor. Neither covers an installation, release or build profile.

Every other finding still blocks the audit. A record that matches no finding, a
record whose advisory now lists a fixed version, and a record whose package also
appears in a lock its reason does not cover block it too, so a stale or widened record
cannot stay.
"""

from __future__ import annotations

import re
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from packaging.utils import canonicalize_name

EXCEPTION_FILE = Path("tools/security_scan/python_advisory_exceptions.toml")
REVIEW_WINDOW = timedelta(days=14)
_FIELDS = frozenset({"lock", "package", "version", "advisory", "reason", "review_by", "rationale"})
_ADVISORY = re.compile(
    r"PYSEC-[0-9]{4}-[0-9]+|GHSA(?:-[23456789cfghjmpqrvwx]{4}){3}|CVE-[0-9]{4}-[0-9]{4,}"
)
_CI_LOCK = re.compile(r"requirements/ci-[a-z0-9]+(?:-[a-z0-9]+)*\.txt")


@dataclass(frozen=True)
class PythonAdvisoryException:
    """One reviewed advisory on one locked package of one lock that is not released."""

    lock: str
    package: str
    version: str
    advisory: str
    review_by: date
    rationale: str
    reason: str = "ci_only_fix_unreleased"


def ci_only_lock(path: str) -> bool:
    """Tell whether a committed lock path names a CI-only profile.

    Parameters
    ----------
    path : str
        Repository-relative lock path.

    Returns
    -------
    bool
        True for ``requirements/ci-*.txt``.
    """
    return _CI_LOCK.fullmatch(path) is not None


def development_lock(path: str) -> bool:
    """Tell whether a committed lock path names a CI or a contributor's profile.

    Parameters
    ----------
    path : str
        Repository-relative lock path.

    Returns
    -------
    bool
        True for ``requirements/ci-*.txt`` and ``requirements/workstation.txt``.
    """
    return path == "requirements/workstation.txt" or ci_only_lock(path)


#: The locks each reason covers.
_REASONS: dict[str, Callable[[str], bool]] = {
    "ci_only_fix_unreleased": ci_only_lock,
    "development_fix_unreleased": development_lock,
}


def load_python_exceptions(
    path: Path, *, today: date | None = None
) -> tuple[PythonAdvisoryException, ...]:
    """Read and validate the reviewed exception records.

    Parameters
    ----------
    path : Path
        The exception table.
    today : date | None, default=None
        Review reference date; the current UTC date by default.

    Returns
    -------
    tuple[PythonAdvisoryException, ...]
        Validated records, in file order.

    Raises
    ------
    ValueError
        The table, a field, the reason, the lock, the advisory, the package name or
        the review date is invalid, or a record is duplicated.
    """
    current = today if today is not None else datetime.now(timezone.utc).date()
    payload = tomllib.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("exception")
    if set(payload) != {"exception"} or not isinstance(rows, list):
        raise ValueError("Python advisory exception table is invalid.")
    records: list[PythonAdvisoryException] = []
    seen: set[tuple[str, str, str, str]] = set()
    for row in rows:
        if (
            not isinstance(row, dict)
            or set(row) != _FIELDS
            or any(not isinstance(value, str) or not value.strip() for value in row.values())
        ):
            raise ValueError("Python advisory exception fields are invalid.")
        covers = _REASONS.get(row["reason"])
        if covers is None:
            raise ValueError("Python advisory exception reason is unsupported.")
        if not covers(row["lock"]):
            raise ValueError("Python advisory exception lock is not covered by its reason.")
        if _ADVISORY.fullmatch(row["advisory"]) is None:
            raise ValueError("Python advisory identifier is invalid.")
        if canonicalize_name(row["package"]) != row["package"]:
            raise ValueError("Python advisory exception package must be canonical.")
        review_by = date.fromisoformat(row["review_by"])
        if not current <= review_by <= current + REVIEW_WINDOW:
            raise ValueError("Python advisory exception requires renewed review.")
        key = (row["lock"], row["package"], row["version"], row["advisory"])
        if key in seen:
            raise ValueError("Python advisory exception is duplicated.")
        seen.add(key)
        records.append(
            PythonAdvisoryException(
                lock=row["lock"],
                package=row["package"],
                version=row["version"],
                advisory=row["advisory"],
                review_by=review_by,
                rationale=row["rationale"],
                reason=row["reason"],
            )
        )
    return tuple(records)


def apply_python_exceptions(
    dependencies: list[dict[str, Any]], records: tuple[PythonAdvisoryException, ...]
) -> tuple[list[dict[str, str]], list[str]]:
    """Match each record to exactly one unfixed finding of a package its reason covers.

    Parameters
    ----------
    dependencies : list[dict[str, Any]]
        Aggregated pip-audit dependencies with ``name``, ``version``, ``vulns`` and
        the ``profiles`` (lock paths) that pin them.
    records : tuple[PythonAdvisoryException, ...]
        Validated exception records.

    Returns
    -------
    tuple[list[dict[str, str]], list[str]]
        The accepted findings, and one blocking error for each record that matches
        no finding, matches a fixed advisory or covers a package in another lock.
    """
    accepted: list[dict[str, str]] = []
    errors: list[str] = []
    for record in records:
        label = f"{record.package} {record.version} {record.advisory}"
        matches = [
            dependency
            for dependency in dependencies
            if canonicalize_name(str(dependency["name"])) == record.package
            and dependency["version"] == record.version
            and record.lock in dependency["profiles"]
        ]
        if not matches:
            errors.append(f"Python advisory exception matches no locked finding: {label}.")
            continue
        dependency = matches[0]
        pinned = {
            profile
            for candidate in dependencies
            if canonicalize_name(str(candidate["name"])) == record.package
            for profile in candidate["profiles"]
        }
        if not all(_REASONS[record.reason](profile) for profile in pinned):
            errors.append(f"Python advisory exception covers a package in another lock: {label}.")
            continue
        findings = [
            vuln
            for vuln in dependency["vulns"]
            if vuln["id"] == record.advisory or record.advisory in vuln.get("aliases", [])
        ]
        if not findings:
            errors.append(f"Python advisory exception matches no locked finding: {label}.")
            continue
        if any(vuln["fix_versions"] for vuln in findings):
            errors.append(f"Python advisory now lists a fixed release: {label}.")
            continue
        accepted.extend(
            {
                "lock": record.lock,
                "package": record.package,
                "version": record.version,
                "advisory": record.advisory,
                "finding": str(vuln["id"]),
                "review_by": record.review_by.isoformat(),
            }
            for vuln in findings
        )
    return accepted, errors


def unaccepted_findings(
    dependencies: list[dict[str, Any]], accepted: list[dict[str, str]]
) -> list[str]:
    """List every reported finding that no accepted record covers.

    Parameters
    ----------
    dependencies : list[dict[str, Any]]
        Aggregated pip-audit dependencies.
    accepted : list[dict[str, str]]
        Findings accepted by :func:`apply_python_exceptions`.

    Returns
    -------
    list[str]
        ``package version identifier`` of each blocking finding.
    """
    covered = {(entry["package"], entry["version"], entry["finding"]) for entry in accepted}
    return [
        f"{canonicalize_name(str(dependency['name']))} {dependency['version']} {vuln['id']}"
        for dependency in dependencies
        for vuln in dependency["vulns"]
        if (canonicalize_name(str(dependency["name"])), dependency["version"], vuln["id"])
        not in covered
    ]


def review_findings(
    repo_root: Path, dependencies: list[dict[str, Any]], *, today: date | None = None
) -> tuple[list[dict[str, str]], list[str]]:
    """Match the findings of an audit with the records of a repository.

    Parameters
    ----------
    repo_root : Path
        Repository whose table of records applies. Without a table nothing is accepted.
    dependencies : list[dict[str, Any]]
        Aggregated pip-audit dependencies, as for :func:`apply_python_exceptions`.
    today : date | None, default=None
        The day of the review; None takes the current day.

    Returns
    -------
    tuple[list[dict[str, str]], list[str]]
        The accepted findings and the blocking errors. A table that cannot be read or holds an
        invalid or lapsed record is one error and accepts nothing.
    """
    path = repo_root / EXCEPTION_FILE
    try:
        records = load_python_exceptions(path, today=today) if path.exists() else ()
    except (OSError, ValueError):
        return [], ["Python advisory exceptions are invalid."]
    return apply_python_exceptions(dependencies, records)
