# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Exact advisory exceptions with installed vendor-source evidence

"""Accept named Grype matches only while their exact installed vendor evidence still holds.

Five reasons exist, three for the ``python`` package. ``fixed_code_present`` accepts a finding
whose installed file equals the immutable fixed vendor source. ``vendor_fix_unreleased`` accepts,
for at most two weeks per review, a finding whose fix the vendor has not released: the installed
file must equal the immutable source of the installed release, and the vendor channel must list
no release newer than the installed version. ``backported_fix_present`` accepts, for at most two
weeks per review, a finding whose fix the installed release carries as a backport while the
advisory database still lists only the fix of a later release line: the installed file must equal
the file of a release commit named here, which contains the fix. Each reason admits only
the advisories named here, each bound to its own vendor source file. Grype must list exactly the
``fixed_version`` of a ``fixed_code_present`` record. An unreleased-fix or backported-fix record
must name the first fix Grype lists above the installed version, so a backport the database
already knows cannot be passed over; once the database lists the installed release, Grype stops
reporting the finding and the record, then unused, blocks until it is removed.

``recipe_patch_present`` and ``affected_program_absent`` rest on what a package holds;
:mod:`tools.security_scan.conda_package_proofs` checks them. Their records lapse within two
weeks as well, and hold only while the database lists the same first fix, or still lists none.

A lock that cannot leave its Python release line (:data:`BOUND_RELEASE_LINES`) waits for the next
release of that line. In every other lock any newer release ends an unreleased-fix record.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta, timezone
import hashlib
import http.client
import json
from pathlib import Path, PurePosixPath
import re
import time
import tomllib
from typing import Any
import urllib.error
import urllib.request

from packaging.version import InvalidVersion, Version
from tools.security_scan.conda_package_proofs import (
    NO_LISTED_FIX,
    PACKAGE_REASONS,
    package_proof,
    package_source,
)
from tools.security_scan.locked_dependency_inventory import inventory_locks

EXCEPTION_FILE = Path("tools/security_scan/advisory_exceptions.toml")
CONDA_FORGE_PYTHON_INDEX = "https://api.anaconda.org/package/conda-forge/python"
# A proof is one CPython source file; the largest bound here, Lib/http/cookiejar.py of the
# 3.15.2 release, is 78,303 bytes, and Lib/imaplib.py 72,863.
_SOURCE_LIMIT = 131072
_INDEX_LIMIT = 32 * 1024 * 1024
UNRELEASED_FIX_REVIEW_WINDOW = timedelta(days=14)
#: Release line of Python that a lock is held to by a package without a build for a later one.
BOUND_RELEASE_LINES = {"tools/meep/pixi.lock": "3.14"}
# Seconds one request may wait between bytes. A vendor source file answers in well under a
# second; the channel index is generated per request and took 74 s to its first byte on
# 2026-11-18 (6 s once cached), so it gets its own, longer wait.
SOURCE_TIMEOUT_SECONDS = 30.0
CHANNEL_INDEX_TIMEOUT_SECONDS = 180.0
# Hosted runners met transient HTTP errors and timeouts on these reads; three requests in
# about ten seconds outlast a short service interruption without hiding a lasting one.
RETRY_DELAYS = (2.0, 8.0)
# 520-524 are the statuses Cloudflare, which fronts api.anaconda.org, sends when the origin behind it
# fails or does not answer in time; a hosted runner met a 524 on the channel index on 2026-11-21.
TRANSIENT_HTTP_STATUSES = frozenset({408, 425, 429, 500, 502, 503, 504, 520, 521, 522, 523, 524})
# Each (reason, advisory) pair admits exactly the immutable CPython file that proves it.
_SOURCES = {
    ("fixed_code_present", "CVE-2025-15367"): (
        r"https://raw\.githubusercontent\.com/python/cpython/[0-9a-f]{40}/Lib/poplib\.py"
    ),
    # The 3.14 branch does not carry this fix.
    ("vendor_fix_unreleased", "CVE-2025-15367"): (
        r"https://raw\.githubusercontent\.com/python/cpython/[0-9a-f]{40}/Lib/poplib\.py"
    ),
    ("vendor_fix_unreleased", "CVE-2026-103995"): (
        r"https://raw\.githubusercontent\.com/python/cpython/[0-9a-f]{40}/Lib/http/client\.py"
    ),
    # The fix is in the C socket module; the Python front end proves the unmodified release.
    ("vendor_fix_unreleased", "CVE-2026-116566"): (
        r"https://raw\.githubusercontent\.com/python/cpython/[0-9a-f]{40}/Lib/socket\.py"
    ),
    ("vendor_fix_unreleased", "CVE-2026-124249"): (
        r"https://raw\.githubusercontent\.com/python/cpython/[0-9a-f]{40}/Lib/http/cookiejar\.py"
    ),
    ("vendor_fix_unreleased", "CVE-2026-115559"): (
        r"https://raw\.githubusercontent\.com/python/cpython/[0-9a-f]{40}/Lib/imaplib\.py"
    ),
    # The fix changes the gzip, tarfile and zipfile command lines; gzip.py is one of its files.
    ("vendor_fix_unreleased", "CVE-2026-115791"): (
        r"https://raw\.githubusercontent\.com/python/cpython/[0-9a-f]{40}/Lib/gzip\.py"
    ),
    ("vendor_fix_unreleased", "CVE-2026-19552"): (
        r"https://raw\.githubusercontent\.com/python/cpython/[0-9a-f]{40}/Lib/ssl\.py"
    ),
    ("vendor_fix_unreleased", "CVE-2026-16052"): (
        r"https://raw\.githubusercontent\.com/python/cpython/[0-9a-f]{40}/Lib/http/cookies\.py"
    ),
    ("vendor_fix_unreleased", "CVE-2026-107784"): (
        r"https://raw\.githubusercontent\.com/python/cpython/[0-9a-f]{40}/Lib/tarfile\.py"
    ),
}
# The CPython 3.15.3 and 3.14.11 release commits. A backported-fix record is bound to them, so the
# file of an earlier release, which lacks the fix, can never satisfy it.
_CPYTHON_BACKPORTS = (
    r"https://raw\.githubusercontent\.com/python/cpython/"
    r"(?:3c3c05ec04b647b404a16fc93ec6ab8bd2e1e2d3|28de0e370c679378fe11ef1de8aecc6df1329e99)"
)
_SOURCES.update(
    {
        ("vendor_fix_unreleased", "CVE-2026-147483"): _CPYTHON_BACKPORTS + r"/Lib/http/client\.py",
        ("backported_fix_present", "CVE-2026-103995"): _CPYTHON_BACKPORTS + r"/Lib/http/client\.py",
        # The fix is in the C socket module; the Python front end proves the unmodified release.
        ("backported_fix_present", "CVE-2026-116566"): _CPYTHON_BACKPORTS + r"/Lib/socket\.py",
        ("backported_fix_present", "CVE-2026-115559"): _CPYTHON_BACKPORTS + r"/Lib/imaplib\.py",
        # The fix changes the gzip, tarfile and zipfile command lines; gzip.py is one of its files.
        ("backported_fix_present", "CVE-2026-115791"): _CPYTHON_BACKPORTS + r"/Lib/gzip\.py",
        ("backported_fix_present", "CVE-2026-16052"): _CPYTHON_BACKPORTS + r"/Lib/http/cookies\.py",
        ("backported_fix_present", "CVE-2026-107784"): _CPYTHON_BACKPORTS + r"/Lib/tarfile\.py",
    }
)
# Reasons whose record names a fix boundary above the installed version and lapses in two weeks.
_BOUNDED_REASONS = frozenset({"vendor_fix_unreleased", "backported_fix_present"}) | PACKAGE_REASONS
_REASONS = frozenset(reason for reason, _advisory in _SOURCES) | PACKAGE_REASONS
ReadUrl = Callable[[str, int], bytes]
_FIELDS = frozenset(
    {
        "lock",
        "package",
        "version",
        "advisory",
        "artifact_sha256",
        "reason",
        "fixed_version",
        "proof_path",
        "proof_sha256",
        "source",
        "review_by",
        "rationale",
    }
)


def read_url(url: str, limit: int, *, delays: tuple[float, ...] = RETRY_DELAYS) -> bytes:
    """Read at most ``limit`` bytes from a pinned HTTPS address.

    A failed connection, a timeout, a truncated body or an HTTP status that
    reports a temporary server condition is retried after each delay in turn.
    Every other HTTP status fails at once, and the last failure propagates.

    Parameters
    ----------
    url : str
        Address fixed by this module or by a validated exception record.
    limit : int
        Number of bytes to read; callers pass one more than they accept.
    delays : tuple[float, ...], default=RETRY_DELAYS
        Seconds to wait before each repeated request; one request per delay
        follows the first.

    Returns
    -------
    bytes
        The bytes read, which a caller rejects when they reach ``limit``.

    Raises
    ------
    OSError
        The address cannot be read after every permitted request.
    http.client.HTTPException
        The address cannot be read after every permitted request.
    """
    for delay in delays:
        try:
            return _read_once(url, limit)
        except (OSError, http.client.HTTPException) as error:
            if isinstance(error, urllib.error.HTTPError):
                error.close()
                if error.code not in TRANSIENT_HTTP_STATUSES:
                    raise
        time.sleep(delay)
    return _read_once(url, limit)


def _read_once(url: str, limit: int) -> bytes:
    """Make one request; a body cut short of its declared length is an error, not data."""
    timeout = (
        CHANNEL_INDEX_TIMEOUT_SECONDS if url == CONDA_FORGE_PYTHON_INDEX else SOURCE_TIMEOUT_SECONDS
    )
    # Every address is an HTTPS constant or passed the record's source pattern.
    with urllib.request.urlopen(url, timeout=timeout) as response:  # nosec B310
        payload = bytes(response.read(limit))
        if len(payload) < limit and response.length:
            raise http.client.IncompleteRead(payload, response.length)
        return payload


def fix_boundary_holds(versions: object, installed: str, fixed_version: str) -> bool:
    """Return whether ``fixed_version`` is the first fix Grype lists above the installed version.

    Grype lists one fixed version per release line that carries the fix, such as a 3.14 and a
    3.15 backport beside the next feature release. A record names the fix of the installed line:
    the lowest listed version above the installed one. Fixes below it belong to older lines.

    Parameters
    ----------
    versions : object
        The ``fix.versions`` member of the Grype match.
    installed : str
        Version of the installed package.
    fixed_version : str
        Fixed version the exception record names, or
        :data:`~tools.security_scan.conda_package_proofs.NO_LISTED_FIX`.

    Returns
    -------
    bool
        True when every listed version parses and ``fixed_version`` is the lowest one above
        ``installed``, or when the record and the database both name no fix; False otherwise.
    """
    if fixed_version == NO_LISTED_FIX:
        return versions == []
    if not isinstance(versions, list) or not versions:
        return False
    try:
        current = Version(installed)
        listed = [Version(value) for value in versions if isinstance(value, str)]
        named = Version(fixed_version)
    except InvalidVersion:
        return False
    if len(listed) != len(versions):
        return False
    above = [version for version in listed if version > current]
    return bool(above) and min(above) == named and fixed_version in versions


def newer_vendor_releases(index: bytes, installed: str, line: str | None = None) -> list[str]:
    """Return the final releases in a channel package index that are newer than ``installed``.

    Parameters
    ----------
    index : bytes
        JSON package document whose ``versions`` member lists every published version.
    installed : str
        Version of the installed package.
    line : str | None, default=None
        Release line, such as ``3.14``, to which the answer is limited; None names every line.

    Returns
    -------
    list[str]
        Newer final releases in ascending order; prereleases are not installable fixes.

    Raises
    ------
    ValueError
        The document has no version list or a version cannot be ordered.
    """
    payload = json.loads(index)
    versions = payload.get("versions") if isinstance(payload, dict) else None
    if not isinstance(versions, list) or not versions:
        raise ValueError("Vendor channel index has no version list.")
    current = Version(installed)
    newer: list[Version] = []
    for value in versions:
        if not isinstance(value, str):
            raise ValueError("Vendor channel index version is not text.")
        try:
            version = Version(value)
        except InvalidVersion as exc:
            raise ValueError("Vendor channel index version cannot be ordered.") from exc
        if not version.is_prerelease and not version.is_devrelease and version > current:
            newer.append(version)
    return [
        str(version)
        for version in sorted(newer)
        if line is None or f"{version.major}.{version.minor}" == line
    ]


def _admitted_source(row: dict[str, str]) -> tuple[str, str] | None:
    """Return the package and the source pattern of a record's reason and advisory, if admitted."""
    if row["reason"] in PACKAGE_REASONS:
        return package_source(row["reason"], row["advisory"])
    pattern = _SOURCES.get((row["reason"], row["advisory"]))
    return None if pattern is None else ("python", pattern)


def _predates_fix(row: dict[str, str]) -> bool:
    """Return whether the installed version is older than the fix, where one is listed."""
    if row["reason"] in PACKAGE_REASONS and row["fixed_version"] == NO_LISTED_FIX:
        return True
    return Version(row["version"]) < Version(row["fixed_version"])


def load_exceptions(raw: bytes) -> tuple[dict[str, str], ...]:
    """Read exact, dated exception records.

    Parameters
    ----------
    raw : bytes
        Complete UTF-8 TOML table, including an empty exception list.

    Returns
    -------
    tuple[dict[str, str], ...]
        Validated records keyed by lock, package, version and advisory.

    Raises
    ------
    ValueError
        Scope, evidence, review date or record cardinality is invalid.
        Wildcards are unsupported.
    """
    payload = tomllib.loads(raw.decode("utf-8"))
    rows = payload.get("exception")
    if set(payload) != {"exception"} or not isinstance(rows, list):
        raise ValueError("Advisory exception table is invalid.")
    records: list[dict[str, str]] = []
    seen: set[tuple[str, ...]] = set()
    for row in rows:
        if (
            not isinstance(row, dict)
            or set(row) != _FIELDS
            or any(
                not isinstance(value, str) or not value.strip() or "*" in value
                for value in row.values()
            )
        ):
            raise ValueError("Advisory exception fields are invalid.")
        of_package = row["reason"] in PACKAGE_REASONS
        if row["reason"] not in _REASONS or (row["package"] == "python") is of_package:
            raise ValueError("Advisory exception reason or package is unsupported.")
        for key in ("lock", "proof_path"):
            path = PurePosixPath(row[key])
            if path.is_absolute() or ".." in path.parts or path.as_posix() != row[key]:
                raise ValueError("Advisory exception path must be relative.")
        if any(
            re.fullmatch("[0-9a-f]{64}", row[key]) is None
            for key in ("artifact_sha256", "proof_sha256")
        ):
            raise ValueError("Advisory exception digest is invalid.")
        admitted = _admitted_source(row)
        if (
            admitted is None
            or row["package"] != admitted[0]
            or re.fullmatch(admitted[1], row["source"]) is None
        ):
            raise ValueError("Advisory exception vendor source is unsupported.")
        today = datetime.now(timezone.utc).date()
        review_by = datetime.fromisoformat(row["review_by"]).date()
        if review_by < today:
            raise ValueError("Advisory exception requires renewed review.")
        unfixed = _predates_fix(row)
        if row["reason"] == "fixed_code_present" and unfixed:
            raise ValueError("Advisory exception version predates the vendor fix.")
        if row["reason"] in _BOUNDED_REASONS:
            if not unfixed:
                raise ValueError("Advisory exception version already contains the vendor fix.")
            if review_by > today + UNRELEASED_FIX_REVIEW_WINDOW:
                raise ValueError("Advisory exception review date exceeds two weeks.")
        scope = tuple(row[field] for field in ("lock", "package", "version", "advisory"))
        if scope in seen:
            raise ValueError("Advisory exception scope is repeated.")
        seen.add(scope)
        records.append(row)
    return tuple(records)


def _installed_source_proof(
    record: dict[str, str], prefix: Path, read: ReadUrl
) -> tuple[bool, str]:
    """Compare the installed file of a record with its immutable vendor source."""
    path = prefix / record["proof_path"]
    if (
        not path.is_file()
        or path.is_symlink()
        or not path.resolve().is_relative_to(prefix.resolve())
    ):
        return False, ""
    with path.open("rb") as stream:
        installed = stream.read(_SOURCE_LIMIT + 1)
    digest = hashlib.sha256(installed).hexdigest()
    if len(installed) > _SOURCE_LIMIT or digest != record["proof_sha256"]:
        return False, digest
    return read(record["source"], _SOURCE_LIMIT + 1) == installed, digest


def conda_lock_decision(
    repo_root: Path,
    relative: str,
    matches: list[dict[str, Any]],
    artifacts: dict[str, dict[str, Any]],
    prefix: Path,
    read: ReadUrl = read_url,
) -> dict[str, Any]:
    """Keep every finding visible and verify named vendor-source evidence at use.

    Parameters
    ----------
    repo_root : Path
        Checkout containing the reviewed exception table.
    relative : str
        Audited lock path within the checkout.
    matches : list[dict[str, Any]]
        All findings from the validated native Grype report.
    artifacts : dict[str, dict[str, Any]]
        Exact Syft package identities already bound to the lock.
    prefix : Path
        Installed environment whose physical vendor source is read.
    read : ReadUrl, default=read_url
        Reader of the pinned vendor addresses, bounded by a byte limit.

    Returns
    -------
    dict[str, Any]
        Accepted and blocked findings, unused records and the blocking result.

    Raises
    ------
    ValueError
        The table, installed proof, immutable vendor source or channel index is
        unavailable.

    Notes
    -----
    A called function may raise ``OSError`` for the same reasons.
    """
    raw = (repo_root / EXCEPTION_FILE).read_bytes()
    records = load_exceptions(raw)
    known = {lock.path for lock in inventory_locks(repo_root) if lock.ecosystem == "pixi"}
    if not {record["lock"] for record in records}.issubset(known):
        raise ValueError("Advisory exception names an unaudited lock.")
    accepted: list[dict[str, Any]] = []
    blocked: list[dict[str, Any]] = []
    used: set[int] = set()
    # One channel snapshot answers every unreleased-fix record of this decision.
    channel_index: bytes | None = None
    for match in matches:
        artifact, advisory = match["artifact"], match["vulnerability"]
        chosen = [
            (number, record)
            for number, record in enumerate(records)
            if (record["lock"], record["package"], record["version"], record["advisory"])
            == (relative, artifact["name"], artifact["version"], advisory["id"])
        ]
        if not chosen:
            blocked.append(match)
            continue
        number, record = chosen[0]
        used.add(number)
        native = artifacts[artifact["id"]]
        fix = advisory.get("fix")
        holds = (
            advisory.get("namespace") == "nvd:cpe"
            and isinstance(fix, dict)
            and (
                fix_boundary_holds(fix.get("versions"), record["version"], record["fixed_version"])
                if record["reason"] in _BOUNDED_REASONS
                else fix.get("versions") == [record["fixed_version"]]
            )
            and native["metadata"]["sha256"] == record["artifact_sha256"]
        )
        digest = ""
        if holds and record["reason"] in PACKAGE_REASONS:
            holds, digest = package_proof(record, native["metadata"], read, _SOURCE_LIMIT)
        elif holds:
            holds, digest = _installed_source_proof(record, prefix, read)
        evidence: dict[str, Any] = {
            "holds": holds,
            "source": record["source"],
            "proof_sha256": digest,
        }
        if record["reason"] == "vendor_fix_unreleased":
            newer: list[str] = []
            if holds:
                if channel_index is None:
                    channel_index = read(CONDA_FORGE_PYTHON_INDEX, _INDEX_LIMIT + 1)
                    if len(channel_index) > _INDEX_LIMIT:
                        raise ValueError("Vendor channel index exceeds its size limit.")
                newer = newer_vendor_releases(
                    channel_index, record["version"], BOUND_RELEASE_LINES.get(relative)
                )
                holds = not newer
            evidence.update(holds=holds, channel=CONDA_FORGE_PYTHON_INDEX, newer_releases=newer)
        if holds:
            accepted.append({"finding": match, "reason": record["reason"], "evidence": evidence})
        else:
            blocked.append(match)
    unused = [
        record
        for number, record in enumerate(records)
        if record["lock"] == relative and number not in used
    ]
    if (repo_root / EXCEPTION_FILE).read_bytes() != raw:
        raise ValueError("Advisory exception table changed during its verification.")
    return {
        "passed": not blocked and not unused,
        "accepted": accepted,
        "blocked": blocked,
        "unused": unused,
        "exception_file_sha256": hashlib.sha256(raw).hexdigest(),
    }
