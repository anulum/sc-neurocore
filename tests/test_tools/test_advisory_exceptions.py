# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Installed vendor-fix advisory proof contracts

"""Reject altered vendor proofs and exception scope using recorded real scanner findings.

The fixed-code path is exercised on the last reviewed CVE-2025-15367 record and the verbatim Grype match
and Syft identity of the hosted audit that accepted it, with the fixed vendor source read from its
immutable CPython commit. The unreleased-fix path is exercised on each record of the table as last
reviewed for Python 3.15.2 (``tests/fixtures/advisory_exceptions_python_3_15_2_reviewed.toml``:
CVE-2026-103995, CVE-2026-107784, CVE-2026-115559, CVE-2026-115791, CVE-2026-116566,
CVE-2026-124249, CVE-2026-16052 and CVE-2026-19552), the recorded match that blocked it (hosted,
or for CVE-2026-107784 a native run with CI's pinned scanners), its immutable CPython 3.15.2
release file and a recorded conda-forge version list. Repetition of vendor reads is exercised
against a real loopback HTTP server that returns temporary failures, lasting refusals and
truncated bodies.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import copy
from datetime import datetime, timedelta, timezone
import hashlib
import http.client
import http.server
import json
from pathlib import Path
import re
import shutil
import subprocess
import threading
from typing import Any
import urllib.error
import urllib.request

import pytest

from tests.loopback_https import public_hosts
from tests.studio_linked_installation import REPOSITORY, run_in_installation
from tests.test_tools.test_pixi_audit_cli import LOCK, ROOT
from tools.security_scan.conda_dependency_audit import _refusal_summary
from tools.security_scan.advisory_exceptions import (
    CHANNEL_INDEX_TIMEOUT_SECONDS,
    CONDA_FORGE_PYTHON_INDEX,
    EXCEPTION_FILE,
    SOURCE_TIMEOUT_SECONDS,
    conda_lock_decision,
    fix_boundary_holds,
    load_exceptions,
    newer_vendor_releases,
    read_url,
)
from tools.host_limits import time_limit

RECORDED = ROOT / "tests/fixtures/grype_conda_python_3_15_0_cve_2025_15367.json"
SOURCE = (
    "https://raw.githubusercontent.com/python/cpython/"
    "d220409a13b77de7a6c30abe16ea90db01528edc/Lib/poplib.py"
)
PROOF_SHA256 = "a6ffff188814b56d95b043c31d9e0dfee51ac6d6e92afe74ab070cb6136b076f"
# poplib.py of the v3.13.0 release commit, which predates the vendor fix.
UNFIXED_SOURCE = (
    "https://raw.githubusercontent.com/python/cpython/"
    "60403a5409ff2c3f3b07dd2ca91a7a3e096839c7/Lib/poplib.py"
)
UNFIXED_SHA256 = "015df92cb7e47cde50adaefec620c23f85cc0624bdf5da4000f0c1733dc03f21"
ARTIFACT_SHA256 = "66b6ac5dd5c64ce34a9c610cacdcc25fe43d7daf29611b6c48036a3c51771374"
# One byte beyond the tool's proof limit, so a source the tool would refuse is read whole here.
SOURCE_READ_LIMIT = 131073


def reviewed_record(review_by: str, proof_sha256: str = PROOF_SHA256) -> str:
    """Return the last reviewed exception record, due for review on ``review_by``.

    Parameters
    ----------
    review_by : str
        ISO date written into the record; the committed record carried ``2026-11-13``.
    proof_sha256 : str, optional
        Digest the record requires of the installed proof; the reviewed value by default.

    Returns
    -------
    str
        TOML table with that one record, identical to the committed one apart from the date.
    """
    return (
        "[[exception]]\n"
        f'lock = "{LOCK}"\n'
        'package = "python"\n'
        'version = "3.15.0"\n'
        'advisory = "CVE-2025-15367"\n'
        f'artifact_sha256 = "{ARTIFACT_SHA256}"\n'
        'reason = "fixed_code_present"\n'
        'fixed_version = "3.15.0a6"\n'
        'proof_path = "lib/python3.15/poplib.py"\n'
        f'proof_sha256 = "{proof_sha256}"\n'
        f'source = "{SOURCE}"\n'
        f'review_by = "{review_by}"\n'
        'rationale = "Grype applies an unknown version comparator to the Python prerelease fix '
        'boundary; the installed poplib.py must equal the immutable fixed vendor source."\n'
    )


def due_date() -> str:
    """Return a review date two weeks ahead, so the reviewed record stays current."""
    return (datetime.now(timezone.utc).date() + timedelta(days=14)).isoformat()


def recorded_finding() -> tuple[dict[str, Any], dict[str, Any]]:
    """Return the recorded hosted Grype match and the Syft artifact it names.

    Returns
    -------
    tuple of dict
        The verbatim match and the identity fields of its matched artifact.
    """
    data = json.loads(RECORDED.read_text())
    assert data["match"]["artifact"]["id"] == data["artifact"]["id"]
    assert data["artifact"]["metadata"]["sha256"] == ARTIFACT_SHA256
    return data["match"], data["artifact"]


def vendor_source(url: str, digest: str) -> bytes:
    """Read one CPython source file from an immutable commit and check its digest.

    Parameters
    ----------
    url : str
        Fixed HTTPS address of the file at one CPython commit.
    digest : str
        Expected SHA-256 of the file.

    Returns
    -------
    bytes
        The verified file.
    """
    with urllib.request.urlopen(url, timeout=time_limit(300)) as response:
        payload = response.read(SOURCE_READ_LIMIT)
    assert hashlib.sha256(payload).hexdigest() == digest
    return bytes(payload)


@pytest.mark.parametrize(
    "change",
    [
        "none",
        "bytes",
        "missing",
        "symlink",
        "inner_symlink",
        "unfixed",
        "artifact",
        "fix",
        "advisory",
        "unused",
    ],
)
def test_recorded_finding_cannot_outlive_its_exact_vendor_proof(
    tmp_path: Path, change: str
) -> None:
    """Accept the recorded finding only while its exact proof holds, and refuse every invalidation.

    Parameters
    ----------
    tmp_path : Path
        Real independent Git checkout and an installed-prefix stand-in holding the vendor source.
    change : str
        ``none`` keeps the proof intact; every other value invalidates the proof, the package
        identity or the finding scope. ``unfixed`` installs the pre-fix vendor file under a record
        naming that file's digest, so only the comparison with the fixed vendor source refuses it.
    """
    match, artifact = recorded_finding()
    checkout, prefix = tmp_path / "checkout", tmp_path / "prefix"
    checkout.mkdir()
    shutil.copytree(ROOT / "requirements", checkout / "requirements")
    lock = checkout / LOCK
    lock.parent.mkdir(parents=True)
    lock.write_bytes((ROOT / LOCK).read_bytes())
    table = checkout / EXCEPTION_FILE
    table.parent.mkdir(parents=True)
    unfixed = change == "unfixed"
    table.write_text(reviewed_record(due_date(), UNFIXED_SHA256 if unfixed else PROOF_SHA256))
    subprocess.run(
        ["git", "init", "--initial-branch=main", str(checkout)],
        capture_output=True,
        check=True,
        timeout=time_limit(600),
    )
    subprocess.run(
        ["git", "add", "requirements", LOCK],
        cwd=checkout,
        capture_output=True,
        check=True,
        timeout=time_limit(600),
    )
    record = load_exceptions(table.read_bytes())[0]
    proof = prefix / record["proof_path"]
    proof.parent.mkdir(parents=True)
    if unfixed:
        proof.write_bytes(vendor_source(UNFIXED_SOURCE, UNFIXED_SHA256))
    else:
        proof.write_bytes(vendor_source(SOURCE, PROOF_SHA256))
    actual = [copy.deepcopy(match)]
    inventories = {artifact["id"]: copy.deepcopy(artifact)}
    if change == "bytes":
        proof.write_bytes(proof.read_bytes() + b"\n")
    elif change == "missing":
        proof.unlink()
    elif change == "symlink":
        outside = tmp_path / "outside.py"
        outside.write_bytes(proof.read_bytes())
        proof.unlink()
        proof.symlink_to(outside)
    elif change == "inner_symlink":
        inside = proof.with_name("poplib_copy.py")
        inside.write_bytes(proof.read_bytes())
        proof.unlink()
        proof.symlink_to(inside)
    elif change == "artifact":
        inventories[artifact["id"]]["metadata"]["sha256"] = "0" * 64
    elif change == "fix":
        actual[0]["vulnerability"]["fix"]["versions"] = ["3.16.0"]
    elif change == "advisory":
        actual[0]["vulnerability"]["id"] += "-changed"
    elif change == "unused":
        actual.clear()
    decision = conda_lock_decision(checkout, LOCK, actual, inventories, prefix)
    if change == "none":
        assert decision["passed"] is True and decision["blocked"] == decision["unused"] == []
        assert [row["finding"] for row in decision["accepted"]] == [match]
        assert decision["accepted"][0]["evidence"] == {
            "holds": True,
            "source": SOURCE,
            "proof_sha256": PROOF_SHA256,
        }
        return
    assert decision["passed"] is False and decision["accepted"] == []
    assert decision["blocked"] or decision["unused"]


@pytest.mark.parametrize(
    ("original", "replacement"),
    [
        ('package = "python"', 'package = "openssl"'),
        ('version = "3.15.0"', 'version = "3.14.0"'),
        ('advisory = "CVE-2025-15367"', 'advisory = "*"'),
        ('proof_path = "lib/python3.15/poplib.py"', 'proof_path = "../poplib.py"'),
        ('reason = "fixed_code_present"', 'reason = "no_fixed_version_in_channel"'),
        ('reason = "fixed_code_present"', 'reason = "vendor_fix_unreleased"'),
        ('advisory = "CVE-2025-15367"', 'advisory = "CVE-2025-15366"'),
        (f'artifact_sha256 = "{ARTIFACT_SHA256}"', 'artifact_sha256 = "unavailable"'),
    ],
)
def test_exception_scope_and_review_cannot_be_broadened(original: str, replacement: str) -> None:
    """Refuse expired, unrelated, wildcarded and unfixed table candidates.

    Parameters
    ----------
    original : str
        Exact field of the reviewed record.
    replacement : str
        Candidate that removes a required acceptance boundary.
    """
    raw = reviewed_record(due_date())
    assert original in raw and len(load_exceptions(raw.encode())) == 1
    with pytest.raises(ValueError):
        load_exceptions(raw.replace(original, replacement).encode())


def test_expired_review_is_refused() -> None:
    """A record past its review date is refused even when every other field holds."""
    yesterday = (datetime.now(timezone.utc).date() - timedelta(days=1)).isoformat()
    with pytest.raises(ValueError, match="renewed review"):
        load_exceptions(reviewed_record(yesterday).encode())


def test_duplicate_and_unavailable_exception_tables_are_refused() -> None:
    """Reject repeated scope and unavailable tables while accepting an empty list."""
    raw = reviewed_record(due_date()).encode()
    assert len(load_exceptions(raw)) == 1
    assert load_exceptions(b"exception = []\n") == ()
    assert isinstance(load_exceptions((ROOT / EXCEPTION_FILE).read_bytes()), tuple)
    for unavailable in (b"", b"exception = {}\n", raw + b"\n" + raw):
        with pytest.raises(ValueError):
            load_exceptions(unavailable)


def test_exception_for_an_unaudited_lock_is_refused(tmp_path: Path) -> None:
    """A record naming a lock outside the committed Pixi inventory is an error, not a pass.

    Parameters
    ----------
    tmp_path : Path
        Real independent Git checkout without the named lock.
    """
    match, artifact = recorded_finding()
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    shutil.copytree(ROOT / "requirements", checkout / "requirements")
    (checkout / LOCK).parent.mkdir(parents=True)
    (checkout / LOCK).write_bytes((ROOT / LOCK).read_bytes())
    table = checkout / EXCEPTION_FILE
    table.parent.mkdir(parents=True)
    table.write_text(reviewed_record(due_date()).replace(LOCK, "tools/other/pixi.lock"))
    subprocess.run(
        ["git", "init", "--initial-branch=main", str(checkout)],
        capture_output=True,
        check=True,
        timeout=time_limit(600),
    )
    subprocess.run(
        ["git", "add", "requirements", LOCK],
        cwd=checkout,
        capture_output=True,
        check=True,
        timeout=time_limit(600),
    )
    with pytest.raises(ValueError, match="unaudited lock"):
        conda_lock_decision(checkout, LOCK, [match], {artifact["id"]: artifact}, tmp_path)


CHANNEL_VERSIONS = ROOT / "tests/fixtures/conda_forge_python_versions_2026_10_31.json"
# The exception table as last reviewed for Python 3.15.2; the committed table moved on with the lock.
REVIEWED_3_15_2 = ROOT / "tests/fixtures/advisory_exceptions_python_3_15_2_reviewed.toml"
RELEASE_COMMIT = (
    "https://raw.githubusercontent.com/python/cpython/5e58eaad7c58df58dfa8ea549c87996e01dd1077"
)
UNRELEASED_ARTIFACT_SHA256 = "dd6fdef748df5636029673a834ca3632ce44c86d71e4986d70bcdb2ae5607a25"
# Each unreleased-fix advisory reviewed for 3.15.2: its hosted finding, release source file and digest.
UNRELEASED = {
    "CVE-2026-103995": (
        ROOT / "tests/fixtures/grype_conda_python_3_15_2_cve_2026_103995.json",
        RELEASE_COMMIT + "/Lib/http/client.py",
        "f4506633b5fe4fe06add63d9e32ab5e6e7cda84ec1df365da7faa5c1315fdbc5",
    ),
    "CVE-2026-116566": (
        ROOT / "tests/fixtures/grype_conda_python_3_15_2_cve_2026_116566.json",
        RELEASE_COMMIT + "/Lib/socket.py",
        "463dc951122dff8a378862e32461d020a457ef4d80697b3396adca80c87f9e79",
    ),
    "CVE-2026-124249": (
        ROOT / "tests/fixtures/grype_conda_python_3_15_2_cve_2026_124249_fix_3_15_3.json",
        RELEASE_COMMIT + "/Lib/http/cookiejar.py",
        "fd45df08b50b098cee0e6a67d326caa815fd48452dcc8478585196981387dbc0",
    ),
    "CVE-2026-115559": (
        ROOT / "tests/fixtures/grype_conda_python_3_15_2_cve_2026_115559.json",
        RELEASE_COMMIT + "/Lib/imaplib.py",
        "ebb09bab21dbabf7414aca19d8334aea67fa1c21b1cefa83149ad3ae14957570",
    ),
    "CVE-2026-115791": (
        ROOT / "tests/fixtures/grype_conda_python_3_15_2_cve_2026_115791.json",
        RELEASE_COMMIT + "/Lib/gzip.py",
        "4651f4a02316d1be8633bf3a64d57400816859a135afb59d23033660241a9fc9",
    ),
    "CVE-2026-19552": (
        ROOT / "tests/fixtures/grype_conda_python_3_15_2_cve_2026_19552.json",
        RELEASE_COMMIT + "/Lib/ssl.py",
        "1cdaab9afcc26ea540d12444916421357a1fc55da4ad784cb0cd01352bb09db8",
    ),
    "CVE-2026-16052": (
        ROOT / "tests/fixtures/grype_conda_python_3_15_2_cve_2026_16052.json",
        RELEASE_COMMIT + "/Lib/http/cookies.py",
        "e4eab3206b471fd94b04cfbdd99057c0a55a49cc6acb5e3b8cf5370a36cbb3e8",
    ),
    "CVE-2026-107784": (
        ROOT / "tests/fixtures/grype_conda_python_3_15_2_cve_2026_107784.json",
        RELEASE_COMMIT + "/Lib/tarfile.py",
        "2e54eb6be69fe49c5019d186398990ea07562d89d35de9410696544853ba7543",
    ),
}
UNRELEASED_RECORDED, UNRELEASED_SOURCE, UNRELEASED_PROOF_SHA256 = UNRELEASED["CVE-2026-103995"]


def unreleased_record(review_by: str, advisory: str = "CVE-2026-103995") -> str:
    """Return one unreleased-fix record reviewed for 3.15.2, due for review on ``review_by``.

    Parameters
    ----------
    review_by : str
        ISO date written into the record.
    advisory : str, optional
        Advisory of the reviewed record to return.

    Returns
    -------
    str
        TOML table with that one record, identical to the reviewed one apart from the date.
    """
    reviewed = REVIEWED_3_15_2.read_text(encoding="utf-8")
    blocks = ["[[exception]]" + block for block in reviewed.split("[[exception]]")[1:]]
    (record,) = [block for block in blocks if f'advisory = "{advisory}"' in block]
    # The recorded date has passed; every use writes its own.
    dated, count = re.subn(r'review_by = "\d{4}-\d{2}-\d{2}"', f'review_by = "{review_by}"', record)
    assert count == 1
    return dated


def channel_index(*extra: str) -> bytes:
    """Return the recorded conda-forge version list as a package document, with extra versions.

    Parameters
    ----------
    *extra : str
        Versions appended to the recorded list.

    Returns
    -------
    bytes
        JSON document with a ``versions`` member, as the channel API returns it.
    """
    versions = json.loads(CHANNEL_VERSIONS.read_text())["versions"]
    return json.dumps({"versions": [*versions, *extra]}).encode()


def unreleased_checkout(
    tmp_path: Path, review_by: str, advisory: str = "CVE-2026-103995"
) -> tuple[Path, Path, dict[str, str]]:
    """Build a real Git checkout holding the lock and the record, and the installed proof file.

    Parameters
    ----------
    tmp_path : Path
        Disposable root of the checkout and the installed-prefix stand-in.
    review_by : str
        Review date written into the record.
    advisory : str, optional
        Advisory of the committed record and its installed release file.

    Returns
    -------
    tuple
        The checkout, the prefix and the loaded record.
    """
    checkout, prefix = tmp_path / "checkout", tmp_path / "prefix"
    checkout.mkdir()
    shutil.copytree(ROOT / "requirements", checkout / "requirements")
    lock = checkout / LOCK
    lock.parent.mkdir(parents=True)
    lock.write_bytes((ROOT / LOCK).read_bytes())
    table = checkout / EXCEPTION_FILE
    table.parent.mkdir(parents=True)
    table.write_text(unreleased_record(review_by, advisory))
    for argv in (
        ["git", "init", "--initial-branch=main", str(checkout)],
        ["git", "add", "requirements", LOCK],
    ):
        subprocess.run(argv, cwd=checkout, capture_output=True, check=True, timeout=time_limit(600))
    record = load_exceptions(table.read_bytes())[0]
    proof = prefix / record["proof_path"]
    proof.parent.mkdir(parents=True)
    _, source, digest = UNRELEASED[advisory]
    proof.write_bytes(vendor_source(source, digest))
    return checkout, prefix, record


@pytest.mark.parametrize("advisory", sorted(UNRELEASED))
@pytest.mark.parametrize(
    "change",
    ["none", "prerelease", "patch_release", "fixed_release", "bytes", "artifact", "fix", "unused"],
)
def test_unreleased_fix_holds_only_while_the_channel_has_nothing_newer(
    tmp_path: Path, change: str, advisory: str
) -> None:
    """Accept the hosted finding only while the exact release is installed and nothing newer exists.

    Parameters
    ----------
    tmp_path : Path
        Real independent Git checkout and an installed-prefix stand-in.
    change : str
        ``none`` and ``prerelease`` keep the exception valid, since a prerelease is not an
        installable fix. A newer patch or fixed release, altered installed bytes, another artifact,
        another fix boundary or a vanished finding each refuse it.
    advisory : str
        Committed unreleased-fix record and its recorded hosted finding.
    """
    recorded, source, digest = UNRELEASED[advisory]
    data = json.loads(recorded.read_text())
    match, artifact = data["match"], data["artifact"]
    assert match["vulnerability"]["id"] == advisory
    assert artifact["metadata"]["sha256"] == UNRELEASED_ARTIFACT_SHA256
    checkout, prefix, record = unreleased_checkout(tmp_path, due_date(), advisory)
    extra = {
        "prerelease": ("3.16.0rc1",),
        "patch_release": ("3.15.3",),
        "fixed_release": ("3.16.0",),
    }
    index = channel_index(*extra.get(change, ()))
    served: list[str] = []

    def read(url: str, limit: int) -> bytes:
        served.append(url)
        return index if url == CONDA_FORGE_PYTHON_INDEX else read_url(url, limit)

    actual = [copy.deepcopy(match)]
    inventories = {artifact["id"]: copy.deepcopy(artifact)}
    proof = prefix / record["proof_path"]
    if change == "bytes":
        proof.write_bytes(proof.read_bytes() + b"\n")
    elif change == "artifact":
        inventories[artifact["id"]]["metadata"]["sha256"] = "0" * 64
    elif change == "fix":
        other = "3.16.0" if record["fixed_version"] == "3.15.3" else "3.15.3"
        actual[0]["vulnerability"]["fix"]["versions"] = [other]
    elif change == "unused":
        actual.clear()
    decision = conda_lock_decision(checkout, LOCK, actual, inventories, prefix, read)
    if change in {"none", "prerelease"}:
        assert served == [source, CONDA_FORGE_PYTHON_INDEX]
        assert decision["passed"] is True and decision["blocked"] == decision["unused"] == []
        assert decision["accepted"][0]["evidence"] == {
            "holds": True,
            "source": source,
            "proof_sha256": digest,
            "channel": CONDA_FORGE_PYTHON_INDEX,
            "newer_releases": [],
        }
        return
    assert decision["passed"] is False and decision["accepted"] == []
    assert decision["blocked"] or decision["unused"]
    if change in {"patch_release", "fixed_release"}:
        assert decision["blocked"] == [match]


@pytest.mark.parametrize(
    ("versions", "fixed_version", "holds"),
    [
        (["3.16.0"], "3.16.0", True),
        (["3.14.11", "3.15.3", "3.16.0a2"], "3.15.3", True),
        (["3.14.11", "3.15.3", "3.16.0a2"], "3.16.0a2", False),
        (["3.14.11", "3.15.3", "3.16.0a2"], "3.14.11", False),
        (["3.16.0"], "3.15.3", False),
        (["3.15.2"], "3.15.2", False),
        ([], "3.16.0", False),
        ("3.16.0", "3.16.0", False),
        (["3.16.0", 316], "3.16.0", False),
        (["3.16.0", "not a version"], "3.16.0", False),
    ],
)
def test_fix_boundary_is_the_first_listed_fix_above_the_installed_release(
    versions: object, fixed_version: str, holds: bool
) -> None:
    """A record names the installed line's fix, never a later one that passes over a backport.

    Parameters
    ----------
    versions : object
        Grype's ``fix.versions`` member.
    fixed_version : str
        Fixed version a record names for installed python 3.15.2.
    holds : bool
        Whether the record's boundary is the lowest listed fix above 3.15.2.
    """
    assert fix_boundary_holds(versions, "3.15.2", fixed_version) is holds


@pytest.mark.parametrize(
    ("fixture", "fixed_version", "passes"),
    [
        ("grype_conda_python_3_15_2_cve_2026_124249_fix_3_15_3.json", "3.15.3", True),
        ("grype_conda_python_3_15_2_cve_2026_124249_fix_3_15_3.json", "3.16.0a2", False),
        ("grype_conda_python_3_15_2_cve_2026_124249.json", "3.16.0a2", True),
        ("grype_conda_python_3_15_2_cve_2026_124249.json", "3.15.3", False),
    ],
)
def test_cookie_record_follows_the_hosted_fix_list(
    tmp_path: Path, fixture: str, fixed_version: str, passes: bool
) -> None:
    """The cookie record holds only with the boundary each recorded hosted finding lists.

    The earlier finding listed 3.16.0a2 alone. Since 2026-12-10 the hosted finding lists the
    3.14.11 and 3.15.3 backports as well, so a record still naming 3.16.0a2 is refused, as the
    hosted audit of 5cd07528b refused it.

    Parameters
    ----------
    tmp_path : Path
        Real independent Git checkout and an installed-prefix stand-in.
    fixture : str
        Recorded hosted finding under ``tests/fixtures``.
    fixed_version : str
        Boundary written into the committed cookie record.
    passes : bool
        Whether the decision accepts the finding.
    """
    data = json.loads((ROOT / "tests/fixtures" / fixture).read_text())
    checkout, prefix, _ = unreleased_checkout(tmp_path, due_date(), "CVE-2026-124249")
    table = checkout / EXCEPTION_FILE
    text, count = re.subn(
        r'fixed_version = "[^"]+"', f'fixed_version = "{fixed_version}"', table.read_text()
    )
    assert count == 1
    table.write_text(text)
    index = channel_index()

    def read(url: str, limit: int) -> bytes:
        return index if url == CONDA_FORGE_PYTHON_INDEX else read_url(url, limit)

    decision = conda_lock_decision(
        checkout,
        LOCK,
        [data["match"]],
        {data["artifact"]["id"]: data["artifact"]},
        prefix,
        read,
    )
    assert decision["passed"] is passes
    assert decision["blocked"] == ([] if passes else [data["match"]])


def test_oversized_channel_index_is_an_error(tmp_path: Path) -> None:
    """A channel document beyond the size limit stops the audit instead of passing it."""
    data = json.loads(UNRELEASED_RECORDED.read_text())
    checkout, prefix, _ = unreleased_checkout(tmp_path, due_date())

    def read(url: str, limit: int) -> bytes:
        return b"0" * limit if url == CONDA_FORGE_PYTHON_INDEX else read_url(url, limit)

    with pytest.raises(ValueError, match="size limit"):
        conda_lock_decision(
            checkout,
            LOCK,
            [data["match"]],
            {data["artifact"]["id"]: data["artifact"]},
            prefix,
            read,
        )


@pytest.mark.parametrize(
    ("index", "message"),
    [
        (b"[]", "no version list"),
        (b'{"versions": []}', "no version list"),
        (b'{"versions": [3.15]}', "not text"),
        (b'{"versions": ["3.15.2", "not a version"]}', "cannot be ordered"),
    ],
)
def test_unreadable_channel_index_is_refused(index: bytes, message: str) -> None:
    """Channel documents that cannot prove the absence of a newer release are refused.

    Parameters
    ----------
    index : bytes
        Malformed package document.
    message : str
        Expected refusal.
    """
    with pytest.raises(ValueError, match=message):
        newer_vendor_releases(index, "3.15.2")


def test_newer_releases_are_final_releases_in_order() -> None:
    """Only final releases newer than the installed version count, in ascending order."""
    index = channel_index("3.16.0", "3.15.3", "3.16.0rc1", "3.16.0.dev1", "3.14.9")
    assert newer_vendor_releases(index, "3.15.2") == ["3.15.3", "3.16.0"]
    assert newer_vendor_releases(channel_index(), "3.15.2") == []


def test_live_channel_index_is_readable() -> None:
    """The real conda-forge document parses and lists the installed release."""
    index = read_url(CONDA_FORGE_PYTHON_INDEX, 32 * 1024 * 1024 + 1)
    assert len(index) <= 32 * 1024 * 1024
    assert "3.15.2" in json.loads(index)["versions"]
    assert all(isinstance(version, str) for version in newer_vendor_releases(index, "3.15.2"))


Outcome = int | bytes | str


class _ScriptedServer(http.server.ThreadingHTTPServer):
    """Loopback HTTP server that answers each request with its next scripted outcome."""

    def __init__(self, outcomes: list[Outcome]) -> None:
        super().__init__(("127.0.0.1", 0), _ScriptedHandler)
        self.outcomes = outcomes
        self.requests = 0


class _ScriptedHandler(http.server.BaseHTTPRequestHandler):
    """Send an HTTP status, a complete body, a truncated body or no response at all."""

    server: _ScriptedServer

    def do_GET(self) -> None:
        """Answer with the next outcome; ``drop`` closes the connection without a response."""
        self.server.requests += 1
        outcome = self.server.outcomes.pop(0)
        if outcome == "drop":
            self.close_connection = True
            return
        if isinstance(outcome, int):
            self.send_error(outcome)
            return
        if outcome == "truncated":
            body, declared = b"truncated", 64
        else:
            assert isinstance(outcome, bytes)
            body, declared = outcome, len(outcome)
        self.send_response(200)
        self.send_header("Content-Length", str(declared))
        self.end_headers()
        self.wfile.write(body)
        self.close_connection = True

    def log_message(self, format: str, *args: object) -> None:
        """Keep the server's request log out of the test output."""


@contextmanager
def scripted_server(outcomes: list[Outcome]) -> Iterator[tuple[str, _ScriptedServer]]:
    """Serve the scripted outcomes on an ephemeral loopback port until the block ends.

    Parameters
    ----------
    outcomes : list
        One outcome per expected request, in order.

    Yields
    ------
    tuple
        The served address and the running server, whose request count the test reads.
    """
    server = _ScriptedServer(outcomes)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/source", server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=time_limit(300))


@pytest.mark.parametrize(
    "failures",
    [[503], [429, 502], ["drop"], ["truncated"], [408, "drop"], [524], [520, 522]],
)
def test_read_url_repeats_a_temporary_failure(failures: list[Outcome]) -> None:
    """Temporary server or transport failures are repeated until the source is read.

    Parameters
    ----------
    failures : list
        Temporary statuses, a connection closed without a response or a body cut short of
        its declared length, before the real body.
    """
    body = b"vendor source bytes"
    with scripted_server([*failures, body]) as (url, server):
        assert read_url(url, 1024, delays=(0.0, 0.0)) == body
        assert server.requests == len(failures) + 1


@pytest.mark.parametrize("status", [400, 403, 404, 410])
def test_read_url_does_not_repeat_a_lasting_refusal(status: int) -> None:
    """A status that will not change on repetition fails at the first request.

    Parameters
    ----------
    status : int
        Client-error status of the vendor address.
    """
    with scripted_server([status, b"never served"]) as (url, server):
        with pytest.raises(urllib.error.HTTPError) as caught:
            read_url(url, 1024, delays=(0.0, 0.0))
        assert caught.value.code == status and server.requests == 1


@pytest.mark.parametrize(
    ("failure", "error"),
    [(503, urllib.error.HTTPError), ("drop", OSError), ("truncated", http.client.IncompleteRead)],
)
def test_read_url_reports_a_failure_that_outlasts_every_repetition(
    failure: Outcome, error: type[Exception]
) -> None:
    """After the last permitted request the last failure propagates instead of partial data.

    Parameters
    ----------
    failure : int or str
        Temporary failure returned to every request.
    error : type
        Exception the caller receives.
    """
    with scripted_server([failure] * 3) as (url, server):
        with pytest.raises(error):
            read_url(url, 1024, delays=(0.0, 0.0))
        assert server.requests == 3


def test_read_url_keeps_the_size_limit() -> None:
    """A body longer than the limit returns exactly ``limit`` bytes for the caller to reject."""
    with scripted_server([b"x" * 100, b"x" * 8]) as (url, server):
        assert read_url(url, 9, delays=()) == b"x" * 9
        assert read_url(url, 9, delays=()) == b"x" * 8
        assert server.requests == 2


def test_the_channel_index_waits_longer_than_a_vendor_source(tmp_path: Path) -> None:
    """The per-request generated channel index gets its own wait; vendor sources keep the short one.

    On 2026-11-18 the index took 74 s to its first byte while uncached, more than the 30 s every
    read had, so three attempts timed out and the audit stopped. Both addresses are answered by
    this host, and the opener of the network is watched for the wait that it is given.
    """
    addresses = [CONDA_FORGE_PYTHON_INDEX, UNRELEASED_SOURCE]
    script = """
import json, sys, urllib.request
from tests.studio_code_observer import code_starts
from tools.security_scan.advisory_exceptions import read_url
with code_starts(urllib.request.urlopen, arguments=("url", "timeout")) as starts:
    bodies = [read_url(address, 8, delays=()).decode() for address in sys.argv[1:]]
print(json.dumps({"bodies": bodies, "starts": [[s["url"], s["timeout"]] for s in starts]}))
"""
    with public_hosts(tmp_path, {address: (200, b"{}") for address in addresses}) as hosts:
        answer = run_in_installation(
            REPOSITORY / "src", script, *addresses, environment=hosts.environment
        )
    assert answer["bodies"] == ["{}", "{}"]
    assert answer["starts"] == [
        [CONDA_FORGE_PYTHON_INDEX, CHANNEL_INDEX_TIMEOUT_SECONDS],
        [UNRELEASED_SOURCE, SOURCE_TIMEOUT_SECONDS],
    ]
    assert hosts.addresses == addresses
    assert CHANNEL_INDEX_TIMEOUT_SECONDS >= 2 * 74 and SOURCE_TIMEOUT_SECONDS == 30


def test_every_unreleased_fix_shares_one_channel_snapshot(tmp_path: Path) -> None:
    """All holding unreleased-fix records read the channel index once, not once each."""
    first, *others = sorted(UNRELEASED)
    checkout, prefix, _ = unreleased_checkout(tmp_path, due_date(), first)
    table = checkout / EXCEPTION_FILE
    table.write_text(
        table.read_text() + "".join(unreleased_record(due_date(), other) for other in others)
    )
    records = load_exceptions(table.read_bytes())
    assert [record["advisory"] for record in records] == sorted(UNRELEASED)
    matches, inventories = [], {}
    for record in records:
        recorded, source, digest = UNRELEASED[record["advisory"]]
        data = json.loads(recorded.read_text())
        matches.append(data["match"])
        inventories[data["artifact"]["id"]] = data["artifact"]
        proof = prefix / record["proof_path"]
        proof.parent.mkdir(parents=True, exist_ok=True)
        proof.write_bytes(vendor_source(source, digest))
    served: list[str] = []

    def read(url: str, limit: int) -> bytes:
        served.append(url)
        return channel_index() if url == CONDA_FORGE_PYTHON_INDEX else read_url(url, limit)

    decision = conda_lock_decision(checkout, LOCK, matches, inventories, prefix, read)
    assert decision["passed"] is True and len(decision["accepted"]) == len(UNRELEASED)
    assert served == [
        UNRELEASED[first][1],
        CONDA_FORGE_PYTHON_INDEX,
        *(UNRELEASED[other][1] for other in others),
    ]


@pytest.mark.parametrize(
    ("advisory", "original", "replacement", "message"),
    [
        ("CVE-2026-103995", 'version = "3.15.2"', 'version = "3.16.0"', "already contains"),
        (
            "CVE-2026-103995",
            'advisory = "CVE-2026-103995"',
            'advisory = "CVE-2025-15367"',
            "source",
        ),
        ("CVE-2026-103995", "/Lib/http/client.py", "/Lib/poplib.py", "vendor source"),
        ("CVE-2026-103995", "/Lib/http/client.py", "/Lib/socket.py", "vendor source"),
        ("CVE-2026-103995", '"vendor_fix_unreleased"', '"fixed_code_present"', "vendor source"),
        ("CVE-2026-116566", 'version = "3.15.2"', 'version = "3.16.0"', "already contains"),
        ("CVE-2026-116566", 'advisory = "CVE-2026-116566"', 'advisory = "CVE-2026-1"', "source"),
        ("CVE-2026-116566", "/Lib/socket.py", "/Lib/http/client.py", "vendor source"),
        ("CVE-2026-116566", '"vendor_fix_unreleased"', '"fixed_code_present"', "vendor source"),
        ("CVE-2026-124249", 'version = "3.15.2"', 'version = "3.16.0"', "already contains"),
        ("CVE-2026-124249", "/Lib/http/cookiejar.py", "/Lib/http/client.py", "vendor source"),
        ("CVE-2026-124249", '"vendor_fix_unreleased"', '"fixed_code_present"', "vendor source"),
        ("CVE-2026-115559", 'version = "3.15.2"', 'version = "3.16.0"', "already contains"),
        ("CVE-2026-115559", "/Lib/imaplib.py", "/Lib/poplib.py", "vendor source"),
        ("CVE-2026-115559", '"vendor_fix_unreleased"', '"fixed_code_present"', "vendor source"),
        ("CVE-2026-115791", 'version = "3.15.2"', 'version = "3.16.0"', "already contains"),
        ("CVE-2026-115791", "/Lib/gzip.py", "/Lib/ssl.py", "vendor source"),
        ("CVE-2026-115791", '"vendor_fix_unreleased"', '"fixed_code_present"', "vendor source"),
        ("CVE-2026-19552", 'version = "3.15.2"', 'version = "3.16.0"', "already contains"),
        ("CVE-2026-19552", "/Lib/ssl.py", "/Lib/gzip.py", "vendor source"),
        ("CVE-2026-19552", '"vendor_fix_unreleased"', '"fixed_code_present"', "vendor source"),
        ("CVE-2026-16052", 'version = "3.15.2"', 'version = "3.16.0"', "already contains"),
        ("CVE-2026-16052", "/Lib/http/cookies.py", "/Lib/http/cookiejar.py", "vendor source"),
        ("CVE-2026-16052", '"vendor_fix_unreleased"', '"fixed_code_present"', "vendor source"),
        ("CVE-2026-107784", 'version = "3.15.2"', 'version = "3.16.0"', "already contains"),
        ("CVE-2026-107784", "/Lib/tarfile.py", "/Lib/zipfile.py", "vendor source"),
        ("CVE-2026-107784", '"vendor_fix_unreleased"', '"fixed_code_present"', "vendor source"),
    ],
)
def test_unreleased_fix_scope_cannot_be_broadened(
    advisory: str, original: str, replacement: str, message: str
) -> None:
    """Each unreleased-fix advisory admits only its own source file and an unfixed version.

    Parameters
    ----------
    advisory : str
        Committed record under change.
    original : str
        Exact field of the committed record.
    replacement : str
        Candidate that removes a required boundary, including another advisory's source.
    message : str
        Expected refusal.
    """
    raw = unreleased_record(due_date(), advisory)
    assert original in raw and len(load_exceptions(raw.encode())) == 1
    with pytest.raises(ValueError, match=message):
        load_exceptions(raw.replace(original, replacement).encode())


def test_reviewed_and_committed_tables_name_each_unreleased_advisory_once() -> None:
    """The reviewed table has one record per recorded finding; the current one also covers the new HTTP finding."""
    due = (datetime.now(timezone.utc).date() + timedelta(days=14)).isoformat()
    reviewed = "".join(unreleased_record(due, advisory) for advisory in sorted(UNRELEASED))
    assert [row["advisory"] for row in load_exceptions(reviewed.encode())] == sorted(UNRELEASED)
    committed = load_exceptions((ROOT / EXCEPTION_FILE).read_bytes())
    unreleased = [
        row["advisory"]
        for row in committed
        if (row["lock"], row["reason"]) == (LOCK, "vendor_fix_unreleased")
    ]
    assert len(unreleased) == len(set(unreleased))
    assert set(unreleased) <= set(UNRELEASED) | {"CVE-2026-147483"}


def test_unreleased_fix_review_cannot_exceed_two_weeks() -> None:
    """A review date beyond fourteen days is refused; fourteen days is accepted."""
    today = datetime.now(timezone.utc).date()
    assert load_exceptions(unreleased_record((today + timedelta(days=14)).isoformat()).encode())
    with pytest.raises(ValueError, match="exceeds two weeks"):
        load_exceptions(unreleased_record((today + timedelta(days=15)).isoformat()).encode())


def test_table_rewritten_during_verification_is_an_error(tmp_path: Path) -> None:
    """A table that changes while its proofs are read is refused rather than trusted."""
    data = json.loads(UNRELEASED_RECORDED.read_text())
    checkout, prefix, _ = unreleased_checkout(tmp_path, due_date())
    table = checkout / EXCEPTION_FILE

    def read(url: str, limit: int) -> bytes:
        table.write_text(table.read_text() + "\n")
        return channel_index() if url == CONDA_FORGE_PYTHON_INDEX else read_url(url, limit)

    with pytest.raises(ValueError, match="changed during its verification"):
        conda_lock_decision(
            checkout,
            LOCK,
            [data["match"]],
            {data["artifact"]["id"]: data["artifact"]},
            prefix,
            read,
        )


BACKPORT_COMMIT = (
    "https://raw.githubusercontent.com/python/cpython/3c3c05ec04b647b404a16fc93ec6ab8bd2e1e2d3"
)
BACKPORT_ARTIFACT_SHA256 = "56dd704093210cbc25ef7a23826f2b767d125e48fe869c1a241e9f22c7ebe0bd"
# Each advisory CPython 3.15.3 fixes by a backport: installed proof path, release file and digest.
BACKPORTED = {
    "CVE-2026-103995": (
        "lib/python3.15/http/client.py",
        BACKPORT_COMMIT + "/Lib/http/client.py",
        "a7cbea0d057eb87747c590e88cbf8a24e2e35ca3bc26b99b69f21c91a0f1c857",
    ),
    "CVE-2026-116566": (
        "lib/python3.15/socket.py",
        BACKPORT_COMMIT + "/Lib/socket.py",
        "5505ab72fad4d3f96becab4510cf3c6c9df902078a0b3d170f53cf0bfe641d28",
    ),
    "CVE-2026-115559": (
        "lib/python3.15/imaplib.py",
        BACKPORT_COMMIT + "/Lib/imaplib.py",
        "18b47ca17656420e36eeaddcfb172751a6b88478d5761a7b4d733c590a274de9",
    ),
    "CVE-2026-115791": (
        "lib/python3.15/gzip.py",
        BACKPORT_COMMIT + "/Lib/gzip.py",
        "6a9f2ca536b1db70a773427952aee435a35fe8a8f4703facabe256918750e1c8",
    ),
    "CVE-2026-16052": (
        "lib/python3.15/http/cookies.py",
        BACKPORT_COMMIT + "/Lib/http/cookies.py",
        "bcb82cbcf4002a53d00796de80ff4deadf323990e386e57b8f789db886b05588",
    ),
    "CVE-2026-107784": (
        "lib/python3.15/tarfile.py",
        BACKPORT_COMMIT + "/Lib/tarfile.py",
        "f5bcac71ef3ffff786a92fabe16dfd93b9ef9497a39d2843ebecb99179fdaa26",
    ),
}


def backported_record(review_by: str, advisory: str = "CVE-2026-103995") -> str:
    """Return one backported-fix record for python 3.15.3, due for review on ``review_by``.

    Parameters
    ----------
    review_by : str
        ISO date written into the record.
    advisory : str, optional
        Advisory the record names.

    Returns
    -------
    str
        TOML table with that one record.
    """
    proof_path, source, digest = BACKPORTED[advisory]
    return (
        "[[exception]]\n"
        f'lock = "{LOCK}"\n'
        'package = "python"\n'
        'version = "3.15.3"\n'
        f'advisory = "{advisory}"\n'
        f'artifact_sha256 = "{BACKPORT_ARTIFACT_SHA256}"\n'
        'reason = "backported_fix_present"\n'
        'fixed_version = "3.16.0"\n'
        f'proof_path = "{proof_path}"\n'
        f'proof_sha256 = "{digest}"\n'
        f'source = "{source}"\n'
        f'review_by = "{review_by}"\n'
        'rationale = "CPython 3.15.3 contains the vendor fix; the database lists only 3.16.0."\n'
    )


def backported_finding(advisory: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return the hosted 3.15.2 finding of an advisory, restated for the 3.15.3 package.

    No Grype match of python 3.15.3 is recorded in this repository. The match and the Syft
    identity are the recorded ones of 3.15.2 with three fields replaced: the package version
    in both, and the package digest. Grype reported the same fix list, ``["3.16.0"]``, for
    3.15.3 when the reviewer of this change ran the hosted audit on 2026-12-14.

    Parameters
    ----------
    advisory : str
        Advisory whose recorded finding is restated.

    Returns
    -------
    tuple
        The match and the artifact identity.
    """
    recorded, _source, _digest = UNRELEASED[advisory]
    data = json.loads(recorded.read_text())
    match, artifact = copy.deepcopy(data["match"]), copy.deepcopy(data["artifact"])
    assert match["vulnerability"]["fix"]["versions"] == ["3.16.0"]
    match["artifact"]["version"] = artifact["version"] = "3.15.3"
    artifact["metadata"]["sha256"] = BACKPORT_ARTIFACT_SHA256
    return match, artifact


@pytest.mark.parametrize("advisory", sorted(BACKPORTED))
@pytest.mark.parametrize(
    "change", ["none", "earlier_release", "bytes", "artifact", "fix", "version", "unused"]
)
def test_backported_fix_holds_only_for_the_release_that_carries_it(
    tmp_path: Path, change: str, advisory: str
) -> None:
    """Accept a finding only while the installed file is the one of the fixed release.

    Parameters
    ----------
    tmp_path : Path
        Real independent Git checkout and an installed-prefix stand-in.
    change : str
        ``none`` keeps the exception valid. The file of the earlier release, which lacks the
        fix, altered installed bytes, another package, another fix boundary, a finding for
        another version or a vanished finding each refuse it.
    advisory : str
        Advisory whose backported fix the record claims.
    """
    proof_path, source, digest = BACKPORTED[advisory]
    checkout, prefix = tmp_path / "checkout", tmp_path / "prefix"
    checkout.mkdir()
    shutil.copytree(ROOT / "requirements", checkout / "requirements")
    lock = checkout / LOCK
    lock.parent.mkdir(parents=True)
    lock.write_bytes((ROOT / LOCK).read_bytes())
    table = checkout / EXCEPTION_FILE
    table.parent.mkdir(parents=True)
    table.write_text(backported_record(due_date(), advisory))
    for argv in (
        ["git", "init", "--initial-branch=main", str(checkout)],
        ["git", "add", "requirements", LOCK],
    ):
        subprocess.run(argv, cwd=checkout, capture_output=True, check=True, timeout=time_limit(600))
    proof = prefix / proof_path
    proof.parent.mkdir(parents=True)
    proof.write_bytes(vendor_source(source, digest))
    match, artifact = backported_finding(advisory)
    actual = [match]
    inventories = {artifact["id"]: artifact}
    served: list[str] = []

    def read(url: str, limit: int) -> bytes:
        served.append(url)
        return read_url(url, limit)

    if change == "earlier_release":
        _recorded, earlier_source, earlier_digest = UNRELEASED[advisory]
        proof.write_bytes(vendor_source(earlier_source, earlier_digest))
    elif change == "bytes":
        proof.write_bytes(proof.read_bytes() + b"\n")
    elif change == "artifact":
        artifact["metadata"]["sha256"] = "0" * 64
    elif change == "fix":
        match["vulnerability"]["fix"]["versions"] = ["3.15.4", "3.16.0"]
    elif change == "version":
        match["artifact"]["version"] = "3.15.2"
    elif change == "unused":
        actual.clear()
    decision = conda_lock_decision(checkout, LOCK, actual, inventories, prefix, read)
    if change == "none":
        # No channel read: a release that carries the fix needs no proof that none is newer.
        assert served == [source]
        assert decision["passed"] is True and decision["blocked"] == decision["unused"] == []
        assert decision["accepted"][0]["reason"] == "backported_fix_present"
        assert decision["accepted"][0]["evidence"] == {
            "holds": True,
            "source": source,
            "proof_sha256": digest,
        }
        return
    assert decision["passed"] is False and decision["accepted"] == []
    assert decision["blocked"] or decision["unused"]
    assert CONDA_FORGE_PYTHON_INDEX not in served


@pytest.mark.parametrize(
    ("original", "replacement", "message"),
    [
        (
            "3c3c05ec04b647b404a16fc93ec6ab8bd2e1e2d3",
            "5e58eaad7c58df58dfa8ea549c87996e01dd1077",
            "vendor source",
        ),
        ('version = "3.15.3"', 'version = "3.16.0"', "already contains"),
        ('reason = "backported_fix_present"', 'reason = "fixed_code_present"', "vendor source"),
        ('advisory = "CVE-2026-103995"', 'advisory = "CVE-2026-19552"', "vendor source"),
    ],
    ids=["earlier-release-commit", "at-the-listed-fix", "another-reason", "another-advisory"],
)
def test_backported_fix_scope_cannot_be_broadened(
    original: str, replacement: str, message: str
) -> None:
    """A backported-fix record names one advisory, one release commit and a version below the fix.

    Parameters
    ----------
    original : str
        Text of the valid record.
    replacement : str
        Text that broadens or mislabels it.
    message : str
        A pattern the refusal must match.
    """
    raw = backported_record(due_date())
    assert original in raw and len(load_exceptions(raw.encode())) == 1
    with pytest.raises(ValueError, match=message):
        load_exceptions(raw.replace(original, replacement).encode())


def test_backported_fix_review_cannot_exceed_two_weeks() -> None:
    """A backported-fix record lapses within fourteen days, like an unreleased-fix record."""
    today = datetime.now(timezone.utc).date()
    assert load_exceptions(backported_record((today + timedelta(days=14)).isoformat()).encode())
    with pytest.raises(ValueError, match="exceeds two weeks"):
        load_exceptions(backported_record((today + timedelta(days=15)).isoformat()).encode())


def test_the_committed_table_holds_only_known_advisories_bound_to_the_locked_python() -> None:
    """Every record of the Mojo lock names its python package and a tested advisory, once."""
    lock = (ROOT / LOCK).read_text(encoding="utf-8")
    table = load_exceptions((ROOT / EXCEPTION_FILE).read_bytes())
    records = [row for row in table if row["lock"] == LOCK]
    scopes = [(row["advisory"], row["reason"]) for row in records]
    assert len(scopes) == len(set(scopes))
    for row in records:
        if row["advisory"] == "CVE-2026-147483":
            assert row["reason"] == "vendor_fix_unreleased"
            assert row["fixed_version"] == "3.16.0"
            assert row["version"] == "3.15.3"
            assert row["artifact_sha256"] == BACKPORT_ARTIFACT_SHA256
            assert (row["proof_path"], row["source"], row["proof_sha256"]) == BACKPORTED[
                "CVE-2026-103995"
            ]
        else:
            assert row["advisory"] in UNRELEASED
        assert f"sha256: {row['artifact_sha256']}" in lock
        assert f"/python-{row['version']}-" in lock
        if row["reason"] == "backported_fix_present":
            assert (row["proof_path"], row["source"], row["proof_sha256"]) == BACKPORTED[
                row["advisory"]
            ]


def test_refusal_summary_names_blocked_findings_and_unused_records() -> None:
    """A refused lock is reported by advisory, package, version, listed fixes and unused records."""
    recorded = json.loads(
        (ROOT / "tests/fixtures/grype_conda_python_3_15_2_cve_2026_19552.json").read_text()
    )
    match = recorded["match"]
    without_fix = {"vulnerability": {"id": "CVE-0000-0000"}, "artifact": {"name": "python"}}
    decision = {
        "passed": False,
        "blocked": [match, without_fix],
        "unused": [{"advisory": "CVE-2026-103995", "version": "3.15.2"}],
    }
    summary = _refusal_summary(LOCK, decision)
    assert summary == {
        "lock": LOCK,
        "blocked": [
            {
                "advisory": "CVE-2026-19552",
                "package": "python",
                "version": "3.15.2",
                "fix_versions": match["vulnerability"]["fix"]["versions"],
            },
            {
                "advisory": "CVE-0000-0000",
                "package": "python",
                "version": None,
                "fix_versions": None,
            },
        ],
        "unused": ["CVE-2026-103995"],
    }
    assert summary["blocked"][0]["fix_versions"]
    assert _refusal_summary(LOCK, {"passed": False}) == {"lock": LOCK, "blocked": [], "unused": []}
