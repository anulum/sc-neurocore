# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Findings that a locked Conda package answers itself

"""Accept a finding of a version number only while the package shows why it does not apply.

``tests/fixtures/conda_packages_with_findings.json`` holds three findings of the audit of
``tools/meep/pixi.lock`` as Grype reported them, with the identity of each package, the origin and
the source section of its recipe and, for pixman, the list of its files. The patches and the source
of the test program are read from their immutable addresses.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import shutil
import subprocess
import tomllib
from typing import Any

import pytest

from tools.host_limits import time_limit
from tools.security_scan.advisory_exceptions import (
    CONDA_FORGE_PYTHON_INDEX,
    EXCEPTION_FILE,
    conda_lock_decision,
    load_exceptions,
    newer_vendor_releases,
    read_url,
)

ROOT = Path(__file__).resolve().parents[2]
LOCK = "tools/meep/pixi.lock"
PATCHED = ["CVE-2026-55200", "CVE-2026-85091"]
PROGRAM = "CVE-2023-37769"


def recorded(advisory: str) -> dict[str, Any]:
    """Return one recorded finding with what its package says about itself."""
    path = ROOT / "tests/fixtures/conda_packages_with_findings.json"
    packages: dict[str, dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))
    return packages[advisory]


def committed_record(advisory: str, /, **changes: str) -> str:
    """Return the record of an advisory in the committed table, due in two weeks, as TOML.

    Parameters
    ----------
    advisory : str
        Advisory that the record names.
    **changes : str
        Fields to write with another value.

    Returns
    -------
    str
        A table that holds this record alone.
    """
    rows = tomllib.loads((ROOT / EXCEPTION_FILE).read_text(encoding="utf-8"))["exception"]
    (row,) = (row for row in rows if (row["lock"], row["advisory"]) == (LOCK, advisory))
    due = (datetime.now(timezone.utc).date() + timedelta(days=14)).isoformat()
    fields = {**row, "review_by": due, **changes}
    return "[[exception]]\n" + "".join(
        f"{name} = {json.dumps(value)}\n" for name, value in fields.items()
    )


def checkout_with(tmp_path: Path, table: str) -> Path:
    """Make a repository that holds the Meep lock and one table of exceptions."""
    checkout = tmp_path / "checkout"
    shutil.copytree(ROOT / "requirements", checkout / "requirements")
    lock = checkout / LOCK
    lock.parent.mkdir(parents=True)
    lock.write_bytes((ROOT / LOCK).read_bytes())
    path = checkout / EXCEPTION_FILE
    path.parent.mkdir(parents=True)
    path.write_text(table, encoding="utf-8")
    for argv in (
        ["git", "init", "--initial-branch=main", str(checkout)],
        ["git", "add", "requirements", LOCK],
    ):
        subprocess.run(argv, cwd=checkout, capture_output=True, check=True, timeout=time_limit(600))
    return checkout


def unpack(tmp_path: Path, advisory: str) -> tuple[dict[str, Any], Path]:
    """Lay out what a package keeps of its recipe, with the patch from the recipe repository.

    Parameters
    ----------
    tmp_path : Path
        Folder of the test.
    advisory : str
        One of the advisories whose fix is a patch.

    Returns
    -------
    tuple
        The recorded package, which names the folder, and the patch in it.
    """
    package = recorded(advisory)
    (row,) = load_exceptions(committed_record(advisory).encode())
    folder = tmp_path / "unpacked"
    patch = folder / row["proof_path"]
    patch.parent.mkdir(parents=True)
    patch.write_bytes(read_url(row["source"], 1 << 20))
    (folder / "info/about.json").write_text(
        json.dumps({"extra": package["origin"]}), encoding="utf-8"
    )
    (folder / "info/recipe/meta.yaml").write_text(package["recipe"], encoding="utf-8")
    package["artifact"]["metadata"]["extracted_package_dir"] = str(folder)
    return package, patch


def decide(checkout: Path, package: dict[str, Any], prefix: Path) -> dict[str, Any]:
    """Return the decision of the audit about the finding of one package."""
    artifact = package["artifact"]
    return conda_lock_decision(
        checkout, LOCK, [package["match"]], {artifact["id"]: artifact}, prefix
    )


@pytest.mark.parametrize("advisory", PATCHED)
@pytest.mark.parametrize(
    "change",
    ["none", "not_applied", "other_commit", "bytes", "missing", "symlink", "artifact", "fix"],
)
def test_a_patch_counts_only_while_the_recipe_of_the_package_applies_it(
    tmp_path: Path, advisory: str, change: str
) -> None:
    """A patch that is altered, absent or not applied leaves the finding in place."""
    package, patch = unpack(tmp_path, advisory)
    about = tmp_path / "unpacked/info/about.json"
    recipe = tmp_path / "unpacked/info/recipe/meta.yaml"
    if change == "not_applied":
        lines = recipe.read_text(encoding="utf-8").splitlines(keepends=True)
        recipe.write_text("".join(line for line in lines if patch.name not in line))
    elif change == "other_commit":
        about.write_text(about.read_text().replace(package["origin"]["sha"], "0" * 40))
    elif change == "bytes":
        patch.write_bytes(patch.read_bytes() + b"\n")
    elif change == "missing":
        patch.unlink()
    elif change == "symlink":
        patch.symlink_to(patch.rename(tmp_path / "elsewhere"))
    elif change == "artifact":
        package["artifact"]["metadata"]["sha256"] = "0" * 64
    elif change == "fix":
        package["match"]["vulnerability"]["fix"]["versions"] = ["1.12.0"]
    decision = decide(checkout_with(tmp_path, committed_record(advisory)), package, tmp_path)
    assert decision["passed"] is (change == "none")
    assert decision["unused"] == []
    if change == "none":
        (accepted,) = decision["accepted"]
        (row,) = load_exceptions(committed_record(advisory).encode())
        assert accepted["reason"] == "recipe_patch_present"
        assert accepted["evidence"] == {
            "holds": True,
            "source": row["source"],
            "proof_sha256": row["proof_sha256"],
        }
    else:
        assert decision["blocked"] == [package["match"]]


def test_a_recipe_with_several_sources_names_its_patches_in_any_of_them(tmp_path: Path) -> None:
    """Conda recipes may list their sources, and a source may have no patch."""
    package, patch = unpack(tmp_path, "CVE-2026-85091")
    recipe = tmp_path / "unpacked/info/recipe/meta.yaml"
    recipe.write_text(
        "source:\n  - url: https://example.org/data.tar.gz\n"
        f"  - url: https://example.org/zlib.tar.gz\n    patches:\n      - patches/{patch.name}\n",
        encoding="utf-8",
    )
    table = committed_record("CVE-2026-85091")
    checkout = checkout_with(tmp_path, table)
    assert decide(checkout, package, tmp_path)["passed"] is True
    recipe.write_text("package:\n  name: zlib\n", encoding="utf-8")
    assert decide(checkout, package, tmp_path)["passed"] is False


@pytest.mark.parametrize("change", ["none", "program", "installed_program", "no_files", "source"])
def test_a_missing_program_counts_only_while_the_package_does_not_hold_it(
    tmp_path: Path, change: str
) -> None:
    """The finding returns when a build of the package brings the program along."""
    package, table = recorded(PROGRAM), committed_record(PROGRAM)
    metadata = package["artifact"]["metadata"]
    if change == "program":
        metadata["files"].append("bin/stress-test")
    elif change == "installed_program":
        metadata["files"].append("libexec/installed-tests/pixman/stress-test.exe")
    elif change == "no_files":
        metadata["files"] = []
    elif change == "source":
        table = committed_record(PROGRAM, proof_sha256="0" * 64)
    decision = decide(checkout_with(tmp_path, table), package, tmp_path)
    assert decision["passed"] is (change == "none")
    if change == "none":
        assert decision["accepted"][0]["reason"] == "affected_program_absent"
    else:
        assert decision["blocked"] == [package["match"]]


@pytest.mark.parametrize(
    ("advisory", "changes", "message"),
    [
        ("CVE-2026-55200", {"package": "python"}, "reason or package"),
        ("CVE-2026-55200", {"package": "zlib"}, "vendor source"),
        ("CVE-2026-55200", {"advisory": "CVE-2026-55199"}, "vendor source"),
        ("CVE-2026-55200", {"advisory": "CVE-2026-85091"}, "vendor source"),
        ("CVE-2026-55200", {"reason": "affected_program_absent"}, "vendor source"),
        ("CVE-2026-55200", {"reason": "fixed_code_present"}, "reason or package"),
        ("CVE-2026-55200", {"fixed_version": "1.11.1"}, "already contains"),
        ("CVE-2026-55200", {"review_by": "2099-01-01"}, "exceeds two weeks"),
        (PROGRAM, {"source": "https://example.org/stress-test.c"}, "vendor source"),
        ("CVE-2026-19552", {"fixed_version": "none listed"}, "Invalid version"),
        ("CVE-2026-19552", {"package": "libssh2"}, "reason or package"),
    ],
)
def test_the_scope_of_a_package_record_cannot_be_broadened(
    advisory: str, changes: dict[str, str], message: str
) -> None:
    """A record names one package, one advisory and the one address that proves it."""
    assert len(load_exceptions(committed_record(advisory).encode())) == 1
    with pytest.raises(ValueError, match=message):
        load_exceptions(committed_record(advisory, **changes).encode())


@pytest.mark.parametrize(
    ("releases", "holds"),
    [(["3.14.11"], True), (["3.14.11", "3.15.3"], True), (["3.14.11", "3.14.12"], False)],
)
def test_the_meep_lock_waits_for_the_next_release_of_its_own_line(
    tmp_path: Path, releases: list[str], holds: bool
) -> None:
    """Meep has no build for Python 3.15, so only a newer 3.14 release ends the wait."""
    advisory = "CVE-2026-19552"
    (row,) = load_exceptions(committed_record(advisory).encode())
    data = json.loads(
        (ROOT / "tests/fixtures/grype_conda_python_3_15_2_cve_2026_19552.json").read_text()
    )
    # The recorded finding of another release, with the version and the digest of this one.
    match, artifact = data["match"], data["artifact"]
    match["artifact"]["version"] = artifact["version"] = row["version"]
    artifact["metadata"]["sha256"] = row["artifact_sha256"]
    installed = tmp_path / "prefix" / row["proof_path"]
    installed.parent.mkdir(parents=True)
    installed.write_bytes(read_url(row["source"], 1 << 20))

    def read(url: str, limit: int) -> bytes:
        if url == CONDA_FORGE_PYTHON_INDEX:
            return json.dumps({"versions": releases}).encode()
        return read_url(url, limit)

    decision = conda_lock_decision(
        checkout_with(tmp_path, committed_record(advisory)),
        LOCK,
        [match],
        {artifact["id"]: artifact},
        tmp_path / "prefix",
        read,
    )
    assert decision["passed"] is holds


def test_a_release_line_limits_the_newer_releases() -> None:
    """Without a line, every newer release counts."""
    index = json.dumps({"versions": ["3.14.10", "3.14.12", "3.15.3", "3.14.13rc1"]}).encode()
    assert newer_vendor_releases(index, "3.14.11") == ["3.14.12", "3.15.3"]
    assert newer_vendor_releases(index, "3.14.11", "3.14") == ["3.14.12"]


def test_every_record_of_the_meep_lock_names_its_locked_package() -> None:
    """The digest and the version in each record are those of the lock."""
    lock = (ROOT / LOCK).read_text(encoding="utf-8")
    records = [
        row for row in load_exceptions((ROOT / EXCEPTION_FILE).read_bytes()) if row["lock"] == LOCK
    ]
    assert {row["package"] for row in records} == {"libssh2", "pixman", "python", "zlib"}
    for row in records:
        name = f"/{row['package']}-{row['version']}-"
        line = lock.index(f"  sha256: {row['artifact_sha256']}\n")
        assert name in lock[lock.rindex("- conda: ", 0, line) : line], row["advisory"]
