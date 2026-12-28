# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Runtime package lock tests

"""Check the exported runtime against real tracked requirements and distribution files."""

from __future__ import annotations

from hashlib import sha256
import subprocess
import sys
import tomllib

import pytest
import tomli_w

from tools.header_year import settled_text, year_problem
from tools.host_limits import time_limit
from tools.runtime_lock import LOCK, PROFILE, ROOT, check_groups, render_export, validate_export
from tools.security_scan.locked_dependency_inventory import inventory_locks
from tools.security_scan.python_dependency_profiles import read_dependency_profile


def test_check_and_inventory_agree() -> None:
    """Run the offline command and verify the digest reported to the auditor."""
    subprocess.run(
        [sys.executable, "-m", "tools.runtime_lock", "--check"],
        cwd=ROOT,
        check=True,
        timeout=time_limit(30),
    )
    lock = next(item for item in inventory_locks(ROOT) if item.path == LOCK)
    assert lock.ecosystem == "python"
    assert lock.sha256 == sha256((ROOT / LOCK).read_bytes()).hexdigest()


def test_the_committed_lock_is_what_the_export_writes() -> None:
    """Render the committed packages again and get the committed file with its header."""
    committed = (ROOT / LOCK).read_text(encoding="utf-8")
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    rendered = render_export(tomllib.loads(committed)["packages"], project)
    # REUSE-IgnoreStart
    assert rendered.startswith("# SPDX-License-Identifier: AGPL-3.0-or-later\n")
    # REUSE-IgnoreEnd
    assert year_problem(rendered) is None
    assert settled_text(rendered, ROOT / LOCK) == committed


@pytest.mark.parametrize("field", ["dev", "assurance", "dependencies"])
def test_dependency_drift(field: str) -> None:
    """Reject drift in either group or an incompatible runtime floor."""
    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    if field == "dependencies":
        metadata["project"][field].append("numpy<1")
    else:
        metadata["dependency-groups"][field].pop()
    with pytest.raises(ValueError, match="differs|does not satisfy"):
        check_groups(ROOT, metadata, read_dependency_profile(ROOT, PROFILE))


@pytest.mark.parametrize(
    "change, refusal",
    [
        ("header", "header"),
        ("missing", "Missing runtime packages"),
        ("duplicate", "repeated"),
        ("name", "name"),
        ("version", "version"),
        ("sdist", "Missing distributions"),
        ("wheel", "Invalid wheel"),
    ],
)
def test_reject_changed_export(change: str, refusal: str) -> None:
    """Mutate a real distribution entry and require a specific refusal."""
    document = tomllib.loads((ROOT / LOCK).read_text(encoding="utf-8"))
    packages = document["packages"]
    first = packages[0]
    match change:
        case "header":
            document["lock-version"] = "2.0"
        case "missing":
            packages.pop()
        case "duplicate":
            packages.append(first)
        case "name":
            first.pop("name")
        case "version":
            first["version"] = packages[1]["version"] + ".1"
        case "sdist":
            first["sdist"] = []
        case "wheel":
            first["wheels"] = ["redirect"]
    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    with pytest.raises(ValueError, match=refusal):
        validate_export(
            tomli_w.dumps(document).encode(),
            read_dependency_profile(ROOT, PROFILE),
            metadata["project"],
        )


@pytest.mark.parametrize(
    "change, refusal",
    [
        ("url", "distribution URL"),
        ("filename", "does not match"),
        ("alternative", "PyPI URL"),
        ("hash", "hashes differ"),
        ("algorithm", "SHA-256"),
    ],
)
def test_reject_changed_distribution(change: str, refusal: str) -> None:
    """Refuse distribution redirects and incorrect digest declarations."""
    document = tomllib.loads((ROOT / LOCK).read_text(encoding="utf-8"))
    packages = document["packages"]
    first = packages[0]
    wheel = first["wheels"][0]
    match change:
        case "url":
            wheel["url"] = wheel["url"].replace("https:", "http:")
        case "filename":
            wheel["url"] = packages[1]["wheels"][0]["url"]
        case "alternative":
            wheel["path"] = wheel["url"].split("/")[-1]
        case "hash":
            wheel["hashes"] = first["sdist"]["hashes"]
        case "algorithm":
            wheel["hashes"] = {"md5": wheel["hashes"]["sha256"][:32]}
    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    with pytest.raises(ValueError, match=refusal):
        validate_export(
            tomli_w.dumps(document).encode(),
            read_dependency_profile(ROOT, PROFILE),
            metadata["project"],
        )
