# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Python runtime lock export

"""Export the audited runtime profile to PEP 751 and check it offline."""

from __future__ import annotations

import argparse
from http.client import HTTPSConnection
import json
from pathlib import Path
import re
import tomllib
from typing import Any

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name, parse_sdist_filename, parse_wheel_filename

from tools.header_year import write_settled
from tools.security_scan.python_dependency_profiles import (
    DependencyProfile,
    PinnedDependency,
    read_dependency_profile,
)
from tools.spdx_header_audit import direct_header_text

ROOT = Path(__file__).resolve().parents[1]
PROFILE = "requirements/runtime.txt"
LOCK = "pylock.toml"
TITLE = "Runtime lock of the package"
CREATOR = "sc-neurocore"
URL = re.compile(
    r"https://files\.pythonhosted\.org/packages/[a-f0-9]{2}/[a-f0-9]{2}/[a-f0-9]{60}/([\w.+-]+)"
)


def _file_digest(file: dict[str, Any], pin: PinnedDependency, wheel: bool) -> str:
    """Check the distribution type and identity before returning its only digest."""
    if set(file) != {"url", "hashes"} or not isinstance(file["url"], str):
        raise ValueError("Expected a PyPI URL and hashes")
    match = URL.fullmatch(file["url"])
    if not match:
        raise ValueError("Unexpected distribution URL")
    name, version, *_ = parse_wheel_filename(match[1]) if wheel else parse_sdist_filename(match[1])
    if name != pin.name or str(version) != pin.version:
        raise ValueError(f"Distribution does not match {pin.name}=={pin.version}")
    hashes = file["hashes"]
    if (
        not isinstance(hashes, dict)
        or set(hashes) != {"sha256"}
        or not isinstance(hashes["sha256"], str)
    ):
        raise ValueError("Expected a SHA-256 digest")
    return str(hashes["sha256"])


def _check_package(package: dict[str, Any], pin: PinnedDependency) -> None:
    """Reject missing files, duplicate hashes and alternative installation sources."""
    if set(package) != {"name", "version", "sdist", "wheels"} or package["version"] != pin.version:
        raise ValueError(f"Unexpected package fields or version for {pin.name}")
    wheels, source = package["wheels"], package["sdist"]
    if not isinstance(source, dict) or not isinstance(wheels, list) or not wheels:
        raise ValueError(f"Missing distributions for {pin.name}")
    hashes = [_file_digest(source, pin, False)]
    for file in wheels:
        if not isinstance(file, dict):
            raise ValueError("Invalid wheel entry")
        hashes.append(_file_digest(file, pin, True))
    if sorted(hashes) != sorted(pin.hashes):
        raise ValueError(f"Distribution hashes differ for {pin.name}")


def _header(project: dict[str, Any]) -> dict[str, str]:
    """Use the project's Python floor for every exported wheel set."""
    return {
        "lock-version": "1.0",
        "created-by": CREATOR,
        "requires-python": project["requires-python"],
    }


def render_export(packages: list[dict[str, Any]], project: dict[str, Any]) -> str:
    """Write the lock as TOML below the ownership header that every tracked TOML file carries."""
    import tomli_w

    lock = tomli_w.dumps({**_header(project), "packages": packages})
    return f"{direct_header_text(LOCK, TITLE)}\n\n{lock}"


def validate_export(raw: bytes, profile: DependencyProfile, project: dict[str, Any]) -> None:
    """Verify every exported version and distribution against the audited profile."""
    document = tomllib.loads(raw.decode("utf-8"))
    packages = document.pop("packages", None)
    if document != _header(project) or not isinstance(packages, list):
        raise ValueError("Invalid runtime lock header")
    pins = {pin.name: pin for pin in profile.dependencies}
    if len(pins) != len(profile.dependencies) or any(pin.marker for pin in pins.values()):
        raise ValueError("Runtime export requires unconditional, unique pins")
    for package in packages:
        if not isinstance(package, dict) or not isinstance(package.get("name"), str):
            raise ValueError("Missing runtime package name")
        pin = pins.pop(package["name"], None)
        if pin is None:
            raise ValueError("Unexpected or repeated runtime package")
        _check_package(package, pin)
    if pins:
        raise ValueError(f"Missing runtime packages {sorted(pins)}")


def write_export(
    target: Path,
    packages: list[dict[str, Any]],
    profile: DependencyProfile,
    project: dict[str, Any],
) -> bool:
    """Write the lock once its packages agree with the audited profile.

    Parameters
    ----------
    target : Path
        The lock to write; its folder exists.
    packages : list[dict[str, Any]]
        One entry for each package: name, version, source archive and wheels.
    profile : DependencyProfile
        The audited pins with their digests.
    project : dict[str, Any]
        The project table that names the supported Python versions.

    Returns
    -------
    bool
        Whether the lock is new or changed. A refused export writes nothing.
    """
    text = render_export(packages, project)
    validate_export(text.encode(), profile, project)
    return write_settled(target, text)


def _release(pin: PinnedDependency) -> dict[str, Any]:
    """Locate only pre-approved files using the version-specific PyPI index."""
    connection = HTTPSConnection("pypi.org", timeout=30)
    try:
        connection.request("GET", f"/pypi/{pin.name}/{pin.version}/json")
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError(f"PyPI returned {response.status} for {pin.name}")
        files = json.load(response)["urls"]
    finally:
        connection.close()
    wheels: list[dict[str, Any]] = []
    package: dict[str, Any] = {"name": pin.name, "version": pin.version, "wheels": wheels}
    for file in sorted(files, key=lambda row: row["filename"]):
        digest = file["digests"]["sha256"]
        if digest not in pin.hashes:
            continue
        entry = {"url": file["url"], "hashes": {"sha256": digest}}
        if file["packagetype"] == "bdist_wheel":
            wheels.append(entry)
        elif file["packagetype"] == "sdist":
            package["sdist"] = entry
    return package


def _requirements(root: Path, profile: str) -> set[str]:
    """Read the direct assurance requirements without comments or blank lines."""
    lines = (root / "requirements" / f"{profile}.in").read_text(encoding="utf-8").splitlines()
    return {str(Requirement(line)) for line in lines if line.strip() and not line.startswith("#")}


def check_groups(root: Path, metadata: dict[str, Any], profile: DependencyProfile) -> None:
    """Keep the development and assurance groups aligned with the maintained inputs."""
    project, groups = metadata["project"], metadata["dependency-groups"]
    if groups["dev"] != project["optional-dependencies"]["dev"]:
        raise ValueError("Development group differs from the dev extra")
    assurance = _requirements(root, "lint") | _requirements(root, "security-scanners")
    if {str(Requirement(item)) for item in groups["assurance"]} != assurance:
        raise ValueError("Assurance group differs from the lint and security profiles")
    pins = {p.name: p.version for p in profile.dependencies}
    for text in project["dependencies"]:
        req = Requirement(text)
        if pins.get(canonicalize_name(req.name), "") not in req.specifier:
            raise ValueError(f"Runtime profile does not satisfy {req}")


def main() -> None:
    """Refresh from PyPI on request or check the committed export without network access."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    profile = read_dependency_profile(ROOT, PROFILE)
    check_groups(ROOT, metadata, profile)
    target = ROOT / LOCK
    if args.write:
        packages = [_release(pin) for pin in profile.dependencies]
        write_export(target, packages, profile, metadata["project"])
    else:
        validate_export(target.read_bytes(), profile, metadata["project"])
    print(f"Verified {len(profile.dependencies)} runtime packages and both dependency groups")


if __name__ == "__main__":
    main()
