# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — What a locked Conda package shows about a finding of its version

"""Prove from a package itself that a finding of its version number does not concern it.

Grype compares version numbers. Two facts of a conda-forge package can answer a finding that the
number alone raises:

``recipe_patch_present``
    The recipe that built the package applies the named patch. The package keeps its recipe, and
    names the commit of the recipe repository that it came from. The patch in the package must
    equal the file of that commit, and the recipe must apply it.
``affected_program_absent``
    The fault needs a program that the package does not hold. The source file that shows this is
    named with its commit and digest.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
from typing import Any

import yaml

RECIPE_PATCH = "recipe_patch_present"
PROGRAM_ABSENT = "affected_program_absent"
PACKAGE_REASONS = frozenset({RECIPE_PATCH, PROGRAM_ABSENT})
#: What a record names as the fixed version while the advisory database lists none.
NO_LISTED_FIX = "none listed"

#: The patch for each finding, by the name that the recipe of the package gives it.
_PATCHES = {
    "CVE-2025-15661": ("libssh2", "CVE-2025-15661.patch"),
    "CVE-2026-7598": ("libssh2", "cve-2026-7598.patch"),
    "CVE-2026-55199": ("libssh2", "CVE-2026-55199.patch"),
    "CVE-2026-55200": ("libssh2", "CVE-2026-55200.patch"),
    "CVE-2026-58050": ("libssh2", "CVE-2026-58050.patch"),
    "CVE-2026-58051": ("libssh2", "CVE-2026-58051.patch"),
    "CVE-2026-66032": ("libssh2", "CVE-2026-66032.patch"),
    "CVE-2026-66033": ("libssh2", "CVE-2026-66033.patch"),
    "CVE-2026-66034": ("libssh2", "CVE-2026-66034.patch"),
    "CVE-2026-66035": ("libssh2", "CVE-2026-66035.patch"),
    "CVE-2026-85091": ("zlib", "patches/CVE-2026-85091.patch"),
}
#: The program that a finding needs, with the address of its source.
_PROGRAMS = {
    "CVE-2023-37769": (
        "pixman",
        "test/stress-test.c",
        r"https://gitlab\.freedesktop\.org/pixman/pixman/-/raw/[0-9a-f]{40}/test/stress-test\.c",
    ),
}


def package_source(reason: str, advisory: str) -> tuple[str, str] | None:
    """Return the package a finding belongs to and the addresses that may prove it.

    Parameters
    ----------
    reason : str
        Reason of the exception record.
    advisory : str
        Advisory that the record names.

    Returns
    -------
    tuple[str, str] | None
        The package and a pattern of the permitted source, or None when this module admits no
        such record.
    """
    if reason == RECIPE_PATCH and advisory in _PATCHES:
        package, patch = _PATCHES[advisory]
        repository = rf"https://raw\.githubusercontent\.com/conda-forge/{package}-feedstock"
        return package, rf"{repository}/[0-9a-f]{{40}}/recipe/{re.escape(patch)}"
    if reason == PROGRAM_ABSENT and advisory in _PROGRAMS:
        package, _path, pattern = _PROGRAMS[advisory]
        return package, pattern
    return None


def _applied_patches(package: Path) -> list[str]:
    """Return the patches that the rendered recipe of an unpacked package applies."""
    recipe = yaml.safe_load((package / "info/recipe/meta.yaml").read_text(encoding="utf-8"))
    sources = recipe.get("source")
    return [
        str(patch)
        for source in (sources if isinstance(sources, list) else [sources])
        for patch in (source or {}).get("patches") or []
    ]


def _recipe_address(package: Path, patch: str) -> str:
    """Return the address of a recipe file at the commit that the package names as its origin."""
    origin = json.loads((package / "info/about.json").read_text(encoding="utf-8"))["extra"]
    repository = str(origin["remote_url"]).removeprefix("https://github.com/")
    return f"https://raw.githubusercontent.com/{repository}/{origin['sha']}/recipe/{patch}"


def package_proof(
    record: Mapping[str, str],
    metadata: Mapping[str, Any],
    read: Callable[[str, int], bytes],
    limit: int,
) -> tuple[bool, str]:
    """Check that a package still shows what its exception record says.

    Parameters
    ----------
    record : Mapping[str, str]
        A validated record with one of :data:`PACKAGE_REASONS`.
    metadata : Mapping[str, Any]
        The installed Conda metadata of the package, as Syft read it.
    read : Callable[[str, int], bytes]
        Reader of a pinned address, bounded by a number of bytes.
    limit : int
        Largest proof that is accepted.

    Returns
    -------
    tuple[bool, str]
        Whether the proof holds, and the digest of the file it rests on.

    Raises
    ------
    OSError, ValueError, KeyError, yaml.YAMLError
        The unpacked package or the pinned source cannot be read.
    """
    if record["reason"] == PROGRAM_ABSENT:
        _package, source_path, _pattern = _PROGRAMS[record["advisory"]]
        files = metadata.get("files")
        if not isinstance(files, list) or not files or record["proof_path"] != source_path:
            return False, ""
        program = PurePosixPath(source_path).stem
        absent = all(program not in PurePosixPath(str(name)).name for name in files)
        proof = read(record["source"], limit + 1)
        digest = hashlib.sha256(proof).hexdigest()
        return absent and len(proof) <= limit and digest == record["proof_sha256"], digest

    _package, patch = _PATCHES[record["advisory"]]
    unpacked = Path(str(metadata["extracted_package_dir"]))
    proof_file = unpacked / record["proof_path"]
    if (
        not record["proof_path"].startswith("info/recipe/")
        or not record["proof_path"].endswith("/" + patch)
        or proof_file.is_symlink()
        or not proof_file.is_file()
    ):
        return False, ""
    with proof_file.open("rb") as stream:
        proof = stream.read(limit + 1)
    digest = hashlib.sha256(proof).hexdigest()
    holds = (
        len(proof) <= limit
        and digest == record["proof_sha256"]
        and patch in _applied_patches(unpacked)
        and _recipe_address(unpacked, patch) == record["source"]
        and read(record["source"], limit + 1) == proof
    )
    return holds, digest
