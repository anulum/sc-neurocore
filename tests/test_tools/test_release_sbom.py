# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Package URLs of our own packages in the release SBOM

"""Complete release SBOMs in the shape ``cyclonedx-py environment`` writes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tools.release_sbom import main


def _library(name: str, version: str = "4.4.0", **fields: object) -> dict[str, Any]:
    """Return a library as ``cyclonedx-py`` writes one that was installed from a file."""
    reference = f"{name}=={version}"
    return {"bom-ref": reference, "type": "library", "name": name, "version": version, **fields}


OWN = [_library("sc-neurocore"), _library("sc_neurocore_engine")]
NUMPY = _library("numpy", "2.5.5", purl="pkg:pypi/numpy@2.5.5")


def _complete(path: Path, components: object) -> int:
    """Write an SBOM with these components and run the command on it."""
    path.write_text(json.dumps({"bomFormat": "CycloneDX", "components": components}), "utf-8")
    return main(["--version", "4.4.0", str(path)])


def test_our_packages_get_their_package_url(tmp_path: Path) -> None:
    """The two packages gain a URL, and everything else stays as it was."""
    path = tmp_path / "sbom.json"
    tool = {"type": "file", "name": "Cargo.lock"}
    assert _complete(path, [NUMPY, *OWN, tool]) == 0
    components = json.loads(path.read_text("utf-8"))["components"]
    assert components == [
        NUMPY,
        {**OWN[0], "purl": "pkg:pypi/sc-neurocore@4.4.0"},
        {**OWN[1], "purl": "pkg:pypi/sc-neurocore-engine@4.4.0"},
        tool,
    ]


def test_completing_twice_changes_nothing(tmp_path: Path) -> None:
    """A URL that is already there is kept."""
    path = tmp_path / "sbom.json"
    assert _complete(path, OWN) == 0
    first = path.read_bytes()
    assert main(["--version", "4.4.0", str(path)]) == 0
    assert path.read_bytes() == first


@pytest.mark.parametrize(
    ("components", "refusal"),
    [
        (None, "must be a CycloneDX document with components"),
        ([OWN[0]], "does not contain sc-neurocore-engine"),
        ([OWN[0], _library("sc_neurocore_engine", "4.3.0")], "is 4.3.0, not 4.4.0"),
        ([*OWN, _library("numpy", "2.5.5")], "numpy has no package URL"),
    ],
    ids=["no-components", "engine-missing", "other-version", "foreign-without-url"],
)
def test_an_sbom_of_something_else_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], components: object, refusal: str
) -> None:
    """The file stays untouched when it does not describe the release."""
    path = tmp_path / "sbom.json"
    assert _complete(path, components) == 1
    assert refusal in capsys.readouterr().err
    assert "purl" not in path.read_text("utf-8")


def test_a_file_that_is_no_json_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An unreadable file and one without JSON are named, not raised."""
    path = tmp_path / "sbom.json"
    assert main(["--version", "4.4.0", str(path)]) == 1
    path.write_bytes(b"not json")
    assert main(["--version", "4.4.0", str(path)]) == 1
    assert capsys.readouterr().err.count("release SBOM refused") == 2
