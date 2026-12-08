# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The CodeMeta record says what the citation, archive and package records say

"""codemeta.json says what CITATION.cff, .zenodo.json and pyproject.toml say.

The CodeMeta record is one more copy of the citation metadata, for software
harvesters that read CodeMeta. Every field it shares with another record must
agree with that record, and ``tools/version_surface_audit.py`` holds its
version to the project version, so a release cannot leave it behind.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tomllib
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]

#: File suffixes that show a language is really present in the tracked tree.
LANGUAGE_SUFFIXES = {
    "Python": (".py",),
    "Rust": (".rs",),
    "Verilog": (".v", ".sv"),
    "Go": (".go",),
    "Julia": (".jl",),
    "Mojo": (".mojo",),
    "TypeScript": (".ts", ".tsx"),
}


def _json(name: str) -> dict[str, Any]:
    """Return one JSON object from the repository root.

    Parameters
    ----------
    name : str
        File name relative to the repository root.

    Returns
    -------
    dict of str to Any
        The parsed object.
    """
    data = json.loads((ROOT / name).read_text(encoding="utf-8"))
    assert isinstance(data, dict), name
    return data


def test_codemeta_is_a_codemeta_2_software_record() -> None:
    """The record declares the CodeMeta 2.0 context and the software type."""
    meta = _json("codemeta.json")
    assert meta["@context"] == "https://doi.org/10.5063/schema/codemeta-2.0"
    assert meta["@type"] == "SoftwareSourceCode"


def test_codemeta_agrees_with_the_citation_file() -> None:
    """Name, version, licence, repository, DOI and author are those of CITATION.cff."""
    meta = _json("codemeta.json")
    cff = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    assert meta["name"] == cff["title"]
    assert meta["version"] == str(cff["version"])
    assert meta["license"] == f"https://spdx.org/licenses/{cff['license']}"
    assert meta["codeRepository"] == cff["repository-code"]
    assert meta["identifier"] == f"https://doi.org/{cff['doi']}"
    author = cff["authors"][0]
    assert meta["author"] == [
        {
            "@id": author["orcid"],
            "@type": "Person",
            "familyName": author["family-names"],
            "givenName": author["given-names"],
        }
    ]


def test_codemeta_agrees_with_the_archive_record_and_the_package() -> None:
    """Description and keywords are the archive's; links and requirements the package's."""
    meta = _json("codemeta.json")
    archive = _json(".zenodo.json")
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert meta["description"] == archive["description"]
    assert meta["keywords"] == archive["keywords"]
    assert meta["version"] == archive["version"] == project["version"]
    assert meta["url"] == project["urls"]["Homepage"]
    assert meta["issueTracker"] == project["urls"]["Issues"]
    assert meta["softwareHelp"] == project["urls"]["Documentation"]
    assert meta["softwareRequirements"] == [f"Python {project['requires-python']}"]


def test_every_named_language_is_present_in_the_tracked_tree() -> None:
    """Each programming language the record names has tracked source files."""
    meta = _json("codemeta.json")
    tracked = (
        subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True)
        .stdout.decode("utf-8")
        .split("\0")
    )
    assert meta["programmingLanguage"], "The record names at least one language."
    for language in meta["programmingLanguage"]:
        suffixes = LANGUAGE_SUFFIXES[language]
        assert any(name.endswith(suffixes) for name in tracked), language
