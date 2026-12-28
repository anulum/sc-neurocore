# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the security advisories that a release carries

"""Each advisory carries what SECURITY.md promises, and the policy names every one of them."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = sorted((ROOT / "security" / "advisories").glob("*/*.json"))

#: The eleven base metrics of CVSS v4.0 in the order that the standard fixes.
VECTOR = re.compile(
    r"CVSS:4\.0/AV:[NALP]/AC:[LH]/AT:[NP]/PR:[NLH]/UI:[NPA]"
    r"/VC:[HLN]/VI:[HLN]/VA:[HLN]/SC:[HLN]/SI:[HLN]/SA:[HLN], "
    r"base score \(CVSS-B\) (\d+\.\d), (Low|Medium|High|Critical)\."
)
DECISION = re.compile(
    r"Exploitation: .+ Automatable: (yes|no)\. Technical impact: (partial|total)\. "
    r"Mission and well-being: (low|medium|high)\. "
    r"Decision on CISA's tree: (Track|Track\*|Attend|Act)\."
)


def _load(path: Path) -> dict[str, Any]:
    """Read one document."""
    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return loaded


def _products(branches: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Return the innermost branches of a product tree by the id of their product."""
    found: dict[str, dict[str, Any]] = {}
    for branch in branches:
        if "product" in branch:
            found[branch["product"]["product_id"]] = branch
        found.update(_products(branch.get("branches", [])))
    return found


def test_every_advisory_has_its_own_number_and_a_row_in_the_policy() -> None:
    """The table in SECURITY.md and the folder name the same documents."""
    listed = re.findall(
        r"^\| \[([A-Z0-9-]+)\]\((security/advisories/\S+)\) \| (.+) \| (\S+) \((\w+)\) \|$",
        (ROOT / "SECURITY.md").read_text(encoding="utf-8"),
        flags=re.MULTILINE,
    )
    stored = []
    for path in DOCUMENTS:
        document = _load(path)
        notes = " ".join(note["text"] for note in document["vulnerabilities"][0]["notes"])
        score = VECTOR.search(notes)
        assert score is not None
        head = document["document"]
        place = path.relative_to(ROOT).as_posix()
        stored.append((head["tracking"]["id"], place, head["title"], *score.groups()))
    assert stored
    assert sorted(listed) == stored
    assert len({row[0] for row in stored}) == len(stored)


@pytest.mark.parametrize("path", DOCUMENTS, ids=lambda path: path.name)
def test_an_advisory_is_a_csaf_document_of_the_version_that_repairs(path: Path) -> None:
    """The form is CSAF 2.0, and the repaired version is the one that the folder names."""
    document = _load(path)
    head = document["document"]
    assert (head["category"], head["csaf_version"]) == ("csaf_security_advisory", "2.0")
    assert head["tracking"]["status"] == "final"
    assert path.name == head["tracking"]["id"].lower() + ".json"
    assert (
        head["tracking"]["current_release_date"] == head["tracking"]["revision_history"][-1]["date"]
    )
    products = _products(document["product_tree"]["branches"])
    version = path.parent.name
    for vulnerability in document["vulnerabilities"]:
        status = vulnerability["product_status"]
        assert set(status) == {"known_affected", "fixed"}
        assert set(products) == {*status["known_affected"], *status["fixed"]}
        for product in status["known_affected"]:
            assert products[product]["name"] == f"vers:pypi/<{version}"
        for product in status["fixed"]:
            helper = products[product]["product"]["product_identification_helper"]
            assert helper == {"purl": f"pkg:pypi/sc-neurocore@{version}"}
        answers = {
            answer["category"]: answer["product_ids"] for answer in vulnerability["remediations"]
        }
        assert answers == {
            "vendor_fix": status["known_affected"],
            "mitigation": status["known_affected"],
        }


@pytest.mark.parametrize("path", DOCUMENTS, ids=lambda path: path.name)
def test_an_advisory_states_its_severity_and_its_decision(path: Path) -> None:
    """The notes hold the vector and score of CVSS v4.0 and the four points behind SSVC."""
    for vulnerability in _load(path)["vulnerabilities"]:
        notes = {note["title"]: note["text"] for note in vulnerability["notes"]}
        score = VECTOR.match(notes["CVSS v4.0"])
        assert score is not None
        bounds = {
            "Low": (0.1, 3.9),
            "Medium": (4.0, 6.9),
            "High": (7.0, 8.9),
            "Critical": (9.0, 10.0),
        }
        low, high = bounds[score[2]]
        assert low <= float(score[1]) <= high
        assert DECISION.fullmatch(notes["SSVC"]) is not None
        assert re.fullmatch(r"CWE-\d+", vulnerability["cwe"]["id"])
