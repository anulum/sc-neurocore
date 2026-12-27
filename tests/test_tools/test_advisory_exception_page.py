# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The audit page names every accepted Conda finding

"""The page on dependency audits lists the accepted Conda findings as the table holds them."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import re
import tomllib

ROOT = Path(__file__).resolve().parents[2]
WORDS = [
    "no",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
]


def test_the_page_counts_and_names_every_accepted_finding() -> None:
    """A record that comes or goes changes the numbers and the list of its reason."""
    table = (ROOT / "tools/security_scan/advisory_exceptions.toml").read_text(encoding="utf-8")
    records = tomllib.loads(table)["exception"]
    page = (ROOT / "docs/development/dependency_audits.md").read_text(encoding="utf-8")
    current = page[page.index("The current table holds") :].partition("\n## ")[0]
    sections = re.split(r"(?m)^(\w+) records? ha(?:s|ve) the reason `(\w+)`", current)

    total = re.match(r"The current table holds (\w+) records?", sections[0])
    assert total is not None
    assert WORDS.index(total.group(1)) == len(records)
    counted = {
        reason: WORDS.index(number.lower())
        for number, reason in zip(sections[1::3], sections[2::3], strict=True)
    }
    assert counted == Counter(record["reason"] for record in records)
    named = {
        (reason, advisory)
        for reason, text in zip(sections[2::3], sections[3::3], strict=True)
        for advisory in re.findall(r"(?m)^- (CVE-\d+-\d+)", text)
    }
    assert named == {(record["reason"], record["advisory"]) for record in records}
