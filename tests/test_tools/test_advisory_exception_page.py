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


def _number(text: str) -> int:
    """Read a number that the page writes as a word up to twelve and in digits above."""
    return int(text) if text.isdecimal() else WORDS.index(text.lower())


def test_the_page_counts_and_names_every_accepted_finding() -> None:
    """A record that comes or goes changes the numbers and the list of its lock and reason."""
    table = (ROOT / "tools/security_scan/advisory_exceptions.toml").read_text(encoding="utf-8")
    records = tomllib.loads(table)["exception"]
    page = (ROOT / "docs/development/dependency_audits.md").read_text(encoding="utf-8")
    current = page[page.index("The current table holds") :].partition("\n## ")[0]
    total, *locks = re.split(r"(?m)^### Accepted in `([^`]+)`$", current)

    counted = re.match(r"The current table holds (\w+) records?", total)
    assert counted is not None
    assert _number(counted[1]) == len(records)
    assert set(locks[::2]) == {record["lock"] for record in records}
    for lock, text in zip(locks[::2], locks[1::2], strict=True):
        _assert_the_lock_is_listed([row for row in records if row["lock"] == lock], text)


def _assert_the_lock_is_listed(records: list[dict[str, str]], section: str) -> None:
    """Compare the section of one lock with its records."""
    total, *parts = re.split(r"(?m)^(\w+) records? ha(?:s|ve) the reason `(\w+)`", section)
    counted = re.search(r"This lock has (\w+) records?", total)
    assert counted is not None
    assert _number(counted[1]) == len(records)
    numbers = {reason: _number(n) for n, reason in zip(parts[::3], parts[1::3], strict=True)}
    assert numbers == Counter(record["reason"] for record in records)
    named = [
        (reason, advisory)
        for reason, text in zip(parts[1::3], parts[2::3], strict=True)
        for advisory in re.findall(r"(?m)^- (CVE-\d+-\d+)", text)
    ]
    assert sorted(named) == sorted((record["reason"], record["advisory"]) for record in records)
