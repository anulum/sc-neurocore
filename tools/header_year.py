# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — End year of the ownership headers

"""Decide which end year the ownership header of a file carries.

A file that is created or changed carries the year of that change, in UTC. A file that nobody
touches keeps the year it has, so a header may end in any year from 2026 to the present one.

A generator therefore cannot take the year from the clock alone. Its check would call an
unchanged file stale on the first of January. :func:`settled_text` keeps the year of the file on
disk while the rest of the text is the same, and gives the present year to a text that is new or
different. :func:`write_edited` does the same for a page of which a generator writes only a part.

The SPDX tag is joined at run time so that REUSE does not read this module's own source as
declaring a copyright.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
import re

#: The first year in which this repository's headers could end.
FIRST_END_YEAR = 2026

_TAG = "-".join(("SPDX", "FileCopyrightText"))
_END_YEAR = re.compile(
    rf"((?:© Concepts 1996|© Code 2020)–|{_TAG}: (?:1996|2020)-)([0-9]{{4}})(?= Miroslav Šotek)"
)


def present_year(now: datetime | None = None) -> int:
    """Return the year in which a file changed at ``now`` has to end.

    Parameters
    ----------
    now : datetime | None, default=None
        The moment of the change, with its time zone. The clock is read without it.

    Returns
    -------
    int
        The year in UTC, whatever time zone ``now`` is given in.

    Raises
    ------
    ValueError
        If ``now`` has no time zone, because its year in UTC is unknown then.
    """
    moment = datetime.now(UTC) if now is None else now
    if moment.tzinfo is None:
        raise ValueError("the moment of a change needs a time zone")
    return moment.astimezone(UTC).year


def end_years(text: str) -> set[int]:
    """Return the years in which the ownership lines of a text end.

    Parameters
    ----------
    text : str
        A header, a sidecar or a whole file.

    Returns
    -------
    set[int]
        Every year named; more than one means that the lines contradict each other.
    """
    return {int(match[2]) for match in _END_YEAR.finditer(text)}


def year_problem(text: str, now: datetime | None = None) -> str | None:
    """Say what is wrong with the end year of a header.

    Parameters
    ----------
    text : str
        A header, a sidecar or a whole file.
    now : datetime | None, default=None
        The moment at which the header is judged; the clock is read without it.

    Returns
    -------
    str | None
        One sentence, or None when all ownership lines end in the same year and that year lies
        between 2026 and the present one.
    """
    years, latest = end_years(text), present_year(now)
    if not years:
        return "no ownership line names an end year"
    if len(years) > 1:
        return f"the ownership lines end in different years: {', '.join(map(str, sorted(years)))}"
    (year,) = years
    if not FIRST_END_YEAR <= year <= latest:
        return f"the header ends in {year}, not between {FIRST_END_YEAR} and {latest}"
    return None


def dated_text(text: str, year: int) -> str:
    """Return a text whose ownership lines all end in one year.

    Parameters
    ----------
    text : str
        A text with or without ownership lines.
    year : int
        The year to name.

    Returns
    -------
    str
        The text with that year; nothing else in it changes.
    """
    return _END_YEAR.sub(lambda match: f"{match[1]}{year}", text)


def settled_text(generated: str, path: Path, now: datetime | None = None) -> str:
    """Return the text that a generator writes to a file, with the right end year.

    Parameters
    ----------
    generated : str
        What the generator produced; the year in it does not matter.
    path : Path
        The file it is written to, or compared with.
    now : datetime | None, default=None
        The moment of writing; the clock is read without it.

    Returns
    -------
    str
        The text of the file as it is, when only the year differs and the file names a valid one.
        Otherwise the generated text with the present year.
    """
    if path.is_file():
        held = path.read_text(encoding="utf-8")
        if year_problem(held, now) is None and dated_text(generated, *end_years(held)) == held:
            return held
    return dated_text(generated, present_year(now))


def write_settled(path: Path, generated: str, now: datetime | None = None) -> bool:
    """Write a generated text with the right end year.

    Parameters
    ----------
    path : Path
        The file to write; its folder exists.
    generated : str
        What the generator produced; the year in it does not matter.
    now : datetime | None, default=None
        The moment of writing; the clock is read without it.

    Returns
    -------
    bool
        Whether the file is new or changed. An unchanged file is not written.
    """
    text = settled_text(generated, path, now)
    if path.is_file() and path.read_text(encoding="utf-8") == text:
        return False
    path.write_text(text, encoding="utf-8")
    return True


def write_edited(path: Path, text: str, now: datetime | None = None) -> bool:
    """Write a page of which a generator changed a part, with the right end year.

    Parameters
    ----------
    path : Path
        The page, which exists.
    text : str
        The whole page with the changed part.
    now : datetime | None, default=None
        The moment of writing; the clock is read without it.

    Returns
    -------
    bool
        Whether the page changed. An unchanged page is not written and keeps its year.

    Notes
    -----
    Only the lines above the first empty one are dated. Further down a page may repeat the header
    of another file, which has a year of its own.
    """
    if path.read_text(encoding="utf-8") == text:
        return False
    header, gap, rest = text.partition("\n\n")
    path.write_text(dated_text(header, present_year(now)) + gap + rest, encoding="utf-8")
    return True


__all__ = [
    "FIRST_END_YEAR",
    "dated_text",
    "end_years",
    "present_year",
    "settled_text",
    "write_edited",
    "write_settled",
    "year_problem",
]
