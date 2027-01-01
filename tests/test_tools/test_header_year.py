# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — End year of the ownership headers at the turn of the year

"""The end year of a header follows the change of its file, not the clock alone."""

from __future__ import annotations

import ast
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

from hypothesis import given, strategies as st
import pytest

from tools.header_year import (
    FIRST_END_YEAR,
    dated_text,
    end_years,
    present_year,
    settled_text,
    write_edited,
    write_settled,
    year_problem,
)
from tools.spdx_header_audit import direct_header_text

REPO_ROOT = Path(__file__).resolve().parents[2]
LAST_SECOND = datetime(2026, 12, 31, 23, 59, 59, tzinfo=UTC)
NEW_YEAR = datetime(2027, 1, 1, tzinfo=UTC)
TAG = "-".join(("SPDX", "FileCopyrightText"))


def _header(concepts: int, code: int | None = None) -> str:
    """Return the two ownership lines of a header and the two records of a sidecar."""
    code = concepts if code is None else code
    return (
        f"# © Concepts 1996–{concepts} Miroslav Šotek. All rights reserved.\n"
        f"# © Code 2020–{code} Miroslav Šotek. All rights reserved.\n"
        f"# {TAG}: 1996-{concepts} Miroslav Šotek <protoscience@anulum.li> (concepts)\n"
        f"# {TAG}: 2020-{code} Miroslav Šotek <protoscience@anulum.li> (code)\n"
    )


def test_the_year_of_a_change_turns_at_midnight_in_utc() -> None:
    """The last second of 2026 and the first of 2027 differ, whatever the local clock says."""
    assert present_year(LAST_SECOND) == 2026
    assert present_year(NEW_YEAR) == 2027
    berne = timezone(timedelta(hours=1))
    assert present_year(datetime(2027, 1, 1, 0, 59, 59, tzinfo=berne)) == 2026
    assert present_year(datetime(2027, 1, 1, 1, 0, tzinfo=berne)) == 2027


def test_a_moment_without_a_time_zone_is_refused() -> None:
    """Its year in UTC is not known, so no header gets one from it."""
    with pytest.raises(ValueError, match="needs a time zone"):
        present_year(datetime(2027, 1, 1))


def test_the_clock_is_read_when_no_moment_is_given() -> None:
    """The year of now lies between those of a moment before and one after the call."""
    before = datetime.now(UTC).year
    assert before <= present_year() <= datetime.now(UTC).year


@pytest.mark.parametrize(
    ("text", "moment", "problem"),
    [
        (_header(2026), LAST_SECOND, None),
        (_header(2026), NEW_YEAR, None),
        (_header(2027), NEW_YEAR, None),
        (_header(2027), LAST_SECOND, "the header ends in 2027, not between 2026 and 2026"),
        (_header(2025), NEW_YEAR, "the header ends in 2025, not between 2026 and 2027"),
        (_header(2026, 2027), NEW_YEAR, "the ownership lines end in different years: 2026, 2027"),
        ("# a file without an owner\n", NEW_YEAR, "no ownership line names an end year"),
    ],
    ids=["2026", "2026-later", "2027", "not-begun", "too-old", "two-years", "none"],
)
def test_a_header_may_end_in_every_year_up_to_the_present_one(
    text: str, moment: datetime, problem: str | None
) -> None:
    """An older header stays valid; a year that has not begun and two years do not."""
    assert year_problem(text, moment) == problem


def test_an_unchanged_file_keeps_its_year_after_the_turn(tmp_path: Path) -> None:
    """The same input in January gives the same bytes, and the file is not written."""
    path = tmp_path / "generated.md"
    assert write_settled(path, _header(2026) + "count 1\n", LAST_SECOND)
    held, written = path.read_bytes(), path.stat().st_mtime_ns
    assert not write_settled(path, _header(2026) + "count 1\n", NEW_YEAR)
    assert path.read_bytes() == held
    assert path.stat().st_mtime_ns == written


def test_the_given_moment_decides_which_year_is_valid(tmp_path: Path) -> None:
    """A file of 2098 is right in 2099, whatever the clock of this machine says."""
    path, later = tmp_path / "generated.md", datetime(2099, 1, 1, tzinfo=UTC)
    path.write_text(_header(2098), encoding="utf-8")
    assert settled_text(_header(2026), path, later) == _header(2098)
    assert not write_settled(path, _header(2026), later)


def test_a_changed_file_gets_the_year_of_the_change(tmp_path: Path) -> None:
    """Another count in January names 2027, and later runs of that year leave it alone."""
    path = tmp_path / "generated.md"
    write_settled(path, _header(2026) + "count 1\n", LAST_SECOND)
    assert write_settled(path, _header(2026) + "count 2\n", NEW_YEAR)
    assert path.read_text(encoding="utf-8") == _header(2027) + "count 2\n"
    assert not write_settled(path, _header(2026) + "count 2\n", NEW_YEAR)


def test_an_edited_page_is_dated_in_its_own_header_only(tmp_path: Path) -> None:
    """A page that quotes the header of another file keeps the year of the quotation."""
    path = tmp_path / "page.md"
    page = _header(2026) + "\ncount 1\n\n" + _header(2026)
    path.write_text(page, encoding="utf-8")
    assert not write_edited(path, page, NEW_YEAR)
    assert path.read_text(encoding="utf-8") == page
    assert write_edited(path, page.replace("count 1", "count 2"), NEW_YEAR)
    expected = _header(2027) + "\ncount 2\n\n" + _header(2026)
    assert path.read_text(encoding="utf-8") == expected
    assert not write_edited(path, expected, NEW_YEAR)


def test_a_new_file_gets_the_present_year(tmp_path: Path) -> None:
    """No file on disk means that the text is new."""
    assert settled_text(_header(2026), tmp_path / "absent", NEW_YEAR) == _header(2027)


@pytest.mark.parametrize("held", [_header(2028), _header(2026, 2027), _header(2025)])
def test_a_file_with_an_impossible_year_is_dated_again(tmp_path: Path, held: str) -> None:
    """A year that has not begun, or two of them, does not survive because the rest is the same."""
    path = tmp_path / "generated.md"
    path.write_text(held, encoding="utf-8")
    assert settled_text(_header(2026), path, NEW_YEAR) == _header(2027)


def test_a_text_without_ownership_lines_is_written_as_it_is(tmp_path: Path) -> None:
    """A JSON report names its owner in the sidecar, so nothing in it has a year to settle."""
    path = tmp_path / "report.json"
    assert write_settled(path, '{"year": 2026}\n', NEW_YEAR)
    assert not write_settled(path, '{"year": 2026}\n', NEW_YEAR)
    assert path.read_text(encoding="utf-8") == '{"year": 2026}\n'


@given(st.text(max_size=40), st.integers(FIRST_END_YEAR, 9999))
def test_only_the_end_year_changes(rest: str, year: int) -> None:
    """Dating a text and dating it back gives the text again, whatever stands around the lines."""
    text = _header(FIRST_END_YEAR) + rest
    dated = dated_text(text, year)
    assert end_years(dated) == {year}
    assert dated_text(dated, FIRST_END_YEAR) == text


def test_an_inserted_header_names_the_present_year() -> None:
    """The header tool changes the file that it repairs, so the file ends in the year of that."""
    assert end_years(direct_header_text("a.py", "Example", LAST_SECOND)) == {2026}
    assert end_years(direct_header_text("a.py", "Example", NEW_YEAR)) == {2027}


def _writes_ownership_lines(tree: ast.Module) -> bool:
    """Say whether a string of a program, other than a docstring, holds an ownership line."""
    documented = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
    docstrings = {
        id(node.body[0].value)
        for node in ast.walk(tree)
        if isinstance(node, documented) and node.body and isinstance(node.body[0], ast.Expr)
    }
    return any(
        isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and id(node) not in docstrings
        and bool(end_years(node.value + " Miroslav Šotek"))
        for node in ast.walk(tree)
    )


def test_every_generator_with_an_ownership_line_settles_its_year() -> None:
    """A tool that holds the header of its output asks this module for the year of it.

    The proof of a DSP configuration is the one exception. Its Verilog is compared by digest with
    the proof on record, so the same configuration has to give the same text in every year.
    """
    unsettled = []
    for folder in ("tools", "scripts"):
        for path in sorted((REPO_ROOT / folder).rglob("*.py")):
            source = path.read_text(encoding="utf-8")
            if _writes_ownership_lines(ast.parse(source)) and "header_year import" not in source:
                unsettled.append(path.relative_to(REPO_ROOT).as_posix())
    assert unsettled == ["tools/function_synthesis_dsp_contracts.py"]
