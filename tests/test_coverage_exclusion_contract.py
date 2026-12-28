# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Contract of the coverage exclusions of the package source

"""Pin every coverage exclusion of the package source to an inventory the owner can read.

The owner licensed a coverage pragma on exactly three self-check guards and ruled that every
other exclusion is removed before the push (rulings of 2026-12-01, recorded in
``tests/fixtures/coverage_exclusions.json``). Until then the inventory pins each inline pragma
of ``src`` by file, enclosing function and the digest of the line's code, and the exact
``exclude_lines`` and run ``omit`` lists of ``pyproject.toml``, so an exclusion cannot be added,
moved or removed without the inventory changing in the same commit. A pragma the owner has
licensed but that is not yet written waits under ``licences_pending``, and a line the owner has
licensed for an omitted file but that is not yet in it waits under ``omit_licences_pending``;
each names its recorded ruling and is consumed within fourteen days.
"""

from __future__ import annotations

import ast
from functools import cache
import hashlib
import json
import re
import tomllib
from datetime import UTC, datetime
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any

from tools.coverage_exclusion_ratchet import pending_licence_problems
from tools.coverage_scope import source_files

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/coverage_exclusions.json"
DEBT_PAGE = ROOT / "docs/development/coverage_debt.md"
NAMED_TEST = re.compile(r"`(tests/[\w/]+\.py)::([\w:]+)`")
PRAGMA = re.compile(r"#\s*pragma:\s*no\s*(?:cover|branch)")
NAMED = re.compile(r"# Named invariant \(owner rul(?:e|ing) (\d{4}-\d{2}-\d{2})\)")
RULED = re.compile(r"Owner rul(?:e|ing) (\d{4}-\d{2}-\d{2})")
LICENSED_ENDINGS = (
    "# pragma: no cover - named invariant",
    "# pragma: no branch - named invariant",
)


def _code(line: str) -> str | None:
    """Return a line's code before its coverage pragma, or None for a line without one."""
    found = PRAGMA.search(line)
    if found is None:
        return None
    return line[: found.start()].strip()


def _owners(text: str) -> dict[int, str]:
    """Map each line of a source to its innermost enclosing function or class.

    Parameters
    ----------
    text : str
        The source.

    Returns
    -------
    dict[int, str]
        The enclosing name per line number; a line outside every definition is absent.
    """
    owners: dict[int, str] = {}
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for number in range(node.lineno, (node.end_lineno or node.lineno) + 1):
                owners[number] = node.name
    return owners


def _inventory() -> list[dict[str, str]]:
    """Return every inline coverage pragma of ``src`` as path, function and code digest.

    Returns
    -------
    list[dict[str, str]]
        One entry per pragma line, in path and line order: the path below the checkout, the
        innermost enclosing function or class (``<module>`` outside one) and the sha256 of the
        line's code before the pragma.
    """
    # Audit pending sources before staging, without parsing ignored local runtimes.
    rows = []
    for path in source_files(ROOT, "src", include_untracked=True):
        text = path.read_text(encoding="utf-8")
        owners = _owners(text)
        for number, line in enumerate(text.splitlines(), 1):
            code = _code(line)
            if code is not None:
                rows.append(
                    {
                        "path": path.relative_to(ROOT).as_posix(),
                        "function": owners.get(number, "<module>"),
                        "code_sha256": hashlib.sha256(code.encode("utf-8")).hexdigest(),
                    }
                )
    return rows


def _fixture() -> dict[str, Any]:
    """Return the recorded inventory."""
    recorded: dict[str, Any] = json.loads(FIXTURE.read_text(encoding="utf-8"))
    return recorded


def test_every_inline_pragma_of_the_source_is_in_the_inventory() -> None:
    """The inline pragmas of ``src`` are exactly the recorded ones, in order."""
    current, recorded = _inventory(), _fixture()["pragmas"]
    added = [row for row in current if row not in recorded]
    removed = [row for row in recorded if row not in current]
    assert not added and not removed, {"added": added, "removed": removed}
    assert current == recorded


def test_licensed_pragmas_name_their_invariant() -> None:
    """Each owner-licensed pragma is in the inventory, under a comment naming its invariant.

    The pragma is found by its enclosing function and code digest, so two licensed lines
    with the same code in different functions of one file are told apart. The comment block
    above it opens with ``# Named invariant (owner ruling DATE)``, or ``owner rule`` for a rule
    that holds in every repository, and DATE is the date of one that the inventory records.
    """
    fixture = _fixture()
    licensed = fixture["licensed"]
    ruled = {found.group(1) for ruling in fixture["rulings"] if (found := RULED.match(ruling))}
    assert licensed and len({json.dumps(row, sort_keys=True) for row in licensed}) == len(licensed)
    for row in licensed:
        assert row in fixture["pragmas"], row
        text = (ROOT / row["path"]).read_text(encoding="utf-8")
        lines, owners = text.splitlines(), _owners(text)
        (number,) = [
            index
            for index, line in enumerate(lines)
            if (code := _code(line)) is not None
            and owners.get(index + 1, "<module>") == row["function"]
            and hashlib.sha256(code.encode("utf-8")).hexdigest() == row["code_sha256"]
        ]
        assert lines[number].endswith(LICENSED_ENDINGS), row
        comment = [line.strip() for line in lines[:number]][::-1]
        block = []
        for line in comment:
            if not line.startswith("#"):
                break
            block.append(line)
        named = NAMED.match(block[-1]) if block else None
        assert named is not None and named.group(1) in ruled, row


def _debt_rows(heading: str) -> list[tuple[str, str, str, str]]:
    """Return the table rows of one section of the coverage debt page.

    Parameters
    ----------
    heading : str
        The section's heading.

    Returns
    -------
    list[tuple[str, str, str, str]]
        The four cells of each row, in page order, with the outer code marks of the file and
        function cells removed.
    """
    section = DEBT_PAGE.read_text(encoding="utf-8").split(f"\n## {heading}\n", 1)[1]
    rows = []
    for line in section.split("\n## ", 1)[0].splitlines():
        if line.startswith("| `"):
            path, function, third, fourth = (cell.strip() for cell in line.strip("|").split(" | "))
            rows.append((path.strip("`"), function.strip("`"), third, fourth.rstrip(" |")))
    return rows


@cache
def _test_nodes(file: str) -> set[str]:
    """List qualified test definitions without importing the test module.

    Parameters
    ----------
    file : str
        Repository-relative test file named by the register.

    Returns
    -------
    set[str]
        Module tests and methods qualified by their enclosing test classes.
    """

    def collect(body: list[ast.stmt], prefix: str) -> set[str]:
        """Descend through test classes only, never through a function body."""
        nodes = set()
        for item in body:
            if isinstance(item, ast.ClassDef) and item.name.startswith("Test"):
                nodes.update(collect(item.body, f"{prefix}{item.name}::"))
            elif isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name.startswith(
                "test"
            ):
                nodes.add(prefix + item.name)
        return nodes

    return collect(ast.parse((ROOT / file).read_text(encoding="utf-8")).body, "")


def test_the_coverage_debt_page_registers_every_licensed_guard() -> None:
    """Each licensed pragma has one row on the debt page, with a reason and a real test.

    The rows name the guards in the order of the inventory. A row either names tests that
    exist, or says that the invariant has none yet, so the page shows the open debt.
    Each Studio row also identifies one execution test. The reference check
    does not replace running that test with branch coverage.
    """
    guards = _debt_rows("Licensed guards")
    assert [guard[:2] for guard in guards] == [
        (row["path"], row["function"]) for row in _fixture()["licensed"]
    ]
    for path, function, reason, tests in guards:
        assert len(reason) >= 40, (path, function)
        label = " **(execution)**"
        if path.startswith("src/sc_neurocore/studio/"):
            assert tests.count(label) == 1, (path, function, tests)
        if tests == "None yet":
            continue
        for reference in tests.split(", "):
            named = NAMED_TEST.fullmatch(reference.removesuffix(label))
            assert named is not None, (path, function, reference)
            file, node = named.groups()
            assert node in _test_nodes(file), (file, node)


def test_the_debt_page_lists_kept_code_only_for_files_still_omitted() -> None:
    """A row about an omitted file names a file the run omits and functions that file has.

    A file that is measured has its guards among the licensed ones, so its row here is stale.
    """
    # A pattern starts with the source root's variable or with ``*``; the path is given its slash.
    patterns = [pattern.rpartition("}")[2] for pattern in _fixture()["omit"]]
    for path, functions, _kept, reason in _debt_rows("Unreached code kept in omitted files"):
        assert any(fnmatchcase(f"/{path}", pattern) for pattern in patterns), path
        owners = set(_owners((ROOT / path).read_text(encoding="utf-8")).values())
        assert set(functions.split("`, `")) <= owners, (path, functions)
        assert len(reason) >= 40, (path, functions)


def test_the_configured_exclude_lines_are_the_recorded_ones() -> None:
    """``pyproject.toml`` excludes exactly the recorded line patterns."""
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert config["tool"]["coverage"]["report"]["exclude_lines"] == _fixture()["exclude_lines"]


def test_the_configured_run_omit_list_is_the_recorded_one() -> None:
    """``pyproject.toml`` leaves exactly the recorded paths out of the measured run."""
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert config["tool"]["coverage"]["run"]["omit"] == _fixture()["omit"]


def test_pending_owner_licences_are_recorded_unwritten_and_fresh() -> None:
    """Each pending licence names a recorded ruling, is not yet written and is at most 14 days old."""
    assert pending_licence_problems(_fixture(), datetime.now(UTC), ROOT) == []
