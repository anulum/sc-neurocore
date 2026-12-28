#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Check of the file paths that the documentation names

"""Check that every repository file a Markdown page names is held by Git.

A page that sends a reader to a file that was renamed or split is wrong without anybody noticing. A
name counts when it begins with a folder of the repository and ends with a file type. It may be
written from the repository's root, from the page's own folder, from ``docs/`` or from
``studio/frontend/``, and it may hold ``*``, which then has to match a file. A name that stands for a
file the reader writes is listed in ``docs/docs_path_exceptions.toml`` with its reason; an entry that
no page needs any more fails the check too. Changelogs, archived pages, reports and the records of runs
describe one day and stay as they were written.
"""

from __future__ import annotations

import argparse
import fnmatch
import posixpath
import re
import subprocess
import sys
import tomllib
from collections.abc import Sequence
from pathlib import Path

FOLDERS = (
    r"\.github|benchmarks|docs|engine|examples|hdl|notebooks|requirements|scripts|src|studio|tb"
    r"|tests|tools"
)
TYPES = "go|ipynb|jl|json|md|mojo|py|rs|sh|sv|toml|ts|tsx|txt|v|yaml|yml"
NAMED_FILE = re.compile(rf"(?<![\w/.*-])(?:{FOLDERS})/[\w./*-]*[\w*]\.(?:{TYPES})(?![\w/])")
PLACES = ("", "docs", "studio/frontend")
EXCEPTIONS = "docs/docs_path_exceptions.toml"
DATED = re.compile(
    r"(?i)changelog|(?:^|/)archive/|release_notes|^results/|^docs/(?:reports|research)/"
)


def missing_paths(page: str, text: str, held: frozenset[str]) -> list[tuple[int, str]]:
    """Return the file names of one page that Git does not hold.

    Parameters
    ----------
    page : str
        Path of the page from the repository's root.
    text : str
        The page.
    held : frozenset[str]
        Every file that Git holds.

    Returns
    -------
    list[tuple[int, str]]
        Line on the page and the name as it is written there.
    """
    places = (*PLACES, posixpath.dirname(page))
    missing = []
    for match in NAMED_FILE.finditer(text):
        paths = [posixpath.normpath(posixpath.join(place, match[0])) for place in places]
        if "*" in match[0]:
            pattern = re.compile("|".join(fnmatch.translate(path) for path in paths))
            exists = any(pattern.match(name) for name in held)
        else:
            exists = not held.isdisjoint(paths)
        if not exists:
            missing.append((text.count("\n", 0, match.start()) + 1, match[0]))
    return missing


def accepted_names(source: Path) -> dict[str, str]:
    """Return the names that stand for no file of the repository, each with its reason.

    Parameters
    ----------
    source : Path
        TOML file with one ``[[name]]`` table per name; it may be absent.

    Returns
    -------
    dict[str, str]
        Reason of each name.

    Raises
    ------
    ValueError
        If an entry has no reason.
    """
    if not source.is_file():
        return {}
    entries = tomllib.loads(source.read_text(encoding="utf-8"))["name"]
    reasons = {entry["path"]: entry.get("reason", "").strip() for entry in entries}
    without = sorted(path for path, reason in reasons.items() if not reason)
    if without:
        raise ValueError(f"no reason is given for {', '.join(without)}")
    return reasons


def main(argv: Sequence[str] | None = None) -> int:
    """Check the tracked pages and print each name without a file.

    Parameters
    ----------
    argv : Sequence[str] | None, default=None
        Command-line arguments without the program name.

    Returns
    -------
    int
        1 when a named file does not exist, an exception is not needed or no page was found,
        0 otherwise.
    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    root = parser.parse_args(argv).root
    listing = subprocess.run(
        ["git", "ls-files", "-z"], cwd=root, capture_output=True, check=True, text=True
    )
    held = frozenset(name for name in listing.stdout.split("\0") if name)
    pages = sorted(name for name in held if name.endswith(".md") and not DATED.search(name))
    if not pages:
        print("No Markdown page is tracked: nothing to check.")
        return 1
    accepted = accepted_names(root / EXCEPTIONS)
    needed: set[str] = set()
    wrong = 0
    for page in pages:
        for line, name in missing_paths(page, (root / page).read_text(encoding="utf-8"), held):
            if name in accepted:
                needed.add(name)
            else:
                wrong += 1
                print(f"{page}:{line}: {name} does not exist")
    unneeded = sorted(accepted.keys() - needed)
    for name in unneeded:
        print(f"{EXCEPTIONS}: {name} is not needed")
    print(f"{len(pages)} pages, {wrong} missing files, {len(needed)} accepted names")
    return 1 if wrong or unneeded else 0


if __name__ == "__main__":
    sys.exit(main())
