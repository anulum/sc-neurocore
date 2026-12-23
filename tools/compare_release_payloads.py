# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — comparison of two independent release builds

"""Compare two independently built release payloads and write the record of the comparison.

The release build and a second build on another machine follow the same recipe
(``tools/build_release_payload.py``). This tool compares the SHA-256 of every
wheel and source archive of the two. The record names each file with both
digests, the commit and the verdict, and is attached to the release. A
difference ends the release before anything is signed.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import hashlib
import json
from pathlib import Path

PATTERNS = ("*.whl", "*.tar.gz")


def digests(folder: Path) -> dict[str, str]:
    """Return the SHA-256 of every wheel and source archive in a directory.

    Parameters
    ----------
    folder : Path
        Directory of one build. Other files in it are ignored.

    Returns
    -------
    dict[str, str]
        Digest by file name, in the order of the names.
    """
    files = sorted(path for pattern in PATTERNS for path in folder.glob(pattern))
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in files}


def compare(built: dict[str, str], rebuilt: dict[str, str], commit: str) -> dict[str, object]:
    """Return the record of a comparison.

    Parameters
    ----------
    built : dict[str, str]
        Digests of the payload that is released.
    rebuilt : dict[str, str]
        Digests of the independent build.
    commit : str
        The commit both were built from.

    Returns
    -------
    dict[str, object]
        The commit, each file with both digests (``None`` where a build lacks
        the file), and ``reproduced``: true only if there is at least one file
        and all digests agree.

    Examples
    --------
    >>> compare({"a.whl": "01"}, {"a.whl": "01"}, "c0ffee")["reproduced"]
    True
    >>> compare({"a.whl": "01"}, {}, "c0ffee")["reproduced"]
    False
    """
    names = sorted(built.keys() | rebuilt.keys())
    return {
        "commit": commit,
        "recipe": "tools/build_release_payload.py",
        "files": [
            {"name": name, "built": built.get(name), "rebuilt": rebuilt.get(name)} for name in names
        ],
        "reproduced": bool(names) and built == rebuilt,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Compare the two directories, write the record and return the exit status.

    Parameters
    ----------
    argv : Sequence[str] | None, default=None
        Command line arguments, or ``None`` for those of the process.

    Returns
    -------
    int
        0 when the builds are the same, 1 when they differ or are empty.
    """
    parser = argparse.ArgumentParser(description="Compare two builds of a release.")
    parser.add_argument("built", type=Path, help="directory of the released payload")
    parser.add_argument("rebuilt", type=Path, help="directory of the independent build")
    parser.add_argument("--commit", required=True, help="commit both were built from")
    parser.add_argument("--record", type=Path, required=True, help="JSON file to write")
    options = parser.parse_args(argv)
    record = compare(digests(options.built), digests(options.rebuilt), options.commit)
    text = json.dumps(record, indent=2) + "\n"
    options.record.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0 if record["reproduced"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
