# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio service coverage inventory

"""Compare the union report with the Python files tracked under the Studio service."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

STUDIO = "src/sc_neurocore/studio/"


def main() -> int:
    """Check coverage.json in the checkout, including modules without statements.

    Returns
    -------
    int
        Zero for an exact match, one for differing paths, two for unusable inputs.
    """
    try:
        tracked = subprocess.check_output(["git", "ls-files", "-z", "--", STUDIO + "*.py"])
        files = json.loads(Path("coverage.json").read_text(encoding="utf-8"))["files"]
        if not tracked or not isinstance(files, dict):
            print("expected tracked Studio sources and a coverage file map", file=sys.stderr)
            return 2
        expected = set(tracked.decode().rstrip("\0").split("\0"))
    except (OSError, subprocess.CalledProcessError, KeyError, TypeError, ValueError) as error:
        print(f"Cannot verify Studio coverage scope: {error}", file=sys.stderr)
        return 2

    measured = {name for name in files if name.startswith(STUDIO) and name.endswith(".py")}
    for name in sorted(expected - measured):
        print(f"Missing from Studio coverage: {name}", file=sys.stderr)
    for name in sorted(measured - expected):
        print(f"Untracked Studio coverage path: {name}", file=sys.stderr)
    if expected != measured:
        return 1
    print(f"Studio coverage includes all {len(expected)} tracked Python files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
