# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The development container runs the toolchain the CI pins

"""Check that the development container reports the versions tools/toolchain_manifest.toml pins.

``devcontainer.yml`` builds ``.devcontainer/Dockerfile`` and prints the version line of each tool
inside the image; this script reads those lines and fails unless Python, Rust, Node and Go report the
manifest's main Python, stable Rust, Node and Go versions.

Usage: ``python tools/check_devcontainer_versions.py VERSIONS_TXT``
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "tools" / "toolchain_manifest.toml"


def expected_lines(manifest: Path = MANIFEST) -> dict[str, str]:
    """Return the text each tool's version line must contain, by tool.

    Parameters
    ----------
    manifest : Path, default=MANIFEST
        The toolchain manifest.

    Returns
    -------
    dict[str, str]
        For Python, Rust, Node and Go, the version text their ``--version`` output carries.
    """
    data = tomllib.loads(manifest.read_text(encoding="utf-8"))
    return {
        "python": f"Python {data['python']['main']}",
        "rustc": f"rustc {data['rust']['stable']} ",
        "node": f"v{data['node']['version']}",
        "go": f"go version go{data['go']['version']} ",
    }


def mismatches(output: str, manifest: Path = MANIFEST) -> list[str]:
    """Return the tools whose version line in the container output is missing or different.

    Parameters
    ----------
    output : str
        The version lines printed inside the container.
    manifest : Path, default=MANIFEST
        The toolchain manifest.

    Returns
    -------
    list[str]
        One message per tool that does not report its pinned version; empty when all agree.
    """
    lines = output.splitlines()
    return [
        f"{tool}: expected a line containing {text!r}"
        for tool, text in expected_lines(manifest).items()
        if not any(text in f"{line} " for line in lines)
    ]


def main(argv: Sequence[str] | None = None) -> int:
    """Check one version report.

    Parameters
    ----------
    argv : Sequence[str] | None, default=None
        The report path; ``sys.argv[1:]`` when omitted.

    Returns
    -------
    int
        0 when every tool reports its pinned version, 1 otherwise.
    """
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        print("usage: python tools/check_devcontainer_versions.py VERSIONS_TXT", file=sys.stderr)
        return 2
    problems = mismatches(Path(args[0]).read_text(encoding="utf-8"))
    for problem in problems:
        print(f"devcontainer: {problem}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
