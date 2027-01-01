# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Refuse an incompatible public Python API change outside a major release

"""Refuse an incompatible public change of the Python package outside a major release.

``griffe check`` compares the public API of ``sc_neurocore`` in this tree with a release tag and
lists every breaking change: removed objects, removed or reordered parameters, changed defaults
and the like. The baseline follows the version in ``pyproject.toml``, as
``tools/engine_semver_check.py`` does for the engine crate:

- **The version is already tagged.** Main is between releases. That release is the baseline, and
  a breaking change is refused, because the next release made from this tree is not a major one
  unless its version says so.
- **The version is not tagged yet.** This is the release bump. The highest tagged version below
  it is the baseline, and a breaking change passes only when the bump is a major one; it is listed
  either way.

Usage: ``python tools/python_api_check.py`` (needs the release tags: a full-history checkout).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
import re
import subprocess
import sys
import tomllib

RunCommand = Callable[..., subprocess.CompletedProcess[str]]

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "sc_neurocore"
RELEASE_TAG = re.compile(r"^v(\d+)\.(\d+)\.(\d+)$")
#: One breaking-change line of ``griffe check``: ``path.py:LINE: object: explanation``.
BREAKAGE = re.compile(r"^\S+\.py:\d+: \S")

Version = tuple[int, int, int]


def parse_version(text: str) -> Version:
    """Return a ``MAJOR.MINOR.PATCH`` version as a comparable tuple.

    Parameters
    ----------
    text : str
        The version, without a leading ``v``.

    Returns
    -------
    Version
        The three numbers.

    Raises
    ------
    ValueError
        If the text is no such version.
    """
    match = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)", text)
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {text!r}")
    major, minor, patch = (int(part) for part in match.groups())
    return major, minor, patch


def release_tags(run: RunCommand = subprocess.run, root: Path = ROOT) -> list[Version]:
    """Return the versions of the repository's ``vMAJOR.MINOR.PATCH`` tags, sorted.

    Parameters
    ----------
    run : RunCommand, default=subprocess.run
        Runs ``git tag``.
    root : Path, default=ROOT
        The repository root.

    Returns
    -------
    list[Version]
        The tagged versions in ascending order.
    """
    listed = run(
        ["git", "tag", "--list", "v*"], cwd=root, check=True, capture_output=True, text=True
    )
    versions = []
    for line in listed.stdout.split():
        match = RELEASE_TAG.match(line)
        if match:
            major, minor, patch = (int(part) for part in match.groups())
            versions.append((major, minor, patch))
    return sorted(versions)


def baseline(version: Version, tags: Sequence[Version]) -> tuple[Version, bool]:
    """Return the release to compare with and whether a breaking change is admitted.

    Parameters
    ----------
    version : Version
        The version of this tree.
    tags : Sequence[Version]
        The tagged release versions.

    Returns
    -------
    tuple[Version, bool]
        The baseline version, and True only for a major bump over it.

    Raises
    ------
    ValueError
        If no release tag lies below the version.
    """
    if version in tags:
        return version, False
    lower = [tag for tag in tags if tag < version]
    if not lower:
        raise ValueError(f"no release tag below {version}")
    base = max(lower)
    return base, version[0] > base[0]


def main(
    argv: Sequence[str] | None = None, run: RunCommand = subprocess.run, root: Path = ROOT
) -> int:
    """Compare the package API with its baseline release.

    Parameters
    ----------
    argv : Sequence[str] | None, default=None
        Unused; the check takes no arguments.
    run : RunCommand, default=subprocess.run
        Runs ``git`` and ``griffe``.
    root : Path, default=ROOT
        The repository root.

    Returns
    -------
    int
        0 when the API is compatible or a major bump admits the change, 1 otherwise.
    """
    del argv
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    version = parse_version(project["version"])
    base, admitted = baseline(version, release_tags(run, root))
    tag = "v{}.{}.{}".format(*base)
    print(f"Python API of {PACKAGE} {'.'.join(map(str, version))} against {tag}")
    checked = run(
        ["griffe", "check", PACKAGE, "--search", "src", "--against", tag],
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
    )
    report = (checked.stdout + checked.stderr).strip()
    if checked.returncode == 0:
        print("No breaking change.")
        return 0
    print(report)
    if not report or not all(BREAKAGE.match(line) for line in report.splitlines() if line.strip()):
        print("griffe did not complete a comparison; refusing.", file=sys.stderr)
        return 1
    if admitted:
        print(
            f"A major release admits these breaking changes against {tag}; list them in the CHANGELOG."
        )
        return 0
    print(f"Breaking changes against {tag} outside a major release are refused.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
