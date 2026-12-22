# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — the news fragments towncrier turns into the changelog
"""Hold the news fragments in ``changelog.d`` to the form towncrier renders.

The unreleased changes are towncrier news fragments in ``changelog.d``. At a
release, ``towncrier build`` writes them into ``CHANGELOG.md`` below the start
marker and removes them. This check reads ``[tool.towncrier]`` in
``pyproject.toml`` and runs without towncrier itself:

- every file in the fragment directory, apart from the files towncrier is told
  to ignore, is named ``+<slug>.<type>.md``: an orphan fragment (the changelog
  cites no issue numbers), a lower-case slug and one of the configured types, so
  towncrier never refuses a name or renders one it should not;
- a fragment starts with the licence header in an HTML comment, which the template
  leaves out;
- the entry below it is non-empty UTF-8 text that starts with neither a heading nor
  a bullet, since the template writes both;
- ``CHANGELOG.md`` holds the start marker exactly once, after ``## [Unreleased]``
  and before the first released version;
- with ``--release VERSION``, no fragment is left, and the first section below
  the marker is ``## [VERSION] - YYYY-MM-DD``.
"""

from __future__ import annotations

import argparse
import re
import sys
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UNRELEASED = "## [Unreleased]"
# REUSE-IgnoreStart
_HEADER = "<!--\nSPDX-License-Identifier: "
# REUSE-IgnoreEnd
_SLUG = re.compile(r"[a-z0-9][a-z0-9-]*")
_RELEASE = re.compile(r"## \[(?P<version>[^\]]+)\] - [0-9]{4}-[0-9]{2}-[0-9]{2}")


class FragmentConfigError(Exception):
    """``[tool.towncrier]`` cannot be read, or lacks what the check needs."""


@dataclass(frozen=True)
class TowncrierConfig:
    """The parts of ``[tool.towncrier]`` the check relies on.

    Attributes
    ----------
    directory : str
        The fragment directory, relative to the repository root.
    changelog : str
        The changelog file towncrier writes.
    start : str
        The start marker, without its trailing newline.
    types : frozenset[str]
        The fragment types, by their directory names.
    ignored : frozenset[str]
        File names in the fragment directory that are not fragments.
    orphan_prefix : str
        The prefix every fragment name carries.
    """

    directory: str
    changelog: str
    start: str
    types: frozenset[str]
    ignored: frozenset[str]
    orphan_prefix: str


def _text(table: dict[str, object], key: str) -> str:
    """Return a non-empty string setting of ``[tool.towncrier]``.

    Parameters
    ----------
    table : dict[str, object]
        The ``[tool.towncrier]`` table.
    key : str
        The setting's name.

    Returns
    -------
    str
        The setting's value.

    Raises
    ------
    FragmentConfigError
        When the setting is missing or is not a non-empty string.
    """
    value = table.get(key)
    if not isinstance(value, str) or not value:
        raise FragmentConfigError(f"[tool.towncrier] {key} must be a non-empty string")
    return value


def read_config(pyproject: Path) -> TowncrierConfig:
    """Return the towncrier settings the check needs from ``pyproject.toml``.

    Parameters
    ----------
    pyproject : Path
        The project's ``pyproject.toml``.

    Returns
    -------
    TowncrierConfig
        The fragment directory, changelog, marker, types, ignored names and
        orphan prefix.

    Raises
    ------
    FragmentConfigError
        When the file cannot be read or parsed, or a setting is missing or
        malformed.
    """
    try:
        document = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
        raise FragmentConfigError(f"cannot read {pyproject}: {error}") from error
    tool = document.get("tool")
    table = tool.get("towncrier") if isinstance(tool, dict) else None
    if not isinstance(table, dict):
        raise FragmentConfigError("pyproject.toml has no [tool.towncrier] table")
    entries = table.get("type")
    if not isinstance(entries, list) or not entries:
        raise FragmentConfigError("[tool.towncrier] must declare its fragment types")
    types: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict) or not _SLUG.fullmatch(str(entry.get("directory"))):
            raise FragmentConfigError("each [[tool.towncrier.type]] needs a lower-case directory")
        types.add(str(entry["directory"]))
    ignored = table.get("ignore", [])
    if not isinstance(ignored, list) or not all(isinstance(name, str) for name in ignored):
        raise FragmentConfigError("[tool.towncrier] ignore must be a list of file names")
    return TowncrierConfig(
        directory=_text(table, "directory"),
        changelog=_text(table, "filename"),
        start=_text(table, "start_string").rstrip("\n"),
        types=frozenset(types),
        ignored=frozenset(ignored),
        orphan_prefix=_text(table, "orphan_prefix"),
    )


def fragment_problems(directory: Path, config: TowncrierConfig) -> list[str]:
    """Return what is wrong with the fragments in ``directory``.

    Parameters
    ----------
    directory : Path
        The fragment directory.
    config : TowncrierConfig
        The towncrier settings.

    Returns
    -------
    list[str]
        One message per malformed fragment, in name order; empty when every
        fragment is well formed or there is none.
    """
    if not directory.is_dir():
        return [f"{config.directory} is not a directory"]
    problems: list[str] = []
    for path in sorted(directory.iterdir()):
        name = path.name
        if name in config.ignored:
            continue
        parts = name.removeprefix(config.orphan_prefix).split(".")
        if (
            not name.startswith(config.orphan_prefix)
            or len(parts) != 3
            or not _SLUG.fullmatch(parts[0])
            or parts[1] not in config.types
            or parts[2] != "md"
            or not path.is_file()
        ):
            problems.append(
                f"{config.directory}/{name}: name a fragment "
                f"{config.orphan_prefix}<slug>.<type>.md with a type of "
                f"{', '.join(sorted(config.types))}"
            )
            continue
        try:
            text = path.read_text(encoding="utf-8").strip()
        except UnicodeDecodeError:
            problems.append(f"{config.directory}/{name}: not UTF-8 text")
            continue
        header, closed, entry = text.partition("-->")
        entry = entry.strip()
        if not text:
            problems.append(f"{config.directory}/{name}: empty")
        elif not header.startswith(_HEADER) or not closed:
            problems.append(f"{config.directory}/{name}: no licence header in an HTML comment")
        elif not entry:
            problems.append(f"{config.directory}/{name}: no entry below the header")
        elif entry.startswith(("#", "- ", "* ")):
            problems.append(
                f"{config.directory}/{name}: the template writes the heading and the bullet"
            )
    return problems


def fragments(directory: Path, config: TowncrierConfig) -> list[str]:
    """Return the names of the fragments in ``directory``.

    Parameters
    ----------
    directory : Path
        The fragment directory.
    config : TowncrierConfig
        The towncrier settings.

    Returns
    -------
    list[str]
        Every file name that is not ignored, sorted.
    """
    return sorted(path.name for path in directory.iterdir() if path.name not in config.ignored)


def changelog_problems(text: str, config: TowncrierConfig, release: str | None) -> list[str]:
    """Return what is wrong with the changelog around the start marker.

    Parameters
    ----------
    text : str
        The whole changelog.
    config : TowncrierConfig
        The towncrier settings.
    release : str | None
        The version being released, whose section must follow the marker, or
        ``None`` outside a release.

    Returns
    -------
    list[str]
        One message per problem; empty when the changelog is in order.
    """
    lines = text.splitlines()
    marks = [index for index, line in enumerate(lines) if line == config.start]
    if len(marks) != 1:
        return [f"{config.changelog} must hold the start marker exactly once"]
    mark = marks[0]
    headings = [index for index, line in enumerate(lines) if line.startswith("## [")]
    above = [index for index in headings if index < mark]
    below = [index for index in headings if index > mark]
    if [lines[index] for index in above] != [UNRELEASED]:
        return [f"{config.changelog}: the start marker must follow {UNRELEASED} alone"]
    if release is None:
        return []
    found = _RELEASE.fullmatch(lines[below[0]]) if below else None
    if found is None or found.group("version") != release:
        return [f"{config.changelog}: the first section below the marker is not {release}"]
    return []


def main(argv: Sequence[str] | None = None) -> int:
    """Check the fragments and the changelog, and return the exit status.

    Parameters
    ----------
    argv : Sequence[str] | None, default=None
        The command-line arguments, or ``None`` for ``sys.argv``.

    Returns
    -------
    int
        0 when everything is in order, 1 when a fragment or the changelog is
        not, 2 when the configuration cannot be read.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=ROOT, help="the repository root")
    parser.add_argument(
        "--release", metavar="VERSION", help="also require the built section of VERSION"
    )
    args = parser.parse_args(argv)
    root: Path = args.root
    try:
        config = read_config(root / "pyproject.toml")
    except FragmentConfigError as error:
        print(f"changelog-fragments: {error}", file=sys.stderr)
        return 2
    directory = root / config.directory
    problems = fragment_problems(directory, config)
    if args.release is not None and not problems and fragments(directory, config):
        problems.append(f"{config.directory}: run towncrier build before releasing {args.release}")
    try:
        changelog = (root / config.changelog).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        problems.append(f"cannot read {config.changelog}: {error}")
    else:
        problems += changelog_problems(changelog, config, args.release)
    for problem in problems:
        print(f"changelog-fragments: {problem}", file=sys.stderr)
    if problems:
        return 1
    print(f"changelog-fragments: {len(fragments(directory, config))} fragment(s) in order")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
