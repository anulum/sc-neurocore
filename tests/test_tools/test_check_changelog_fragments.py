# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — tests for the news fragment check
"""Exercise the news fragment check on real repository layouts in temporary directories."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from tools.check_changelog_fragments import (
    FragmentConfigError,
    changelog_problems,
    fragment_problems,
    main,
    read_config,
)
from tools.host_limits import time_limit

ROOT = Path(__file__).resolve().parents[2]
MARKER = "<!-- towncrier release notes start -->"
CONFIG = """[tool.towncrier]
directory = "changelog.d"
filename = "CHANGELOG.md"
start_string = "<!-- towncrier release notes start -->\\n"
orphan_prefix = "+"
ignore = ["README.md"]

[[tool.towncrier.type]]
directory = "added"
name = "Added"

[[tool.towncrier.type]]
directory = "fixed"
name = "Fixed"
"""
# REUSE-IgnoreStart
HEADER = "<!--\nSPDX-License-Identifier: AGPL-3.0-or-later\nSC-NeuroCore — fragment\n-->\n\n"
# REUSE-IgnoreEnd
CHANGELOG = f"# Changelog\n\n## [Unreleased]\n\nFragments.\n\n{MARKER}\n\n## [1.0.0] - 2026-01-02\n"


def _layout(tmp_path: Path, config: str = CONFIG, changelog: str = CHANGELOG) -> Path:
    """Return a repository root with the configuration, a changelog and an empty fragment folder."""
    (tmp_path / "pyproject.toml").write_text(config, encoding="utf-8")
    (tmp_path / "CHANGELOG.md").write_text(changelog, encoding="utf-8")
    (tmp_path / "changelog.d").mkdir()
    (tmp_path / "changelog.d" / "README.md").write_text("# Guide\n", encoding="utf-8")
    return tmp_path


def _fragment(root: Path, name: str, text: str | bytes) -> None:
    """Write one file into the fragment folder."""
    path = root / "changelog.d" / name
    if isinstance(text, bytes):
        path.write_bytes(text)
    else:
        path.write_text(text, encoding="utf-8")


def test_the_repository_itself_is_in_order() -> None:
    """The repository's own configuration, fragments and changelog pass, run as a command."""
    done = subprocess.run(
        [sys.executable, "-m", "tools.check_changelog_fragments", "--root", str(ROOT)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=time_limit(1800),
    )
    assert done.returncode == 0, done.stderr
    assert "fragment(s) in order" in done.stdout


def test_well_formed_fragments_pass(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Orphan fragments of configured types with plain text pass, and are counted."""
    root = _layout(tmp_path)
    _fragment(root, "+doctor-age.fixed.md", HEADER + "**Doctor reads the age** late.\n")
    _fragment(root, "+scanner.added.md", HEADER + "A new scanner.\n")
    assert main(["--root", str(root)]) == 0
    assert "2 fragment(s) in order" in capsys.readouterr().out


@pytest.mark.parametrize(
    "name",
    ["notes.md", "+x.added", "+x.unknown.md", "+X.added.md", "+a.b.added.md", "x.added.md"],
    ids=["no-type", "no-extension", "unknown-type", "upper-case", "dotted-slug", "no-prefix"],
)
def test_a_misnamed_fragment_is_refused(
    tmp_path: Path, name: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """A name towncrier would refuse or render oddly fails with the expected form."""
    root = _layout(tmp_path)
    _fragment(root, name, HEADER + "Text.\n")
    assert main(["--root", str(root)]) == 1
    assert "+<slug>.<type>.md with a type of added, fixed" in capsys.readouterr().err


def test_a_directory_named_like_a_fragment_is_refused(tmp_path: Path) -> None:
    """Only regular files can be fragments."""
    root = _layout(tmp_path)
    (root / "changelog.d" / "+nested.added.md").mkdir()
    problems = fragment_problems(root / "changelog.d", read_config(root / "pyproject.toml"))
    assert problems == [
        "changelog.d/+nested.added.md: name a fragment +<slug>.<type>.md with a type of "
        "added, fixed"
    ]


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        ("  \n", "empty"),
        ("Text.\n", "no licence header in an HTML comment"),
        ("Text <!-- note --> more.\n", "no licence header in an HTML comment"),
        (HEADER.replace("-->", ""), "no licence header in an HTML comment"),
        (HEADER, "no entry below the header"),
        (HEADER + "# Heading\n", "the template writes the heading and the bullet"),
        (HEADER + "- bullet\n", "the template writes the heading and the bullet"),
        (HEADER + "* bullet\n", "the template writes the heading and the bullet"),
        (b"\xff\xfe", "not UTF-8 text"),
    ],
    ids=[
        "empty",
        "no-header",
        "another-comment",
        "open-header",
        "header-alone",
        "heading",
        "dash-bullet",
        "star-bullet",
        "not-utf8",
    ],
)
def test_a_malformed_entry_is_refused(tmp_path: Path, text: str | bytes, problem: str) -> None:
    """An entry must be text the template can wrap in one bullet."""
    root = _layout(tmp_path)
    _fragment(root, "+entry.added.md", text)
    problems = fragment_problems(root / "changelog.d", read_config(root / "pyproject.toml"))
    assert problems == [f"changelog.d/+entry.added.md: {problem}"]


def test_a_missing_fragment_directory_is_refused(tmp_path: Path) -> None:
    """The fragment folder must exist, even when it holds no fragment."""
    root = _layout(tmp_path)
    shutil.rmtree(root / "changelog.d")
    assert main(["--root", str(root)]) == 1


@pytest.mark.parametrize(
    ("changelog", "problem"),
    [
        ("# Changelog\n\n## [Unreleased]\n", "must hold the start marker exactly once"),
        (f"## [Unreleased]\n{MARKER}\n{MARKER}\n", "must hold the start marker exactly once"),
        (f"{MARKER}\n## [Unreleased]\n", "must follow ## [Unreleased] alone"),
        (
            f"## [Unreleased]\n## [1.0.0] - 2026-01-02\n{MARKER}\n",
            "must follow ## [Unreleased] alone",
        ),
    ],
    ids=["missing", "twice", "before-unreleased", "after-a-release"],
)
def test_the_marker_sits_under_unreleased_once(
    tmp_path: Path, changelog: str, problem: str
) -> None:
    """New sections go below the marker, so it stands between Unreleased and the releases."""
    root = _layout(tmp_path, changelog=changelog)
    config = read_config(root / "pyproject.toml")
    (found,) = changelog_problems(changelog, config, None)
    assert problem in found
    assert main(["--root", str(root)]) == 1


def test_an_unreadable_changelog_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A missing changelog is a problem, not a crash."""
    root = _layout(tmp_path)
    (root / "CHANGELOG.md").unlink()
    assert main(["--root", str(root)]) == 1
    assert "cannot read CHANGELOG.md" in capsys.readouterr().err


def test_a_release_needs_its_section_and_no_fragment(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """At a release the fragments are built, and the newest section is the release's."""
    root = _layout(tmp_path)
    assert main(["--root", str(root), "--release", "1.0.0"]) == 0
    assert main(["--root", str(root), "--release", "1.0.1"]) == 1
    assert "first section below the marker is not 1.0.1" in capsys.readouterr().err
    _fragment(root, "+left.added.md", HEADER + "Not yet built.\n")
    assert main(["--root", str(root), "--release", "1.0.0"]) == 1
    assert "run towncrier build before releasing 1.0.0" in capsys.readouterr().err


@pytest.mark.parametrize(
    "changelog",
    [
        f"## [Unreleased]\n{MARKER}\n",
        f"## [Unreleased]\n{MARKER}\n## [1.0.0]\n",
    ],
    ids=["no-section", "undated-section"],
)
def test_a_release_without_a_dated_section_is_refused(tmp_path: Path, changelog: str) -> None:
    """The built section carries the version and its date."""
    root = _layout(tmp_path, changelog=changelog)
    assert main(["--root", str(root), "--release", "1.0.0"]) == 1


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ("[tool.ruff]\n", "has no [tool.towncrier] table"),
        ("tool = 1\n", "has no [tool.towncrier] table"),
        ('[tool.towncrier]\ndirectory = "d"\n', "must declare its fragment types"),
        (
            '[tool.towncrier]\n[[tool.towncrier.type]]\nname = "Added"\n',
            "needs a lower-case directory",
        ),
        (
            '[tool.towncrier]\ntype = ["added"]\n',
            "needs a lower-case directory",
        ),
        (
            '[tool.towncrier]\nignore = "README.md"\n'
            '[[tool.towncrier.type]]\ndirectory = "added"\n',
            "ignore must be a list of file names",
        ),
        (
            '[tool.towncrier]\n[[tool.towncrier.type]]\ndirectory = "added"\n',
            "directory must be a non-empty string",
        ),
        ("not = [toml\n", "cannot read"),
    ],
    ids=[
        "no-table",
        "no-tool-table",
        "no-types",
        "type-without-directory",
        "type-not-a-table",
        "ignore-not-a-list",
        "no-directory",
        "not-toml",
    ],
)
def test_a_bad_configuration_is_refused(
    tmp_path: Path, config: str, message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """The check refuses to run, with status 2, on a configuration it cannot rely on."""
    root = _layout(tmp_path, config=config)
    with pytest.raises(FragmentConfigError, match=message.replace("[", r"\[")):
        read_config(root / "pyproject.toml")
    assert main(["--root", str(root)]) == 2
    assert message in capsys.readouterr().err
