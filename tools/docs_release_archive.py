# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Documentation archive of each release

"""Keep the documentation of every release under ``/releases/`` of the site.

The site itself shows the documentation of ``main``. The branch ``gh-pages`` holds one folder per
release, ``releases/X.Y.Z``, the redirect ``releases/latest`` to the highest one and the list
``releases/versions.json`` for the version menu. The branch only grows: an archived release is never
written again. Three jobs of ``.github/workflows/docs.yml`` use the three commands::

    python tools/docs_release_archive.py build vX.Y.Z FOLDER   # builds with mike, cannot write
    python tools/docs_release_archive.py accept FOLDER         # checks again, then may be pushed
    python tools/docs_release_archive.py export SITE           # copies the archive into the site

``build`` runs the documentation tools, which come from other projects, in a job without any write
permission. ``accept`` and ``export`` need only Git and the standard library.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

BRANCH = "gh-pages"
FOLDER = "releases"
REMOTE_REF = f"refs/remotes/origin/{BRANCH}"
CANDIDATE = "refs/docs-archive/candidate"
ACCEPTED = "refs/docs-archive/accepted"
LARGEST_LIST = 262_144
_TAG = re.compile(r"v((?:0|[1-9]\d*)\.(?:0|[1-9]\d*)\.(?:0|[1-9]\d*))")
_SITE = re.compile(r"^site_url: (https://\S+?)/?$", re.MULTILINE)
#: A commit that ``mike`` writes is made by the same account as the other automatic commits.
_AUTHOR = {
    "GIT_CONFIG_COUNT": "2",
    "GIT_CONFIG_KEY_0": "user.name",
    "GIT_CONFIG_VALUE_0": "github-actions[bot]",
    "GIT_CONFIG_KEY_1": "user.email",
    "GIT_CONFIG_VALUE_1": "41898282+github-actions[bot]@users.noreply.github.com",
}


class ArchiveError(ValueError):
    """The archive, or a step from one state of it to the next, breaks a rule."""


@dataclass(frozen=True)
class Archive:
    """The releases that one commit of the branch holds.

    Attributes
    ----------
    trees : dict[str, str]
        Version of each archived release, with the object id of its folder.
    latest : str | None
        The version to which ``latest`` leads, or ``None`` for an empty archive.
    """

    trees: dict[str, str]
    latest: str | None


def git(repo: Path, *arguments: str, extra: Mapping[str, str] | None = None) -> str:
    """Run Git in a repository and return what it prints.

    Parameters
    ----------
    repo : Path
        Repository.
    *arguments : str
        Arguments of Git.
    extra : Mapping[str, str] | None, default=None
        Further environment variables.

    Returns
    -------
    str
        Standard output.

    Raises
    ------
    ArchiveError
        If Git fails.
    """
    done = subprocess.run(
        ["git", "-C", str(repo), *arguments],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, **(extra or {})},
    )
    if done.returncode != 0:
        raise ArchiveError(f"git {' '.join(arguments)}: {done.stderr.strip()}")
    return done.stdout


def version_of(tag: str) -> str:
    """Return the version that a release tag names.

    Parameters
    ----------
    tag : str
        A tag such as ``v4.4.0``.

    Returns
    -------
    str
        The version, here ``4.4.0``.

    Raises
    ------
    ArchiveError
        If the tag is not of this form; a release candidate gets no archive.
    """
    match = _TAG.fullmatch(tag)
    if match is None:
        raise ArchiveError(f"{tag!r} is not a release tag vX.Y.Z")
    return match.group(1)


def _order(version: str) -> tuple[int, ...]:
    """Return the key by which versions are ordered."""
    version_of(f"v{version}")
    return tuple(int(part) for part in version.split("."))


def _entries(repo: Path, tree: str) -> dict[str, tuple[str, str, str]]:
    """Return mode, kind and object id of each entry of a Git tree, by its name."""
    found = {}
    for line in git(repo, "ls-tree", "-z", tree).split("\0")[:-1]:
        kind, name = line.split("\t", maxsplit=1)
        mode, what, object_id = kind.split(" ")
        found[name] = (mode, what, object_id)
    return found


def read_archive(repo: Path, commit: str | None) -> Archive:
    """Read the archive of one commit and compare its list with its folders.

    Parameters
    ----------
    repo : Path
        Repository with the commit.
    commit : str | None
        Commit of the branch, or ``None`` when the branch does not exist yet.

    Returns
    -------
    Archive
        Its releases.

    Raises
    ------
    ArchiveError
        If the list and the folders disagree, or ``latest`` is not the highest version.
    """
    if commit is None or FOLDER not in _entries(repo, commit):
        return Archive({}, None)
    entries = _entries(repo, f"{commit}:{FOLDER}")
    if "versions.json" not in entries:
        raise ArchiveError(f"{FOLDER}/ has no versions.json")
    listing = f"{commit}:{FOLDER}/versions.json"
    if int(git(repo, "cat-file", "-s", listing)) > LARGEST_LIST:
        raise ArchiveError(f"versions.json is larger than {LARGEST_LIST} bytes")
    try:
        listed = {
            str(item["version"]): item["aliases"] for item in json.loads(git(repo, "show", listing))
        }
    except (ValueError, TypeError, KeyError) as error:
        raise ArchiveError(f"versions.json is not a list of versions: {error}") from error
    folders = {name for name, (_mode, what, _id) in entries.items() if what == "tree"}
    if not listed or folders != {*listed, "latest"}:
        raise ArchiveError(
            f"versions.json lists {sorted(listed)}, the folders are {sorted(folders)}"
        )
    highest = max(listed, key=_order)
    if listed != {version: ["latest"] if version == highest else [] for version in listed}:
        raise ArchiveError(f"latest must be the highest version, {highest}, and the only alias")
    return Archive({version: entries[version][2] for version in listed}, highest)


def check_step(repo: Path, before: str | None, after: str, version: str) -> None:
    """Check that one step of the archive adds one release and changes nothing else.

    Parameters
    ----------
    repo : Path
        Repository with both commits.
    before : str | None
        Published commit of the branch, or ``None`` for the first release.
    after : str
        Commit that is to follow.
    version : str
        The added release.

    Raises
    ------
    ArchiveError
        If the step does not follow the published commit, touches an archived release or a file
        outside the archive, or holds a link, a submodule or no start page.
    """
    if before is not None:
        git(repo, "merge-base", "--is-ancestor", before, after)
    old, new = read_archive(repo, before), read_archive(repo, after)
    if new.trees.keys() - old.trees.keys() != {version} or version in old.trees:
        raise ArchiveError(f"the step does not add exactly {version}")
    changed = [name for name, tree in old.trees.items() if new.trees.get(name) != tree]
    if changed:
        raise ArchiveError(f"the step changes the archived releases {changed}")
    outside = {name for name in _entries(repo, after) if name not in {FOLDER, ".nojekyll"}}
    if outside:
        raise ArchiveError(f"the branch holds more than the archive: {sorted(outside)}")
    special = [
        line
        for line in git(repo, "ls-tree", "-r", "-z", after).split("\0")
        if line.startswith(("120000 ", "160000 "))
    ]
    if special:
        raise ArchiveError(f"the archive holds links or submodules: {special[:3]}")
    if "index.html" not in _entries(repo, f"{after}:{FOLDER}/{version}"):
        raise ArchiveError(f"the release {version} has no start page")


def fetch(repo: Path) -> str | None:
    """Fetch the published archive from ``origin``.

    Parameters
    ----------
    repo : Path
        Checkout of the repository.

    Returns
    -------
    str | None
        Commit of the branch, or ``None`` when ``origin`` has no such branch. An unreachable
        ``origin`` is an error, so that the site never loses its archive unnoticed.
    """
    if not git(repo, "ls-remote", "--heads", "origin", f"refs/heads/{BRANCH}"):
        return None
    git(repo, "fetch", "--no-tags", "origin", f"+refs/heads/{BRANCH}:{REMOTE_REF}")
    return git(repo, "rev-parse", f"{REMOTE_REF}^{{commit}}").strip()


def _mike(worktree: Path, *arguments: str) -> None:
    """Run ``mike`` for the release in a worktree; what it prints goes to standard error."""
    program = shutil.which("mike")
    if program is None:
        raise ArchiveError("mike is not installed; requirements/docs.txt holds it")
    # mike starts the first mkdocs on PATH; that must be the one of its own environment.
    path = os.pathsep.join([str(Path(program).resolve().parent), os.environ["PATH"]])
    done = subprocess.run(
        [program, *arguments],
        cwd=worktree,
        stdout=sys.stderr,
        check=False,
        env={**os.environ, **_AUTHOR, "PATH": path, "PYTHONPATH": str(worktree / "src")},
    )
    if done.returncode != 0:
        raise ArchiveError(f"mike {arguments[0]} ended with status {done.returncode}")


def build(repo: Path, tag: str, folder: Path) -> bool:
    """Build the documentation of a release and pack the step that adds it to the archive.

    Parameters
    ----------
    repo : Path
        Checkout with the tag; its local branch ``gh-pages`` is written.
    tag : str
        Release tag.
    folder : Path
        Folder for ``step.bundle`` and ``step.json``.

    Returns
    -------
    bool
        False when the release is archived already and nothing was made.

    Raises
    ------
    ArchiveError
        If the tag is missing or the documentation cannot be built.
    """
    version = version_of(tag)
    source = git(repo, "rev-parse", "--verify", f"refs/tags/{tag}^{{commit}}").strip()
    before = fetch(repo)
    archive = read_archive(repo, before)
    if version in archive.trees:
        return False
    if before is not None:
        git(repo, "update-ref", f"refs/heads/{BRANCH}", before)
    highest = max([version, *archive.trees], key=_order) == version
    with tempfile.TemporaryDirectory() as made:
        worktree = Path(made) / "release"
        git(repo, "worktree", "add", "--detach", str(worktree), source)
        try:
            site = _SITE.search((worktree / "mkdocs.yml").read_text("utf-8"))
            if site is None:
                raise ArchiveError("mkdocs.yml names no https site_url")
            (worktree / "mkdocs-archive.yml").write_text(
                f"INHERIT: mkdocs.yml\nsite_url: {site.group(1)}/{FOLDER}/\nstrict: true\n"
                "extra:\n  version:\n    provider: mike\n",
                "utf-8",
            )
            common = ("--config-file", "mkdocs-archive.yml", "--branch", BRANCH)
            aliases = ("--update-aliases", version, "latest") if highest else (version,)
            _mike(
                worktree,
                "deploy",
                *common,
                "--deploy-prefix",
                FOLDER,
                "--alias-type",
                "redirect",
                *aliases,
            )
            if archive.latest is None:
                _mike(worktree, "set-default", *common, "--deploy-prefix", FOLDER, "latest")
        finally:
            git(repo, "worktree", "remove", "--force", str(worktree))
    after = git(repo, "rev-parse", f"refs/heads/{BRANCH}").strip()
    check_step(repo, before, after, version)
    folder.mkdir(parents=True, exist_ok=True)
    known = [f"^{before}"] if before is not None else []
    git(
        repo,
        "bundle",
        "create",
        str(folder.resolve() / "step.bundle"),
        f"refs/heads/{BRANCH}",
        *known,
    )
    step = {"version": version, "before": before, "after": after}
    (folder / "step.json").write_text(json.dumps(step, indent=2) + "\n", "utf-8")
    return True


def accept(repo: Path, folder: Path) -> str:
    """Check a packed step against the published archive and keep it for the push.

    Parameters
    ----------
    repo : Path
        Checkout of the repository; the accepted commit is kept there as ``refs/docs-archive/accepted``.
    folder : Path
        Folder that :func:`build` wrote.

    Returns
    -------
    str
        The accepted commit.

    Raises
    ------
    ArchiveError
        If the branch has moved since the build, or the step breaks a rule.
    """
    step = json.loads((folder / "step.json").read_text("utf-8"))
    published = fetch(repo)
    if step["before"] != published:
        raise ArchiveError(f"{BRANCH} is at {published}, the step was built on {step['before']}")
    git(
        repo,
        "fetch",
        "--no-tags",
        str((folder / "step.bundle").resolve()),
        f"+refs/heads/{BRANCH}:{CANDIDATE}",
    )
    after = git(repo, "rev-parse", f"{CANDIDATE}^{{commit}}").strip()
    if after != step["after"]:
        raise ArchiveError(f"the bundle holds {after}, not {step['after']}")
    check_step(repo, published, after, version_of(f"v{step['version']}"))
    git(repo, "update-ref", ACCEPTED, after)
    return after


def export(repo: Path, site: Path) -> int:
    """Copy the published archive into the built site.

    Parameters
    ----------
    repo : Path
        Checkout of the repository.
    site : Path
        Folder of the built site.

    Returns
    -------
    int
        Number of releases in the archive.

    Raises
    ------
    ArchiveError
        If the site is not built or has a page of this name.
    """
    if not (site / "index.html").is_file() or (site / FOLDER).exists():
        raise ArchiveError(f"{site} is not a built site without {FOLDER}/")
    published = fetch(repo)
    archive = read_archive(repo, published)
    if published is None or archive.latest is None:
        return 0
    with tempfile.TemporaryDirectory() as made:
        index = {"GIT_INDEX_FILE": str(Path(made) / "index")}
        git(repo, "read-tree", f"--prefix={FOLDER}/", f"{published}:{FOLDER}", extra=index)
        git(repo, "checkout-index", "--all", f"--prefix={site.resolve()}{os.sep}", extra=index)
    return len(archive.trees)


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command and return the exit status.

    Parameters
    ----------
    argv : Sequence[str] | None, default=None
        Command-line arguments; ``sys.argv[1:]`` when omitted.

    Returns
    -------
    int
        0 on success, 1 when a rule is broken.
    """
    parser = argparse.ArgumentParser(description="Keep the documentation of every release.")
    parser.add_argument("--repo", type=Path, default=Path())
    commands = parser.add_subparsers(dest="command", required=True)
    building = commands.add_parser("build", help="build the documentation of a release tag")
    building.add_argument("tag")
    building.add_argument("folder", type=Path)
    commands.add_parser("accept", help="check a built step").add_argument("folder", type=Path)
    commands.add_parser("export", help="copy the archive into a site").add_argument(
        "site", type=Path
    )
    chosen = parser.parse_args(argv)
    try:
        if chosen.command == "build":
            print(f"made={str(build(chosen.repo, chosen.tag, chosen.folder)).lower()}")
        elif chosen.command == "accept":
            print(f"accepted={accept(chosen.repo, chosen.folder)}")
        else:
            print(f"releases={export(chosen.repo, chosen.site)}")
    except ArchiveError as error:
        print(f"docs-release-archive: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
