# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — one recipe for the released wheel and source archive

"""Build the wheel and the source archive of a commit so that every build gives the same bytes.

The release workflows and anyone who wants to check a release run the same
recipe, after building the Studio user interface::

    python -m pip install --require-hashes -r requirements/build.txt
    python tools/build_release_payload.py --output dist

1. The files of ``HEAD`` are written into a new directory, so uncommitted
   changes and leftovers of the checkout never reach the package. The built
   Studio user interface is the one thing taken from the checkout.
2. The running build tools must have the versions that ``requirements/build.txt``
   of that commit pins, because they write the archives.
3. The build runs under umask 0022 with ``SOURCE_DATE_EPOCH`` set to the commit
   time. The wheel then holds the same modes and times everywhere.
4. The source archive is written again with sorted members, the commit time, the
   modes 0644 and 0755 and no owner. setuptools copies those from the disk.

The compressed bytes also depend on the zlib of the Python that builds. The
workflows use Python 3.14.11 on Ubuntu 24.04.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import gzip
import importlib.metadata
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
STUDIO_UI = Path("studio/frontend/dist")
REQUIREMENTS = Path("requirements/build.txt")
BUILD_TOOLS = ("build", "setuptools")
BUILD_UMASK = 0o022


class PayloadError(Exception):
    """The commit cannot be built as the recipe requires."""


def _git(root: Path, *arguments: str, index: Path | None = None) -> str:
    """Run one Git command, with a private index if given, and return its output."""
    environment = dict(os.environ)
    if index is not None:
        environment["GIT_INDEX_FILE"] = str(index)
    done = subprocess.run(
        ["git", "-C", str(root), *arguments],
        capture_output=True,
        text=True,
        check=False,
        env=environment,
    )
    if done.returncode != 0:
        raise PayloadError(f"git {arguments[0]} failed: {done.stderr.strip()}")
    return done.stdout.strip()


def export_commit(root: Path, commit: str, tree: Path) -> None:
    """Write the files of a commit into a new directory.

    A commit that Git cannot read ends in a ``PayloadError``.

    Parameters
    ----------
    root : Path
        The repository.
    commit : str
        The commit to write.
    tree : Path
        Directory to create. A private index is written beside it.
    """
    tree.mkdir()
    index = tree.with_name(f"{tree.name}.index")
    _git(root, "read-tree", commit, index=index)
    _git(root, "checkout-index", "--all", f"--prefix={tree}{os.sep}", index=index)


def require_pinned_tools(
    requirements: str, installed: Callable[[str], str] = importlib.metadata.version
) -> None:
    """Refuse to build with other tools than the commit pins.

    Parameters
    ----------
    requirements : str
        Text of the pinned requirements file.
    installed : Callable[[str], str], default=importlib.metadata.version
        Returns the version of an installed distribution.

    Raises
    ------
    PayloadError
        If a tool is not pinned, not installed, or installed in another version.
    """
    for name in BUILD_TOOLS:
        pin = re.search(rf"^{name}==([^\s\\;]+)", requirements, re.MULTILINE)
        if pin is None:
            raise PayloadError(f"{REQUIREMENTS} pins no {name}")
        try:
            found = installed(name)
        except importlib.metadata.PackageNotFoundError:
            found = "nothing"
        if found != pin[1]:
            raise PayloadError(f"{name} {pin[1]} is pinned, {found} is installed")


def normalise_source_archive(archive: Path, epoch: int) -> None:
    """Write a source archive again without traces of the machine that built it.

    Parameters
    ----------
    archive : Path
        The ``.tar.gz`` file, replaced in place.
    epoch : int
        Time of every member and of the gzip header, in seconds.

    Raises
    ------
    PayloadError
        If the archive holds anything but files and directories.
    """
    clean = archive.with_name(f"{archive.name}.clean")
    with (
        tarfile.open(archive, "r:gz") as source,
        clean.open("wb") as raw,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=epoch) as packed,
        tarfile.open(fileobj=packed, mode="w", format=tarfile.PAX_FORMAT) as target,
    ):
        for member in sorted(source.getmembers(), key=lambda entry: entry.name):
            if not (member.isfile() or member.isdir()):
                raise PayloadError(f"{archive.name} holds {member.name}, which is not a file")
            entry = tarfile.TarInfo(member.name)
            entry.type = member.type
            entry.size = member.size
            entry.mtime = epoch
            entry.mode = 0o755 if member.isdir() or member.mode & 0o100 else 0o644
            target.addfile(entry, source.extractfile(member))
    clean.replace(archive)


def build_payload(root: Path, output: Path, work: Path) -> list[Path]:
    """Build the wheel and the source archive of ``HEAD``.

    Parameters
    ----------
    root : Path
        The checkout.
    output : Path
        Directory for the two files; must not hold any file yet.
    work : Path
        Empty directory for the exported files and the first archives.

    Returns
    -------
    list[Path]
        The source archive and the wheel in ``output``.

    Raises
    ------
    PayloadError
        If the output directory is not empty, the tools differ from their pins,
        or the build fails.
    """
    if output.exists() and any(output.iterdir()):
        raise PayloadError(f"{output} is not empty")
    commit, epoch = _git(root, "show", "-s", "--format=%H %ct", "HEAD").split()
    previous = os.umask(BUILD_UMASK)
    try:
        tree = work / "tree"
        export_commit(root, commit, tree)
        require_pinned_tools((tree / REQUIREMENTS).read_text(encoding="utf-8"))
        if (root / STUDIO_UI).is_dir():
            shutil.copytree(root / STUDIO_UI, tree / STUDIO_UI, copy_function=shutil.copyfile)
        output.mkdir(parents=True, exist_ok=True)
        done = subprocess.run(
            [sys.executable, "-m", "build", "--no-isolation", "--outdir", str(output.resolve())],
            cwd=tree,
            env={**os.environ, "SOURCE_DATE_EPOCH": epoch},
            check=False,
        )
        if done.returncode != 0:
            raise PayloadError(f"the build failed with exit code {done.returncode}")
        for archive in output.glob("*.tar.gz"):
            normalise_source_archive(archive, int(epoch))
    finally:
        os.umask(previous)
    return sorted(output.iterdir())


def main(argv: Sequence[str] | None = None) -> int:
    """Build the payload named on the command line and return the exit status.

    Parameters
    ----------
    argv : Sequence[str] | None, default=None
        Command line arguments, or ``None`` for those of the process.

    Returns
    -------
    int
        0 when both archives were written, 1 when the recipe could not be followed.
    """
    parser = argparse.ArgumentParser(description="Build the released wheel and source archive.")
    parser.add_argument("--output", type=Path, required=True, help="new or empty directory")
    parser.add_argument("--root", type=Path, default=ROOT, help="checkout to build")
    options = parser.parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="release-payload-") as work:
        try:
            files = build_payload(options.root, options.output, Path(work))
        except PayloadError as error:
            print(f"release-payload: refused: {error}", file=sys.stderr)
            return 1
    for path in files:
        print(f"release-payload: wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
