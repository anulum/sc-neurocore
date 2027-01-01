#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Lint of the Rust crates and Go modules outside the engine

"""Lint every Rust crate outside the engine, or all Go source, that the repository holds.

Clippy ran on the engine and on one tool only, and no Go module was read by ``go vet``. This command
takes the files from Git, so a crate or a module that is added later is linted without an edit. A
manifest that is not linted here stands in :data:`ELSEWHERE` with its reason.

A crate passes when ``cargo fmt`` changes nothing and Clippy has no finding. Clippy also asks for the
reason of each unsafe block. A Go module passes when ``gofmt`` changes nothing and ``go vet`` has no
finding, and so does a folder with Go files outside every module.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.host_limits import time_limit

#: Manifests that this command leaves out, and why.
ELSEWHERE = {
    "Cargo.toml": "the workspace of the engine, which has a Clippy step of its own",
    "engine/Cargo.toml": "the engine has a Clippy step of its own",
    "engine/fuzz/Cargo.toml": "fuzz targets need the nightly compiler and libFuzzer",
    "fuzz/Cargo.toml": "fuzz targets need the nightly compiler and libFuzzer",
    "bridge/vendor/rayon-core/Cargo.toml": "the source of another project, kept as it was released",
}
CLIPPY = ("-D", "warnings", "-D", "clippy::undocumented_unsafe_blocks")


def tracked(root: Path, name: str) -> list[str]:
    """Return the tracked files of one name, relative to the repository and in order.

    Parameters
    ----------
    root : Path
        Repository root.
    name : str
        File name, for example ``go.mod``, or a pattern such as ``*.go``.

    Returns
    -------
    list[str]
        Paths with forward slashes.
    """
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--", name, f"**/{name}"],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
        timeout=time_limit(60),
    )
    return sorted(filter(None, listed.stdout.split("\0")))


def crates(root: Path) -> list[str]:
    """Return the manifest of every crate that this command lints.

    Parameters
    ----------
    root : Path
        Repository root.

    Returns
    -------
    list[str]
        Each tracked ``Cargo.toml`` that :data:`ELSEWHERE` does not name.
    """
    return [manifest for manifest in tracked(root, "Cargo.toml") if manifest not in ELSEWHERE]


def _finds_something(command: Sequence[str], folder: Path, *, output_is_a_finding: bool) -> bool:
    """Run one linter, show what it says, and tell whether it found something."""
    done = subprocess.run(
        command, cwd=folder, capture_output=True, text=True, check=False, timeout=time_limit(1800)
    )
    found = done.returncode != 0 or (output_is_a_finding and bool(done.stdout))
    if found:
        sys.stdout.write(done.stdout)
        sys.stderr.write(done.stderr)
    return found


def lint_crate(root: Path, manifest: str) -> bool:
    """Tell whether one crate is formatted and has no finding.

    Parameters
    ----------
    root : Path
        Repository root. Cargo starts there, so the settings below ``.cargo`` apply.
    manifest : str
        The ``Cargo.toml`` of the crate.

    Returns
    -------
    bool
        ``True`` for a clean crate. The findings of any other are written out.
    """
    place = ("--manifest-path", manifest)
    return not (
        _finds_something(("cargo", "fmt", "--check", *place), root, output_is_a_finding=False)
        or _finds_something(
            ("cargo", "clippy", "--locked", "--all-targets", *place, "--", *CLIPPY),
            root,
            output_is_a_finding=False,
        )
    )


def go_folders(root: Path) -> dict[str, list[str]]:
    """Return the files of every Go module, and of every folder with Go files outside the modules.

    Parameters
    ----------
    root : Path
        Repository root.

    Returns
    -------
    dict[str, list[str]]
        The folder, relative to ``root``, and its tracked files, relative to the folder. A module
        below another one is a module of its own.
    """
    modules = {Path(manifest).parent for manifest in tracked(root, "go.mod")}
    folders: dict[str, list[str]] = {folder.as_posix(): [] for folder in sorted(modules)}
    for path in map(Path, tracked(root, "*.go")):
        owner = next((folder for folder in path.parents if folder in modules), path.parent)
        folders.setdefault(owner.as_posix(), []).append(path.relative_to(owner).as_posix())
    return folders


def lint_go(root: Path, folder: str) -> bool:
    """Tell whether the Go source of one folder is formatted and has no finding.

    Parameters
    ----------
    root : Path
        Repository root.
    folder : str
        A folder that :func:`go_folders` names.

    Returns
    -------
    bool
        ``True`` for clean source. The findings of any other are written out.
    """
    files = go_folders(root)[folder]
    packages = ["./..."] if (root / folder / "go.mod").is_file() else files
    return not (
        _finds_something(("gofmt", "-l", *files), root / folder, output_is_a_finding=True)
        or _finds_something(("go", "vet", *packages), root / folder, output_is_a_finding=False)
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Lint every crate, or all Go source, and return 0 when nothing has a finding.

    Parameters
    ----------
    argv : Sequence[str] | None, default=None
        Command-line arguments; the process arguments when omitted.

    Returns
    -------
    int
        0 when all are clean, 1 when one is not or when there is nothing to lint.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("language", choices=("rust", "go"))
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    root = args.repo.resolve()
    lint = lint_crate if args.language == "rust" else lint_go
    places = crates(root) if args.language == "rust" else list(go_folders(root))
    if not places:
        print(f"No {args.language} source: nothing to lint.", file=sys.stderr)
        return 1
    failed = [place for place in places if not lint(root, place)]
    if failed:
        print(f"{len(failed)} of {len(places)} have findings: {', '.join(failed)}", file=sys.stderr)
        return 1
    print(f"No finding in {len(places)} places with {args.language} source.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
