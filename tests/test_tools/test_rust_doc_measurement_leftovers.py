# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — what a Rust documentation measurement leaves in the build folder

"""Hold that a measurement compiles no machine code and leaves no library behind."""

from __future__ import annotations

from collections.abc import Iterator
import os
from pathlib import Path
import subprocess

import pytest

from tools.rust_doc_measurement import discard_library, measure_rust_findings
from tools.rust_doc_symbols import NativeParser, build_parser
from tools.host_limits import time_limit

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def parser() -> NativeParser:
    """Build the actual Rust source identity producer once for this module."""
    return build_parser(REPO)


@pytest.fixture
def build_folder(tmp_path: Path) -> Iterator[Path]:
    """Give Cargo a build folder of the test's own, whatever folder the caller shares."""
    shared = os.environ.get("CARGO_TARGET_DIR")
    own = tmp_path / "build"
    os.environ["CARGO_TARGET_DIR"] = str(own)
    yield own
    if shared is None:
        del os.environ["CARGO_TARGET_DIR"]
    else:
        os.environ["CARGO_TARGET_DIR"] = shared


def _crate(root: Path) -> Path:
    """Create a Git repository with a Rust library of one undocumented function."""
    (root / "src").mkdir(parents=True)
    (root / "Cargo.toml").write_text(
        '[package]\nname = "leftover"\nversion = "0.0.0"\nedition = "2021"\n'
        '[lib]\ncrate-type = ["cdylib", "rlib"]\n',
        encoding="utf-8",
    )
    (root / "src/lib.rs").write_text("//! Crate.\npub fn plain() {}\n", encoding="utf-8")
    for argv in (
        ["git", "init", "-q", "--initial-branch=main"],
        ["cargo", "generate-lockfile", "--offline"],
        ["git", "add", "--", "."],
    ):
        subprocess.run(argv, cwd=root, capture_output=True, check=True, timeout=time_limit(600))
    return root


def _libraries(folder: Path) -> set[Path]:
    """Return every compiled library in a build folder, without the compiler's incremental cache."""
    return {
        path
        for path in folder.rglob("*")
        if path.suffix in {".rmeta", ".rlib", ".so", ".dylib", ".dll", ".a"}
        and "incremental" not in path.parts
    }


def _incremental_caches(folder: Path) -> int:
    """Count the incremental caches of the compiler, one for each kind of build."""
    return len(list((folder / "debug/incremental").iterdir()))


def test_a_measurement_leaves_only_the_builds_of_others(
    parser: NativeParser, build_folder: Path, tmp_path: Path
) -> None:
    """Three measurements find the debt each time and keep an ordinary check build as it was."""
    root = _crate(tmp_path / "crate")
    subprocess.run(
        ["cargo", "check", "--locked", "--lib"],
        cwd=root,
        capture_output=True,
        check=True,
        timeout=time_limit(1800),
    )
    ordinary = _libraries(build_folder)
    assert len(ordinary) == 1
    caches = set()
    for _ in range(3):
        measured = measure_rust_findings(root, "Cargo.toml", parser=parser)
        assert [case.identity for case in measured.cases] == ["/function:plain"]
        assert _libraries(build_folder) == ordinary
        caches.add(_incremental_caches(build_folder))
    assert len(caches) == 1


def test_a_folder_of_one_compilation_goes_as_a_whole(tmp_path: Path) -> None:
    """The library, its dependency list and its fingerprint go; the neighbour stays."""
    unit = tmp_path / "leftover" / "0123abcd"
    neighbour = tmp_path / "leftover" / "4567cdef"
    for folder in (unit, neighbour):
        (folder / "out").mkdir(parents=True)
        (folder / "fingerprint").mkdir()
        (folder / "out" / f"libleftover-{folder.name}.rmeta").write_bytes(b"library")
    discard_library(unit / "out" / "libleftover-0123abcd.rmeta")
    assert not unit.exists()
    assert (neighbour / "out" / "libleftover-4567cdef.rmeta").read_bytes() == b"library"


def test_a_shared_folder_loses_only_the_library(tmp_path: Path) -> None:
    """Where compilations share a folder, everything but the named library stays."""
    shared = tmp_path / "debug" / "deps"
    shared.mkdir(parents=True)
    library = shared / "libleftover-0123abcd.rmeta"
    other = shared / "libother-4567cdef.rmeta"
    for path in (library, other):
        path.write_bytes(b"library")
    discard_library(library)
    assert not library.exists()
    assert other.read_bytes() == b"library"
