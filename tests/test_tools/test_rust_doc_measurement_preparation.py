# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — what the hosted job builds before a Rust documentation measurement

"""Hold that a measurement compiles no dependency again after the hosted job has prepared it.

The engine links Z3, whose build takes most of the limit a measurement has. The job therefore
builds the dependencies in a step of its own. Cargo uses them again only when that step asks for
the same kind of build as the measurement, so the step's own command runs here on a small crate.
"""

from __future__ import annotations

from collections.abc import Iterator
import os
from pathlib import Path
import subprocess

import pytest

from tools.ci_workflow_inventory import ci_job
from tools.rust_doc_measurement import measure_rust_findings
from tools.rust_doc_symbols import NativeParser, build_parser

REPO = Path(__file__).resolve().parents[2]
STEP = "Build the crates the engine's documentation check needs"
RATCHET = "Original engine Rust documentation debt"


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


def _pinned_crate_with_a_native_dependency(root: Path) -> Path:
    """Create a repository whose library needs a crate that builds something first, as Z3's does."""
    package = '[package]\nname = "{}"\nversion = "0.0.0"\nedition = "2021"\n'
    sources = {
        "Cargo.toml": package.format("prepared") + '[dependencies]\nnative = { path = "native" }\n',
        "src/lib.rs": "//! Crate.\npub fn plain() {\n    native::native();\n}\n",
        "native/Cargo.toml": package.format("native")
        + '[build-dependencies]\nhelper = { path = "../helper" }\n',
        "native/build.rs": "//! Build script.\nfn main() {\n    helper::helper();\n}\n",
        "native/src/lib.rs": "//! Native crate.\n/// Nothing.\npub fn native() {}\n",
        "helper/Cargo.toml": package.format("helper"),
        "helper/src/lib.rs": "//! Helper of the build script.\n/// Nothing.\npub fn helper() {}\n",
        "rust-toolchain.toml": (REPO / "engine/rust-toolchain.toml").read_text(encoding="utf-8"),
    }
    for name, text in sources.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")
    for argv in (
        ["git", "init", "-q", "--initial-branch=main"],
        ["cargo", "generate-lockfile", "--offline"],
        ["git", "add", "--", "."],
    ):
        subprocess.run(argv, cwd=root, capture_output=True, check=True)
    return root


def _dependencies(folder: Path) -> dict[Path, int]:
    """Return when each compiled file of the two dependencies was written."""
    return {
        path: path.stat().st_mtime_ns
        for path in folder.rglob("*")
        if path.suffix in {".rmeta", ".rlib"} and path.name.startswith(("libnative", "libhelper"))
    }


def _measure_after(command: str, root: Path, parser: NativeParser, folder: Path) -> bool:
    """Prepare the crate with *command*, measure it, and tell whether a dependency was built again."""
    subprocess.run(["bash", "-euo", "pipefail", "-c", command], cwd=root, check=True)
    prepared = _dependencies(folder)
    assert {path.name.split("-")[0] for path in prepared} == {"libnative", "libhelper"}
    measured = measure_rust_findings(root, "Cargo.toml", parser=parser)
    assert [case.identity for case in measured.cases] == ["/function:plain"]
    return _dependencies(folder) != prepared


def test_the_step_of_the_hosted_job_prepares_every_dependency(
    parser: NativeParser, build_folder: Path, tmp_path: Path
) -> None:
    """After the step's own command the measurement compiles nothing but the library."""
    steps = {step.get("name"): step.get("run") for step in ci_job("rust-documentation")["steps"]}
    names = list(steps)
    assert names.index(STEP) == names.index(RATCHET) - 1
    command = str(steps[STEP])
    assert command.count("engine/Cargo.toml") == 1
    root = _pinned_crate_with_a_native_dependency(tmp_path / "crate")
    command = command.replace("engine/Cargo.toml", "Cargo.toml")
    assert not _measure_after(command, root, parser, build_folder)


def test_a_full_build_does_not_prepare_the_measurement(
    parser: NativeParser, build_folder: Path, tmp_path: Path
) -> None:
    """After a build of the library, as the ratchet once ran it, the dependencies are built again."""
    root = _pinned_crate_with_a_native_dependency(tmp_path / "crate")
    command = "cargo rustc --locked --lib --manifest-path Cargo.toml"
    assert _measure_after(command, root, parser, build_folder)
