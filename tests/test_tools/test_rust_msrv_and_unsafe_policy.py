# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Every crate declares and builds with its MSRV; crates that need no unsafe code forbid it

"""Every crate declares its rust-version and CI builds it with exactly that toolchain.

``tools/check_rust_msrv.py`` lists every tracked crate except the vendored one and the cargo-fuzz
packages, refuses one without ``rust-version`` and builds each with ``cargo +VERSION check
--locked``. The crates whose own code needs no unsafe code forbid it.
"""

from __future__ import annotations

from pathlib import Path
import re
import subprocess
import tomllib
from typing import Any

import yaml

from tools import check_rust_msrv as check

ROOT = Path(__file__).resolve().parents[2]


def _parts(version: str) -> tuple[int, ...]:
    """Return a dotted version as integers.

    Parameters
    ----------
    version : str
        The version.

    Returns
    -------
    tuple of int
        Its numbers.
    """
    return tuple(int(part) for part in version.split("."))


def test_every_crate_declares_a_version_no_newer_than_the_pinned_stable() -> None:
    """Each listed crate declares rust-version, and none promises a toolchain CI does not have."""
    stable = tomllib.loads((ROOT / "tools/toolchain_manifest.toml").read_text(encoding="utf-8"))[
        "rust"
    ]["stable"]
    plan = check.crates()
    assert len(plan) >= 14
    for manifest, reason in check.DEFERRED.items():
        evidence = reason.split()[0]
        assert (ROOT / evidence).is_file() and manifest not in dict(plan), manifest
        assert "rust-version" not in (ROOT / manifest).read_text(encoding="utf-8"), manifest
    for manifest, version in plan:
        assert version is not None, manifest
        assert _parts(version) <= _parts(stable), (manifest, version)
    assert "engine/Cargo.toml" in dict(plan)
    assert not any(
        manifest.startswith(("bridge/vendor/", "fuzz/", "engine/fuzz/")) for manifest, _ in plan
    )


def test_the_check_refuses_a_missing_version_and_a_failed_build(tmp_path: Path) -> None:
    """A crate without rust-version fails at once; a build that fails with its version fails the check.

    Parameters
    ----------
    tmp_path : pathlib.Path
        A scratch repository.
    """
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    crate = tmp_path / "a" / "Cargo.toml"
    crate.parent.mkdir()
    crate.write_text('[package]\nname = "a"\nversion = "0.1.0"\n', encoding="utf-8")
    subprocess.run(["git", "-C", str(tmp_path), "add", "a/Cargo.toml"], check=True)
    assert check.main([], root=tmp_path) == 1
    crate.write_text(
        '[package]\nname = "a"\nversion = "0.1.0"\nrust-version = "1.90.0"\n', encoding="utf-8"
    )
    calls: list[list[str]] = []

    def run(command: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        return subprocess.CompletedProcess(command, 1 if command[0] == "cargo" else 0, "", "")

    assert check.main([], run=run, root=tmp_path) == 1
    assert calls == [
        ["rustup", "toolchain", "install", "1.90.0", "--profile", "minimal"],
        ["cargo", "+1.90.0", "check", "--locked", "--manifest-path", "a/Cargo.toml"],
    ]


def test_the_engine_workflow_runs_the_msrv_check() -> None:
    """The lint job of the engine workflow runs the check."""
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/v3-engine.yml").read_text(encoding="utf-8")
    )
    runs = [step.get("run", "") for step in workflow["jobs"]["rust-lint"]["steps"]]
    assert "python3 tools/check_rust_msrv.py" in runs


def test_the_msrv_check_runs_after_the_system_hdf5_the_shd_crate_links() -> None:
    """The SHD reader crate's build script needs HDF5's pkg-config metadata, so the job installs it first."""
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/v3-engine.yml").read_text(encoding="utf-8")
    )
    runs = [step.get("run", "") for step in workflow["jobs"]["rust-lint"]["steps"]]
    install = next(i for i, run in enumerate(runs) if "libhdf5-dev pkg-config" in run)
    assert "pkg-config --libs hdf5" in runs[install]
    assert install < runs.index("python3 tools/check_rust_msrv.py")
    build_script = ROOT / "src/sc_neurocore/accel/rust/safety/shd_native/build.rs"
    assert '"--libs", "hdf5"' in build_script.read_text(encoding="utf-8")


def test_the_engine_workflow_builds_the_spike_statistics_crate_without_pyo3() -> None:
    """The crate forbids unsafe code only without PyO3, so the lint job builds it that way."""
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/v3-engine.yml").read_text(encoding="utf-8")
    )
    runs = [step.get("run", "") for step in workflow["jobs"]["rust-lint"]["steps"]]
    assert (
        "cargo check --locked --manifest-path crates/spike_stats_core/Cargo.toml --no-default-features"
        in runs
    )


def test_crates_that_need_no_unsafe_code_forbid_it() -> None:
    """The documentation-symbol tool forbids unsafe code; the spike statistics crate does outside its PyO3 glue."""
    tool = (ROOT / "tools/rustdoc_symbols/src/main.rs").read_text(encoding="utf-8")
    assert "#![forbid(unsafe_code)]" in tool
    stats = (ROOT / "crates/spike_stats_core/src/lib.rs").read_text(encoding="utf-8")
    assert '#![cfg_attr(not(feature = "pyo3_bindings"), forbid(unsafe_code))]' in stats
    for source in (
        *(ROOT / "tools/rustdoc_symbols/src").glob("*.rs"),
        ROOT / "crates/spike_stats_core/src/lib.rs",
    ):
        code = "\n".join(
            line
            for line in source.read_text(encoding="utf-8").splitlines()
            if not line.strip().startswith("//")
        )
        assert not re.search(r"\bunsafe\s*(\{|fn|impl|extern)", code), source
