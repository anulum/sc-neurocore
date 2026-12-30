# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Every crate declares and builds with its MSRV; crates that need no unsafe code forbid it

"""Every crate declares its rust-version and CI builds it with exactly that toolchain.

``tools/check_rust_msrv.py`` lists every tracked package we own, including the two cargo-fuzz
packages. It refuses missing declarations and checks each package against its lockfile.
The crates whose own code needs no unsafe code forbid it.
"""

from __future__ import annotations

from pathlib import Path
import re
import subprocess
import tomllib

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
    tuple[int, ...]
        Its numbers.
    """
    return tuple(int(part) for part in version.split("."))


def test_every_crate_declares_a_version_no_newer_than_the_pinned_stable() -> None:
    """Each listed crate declares rust-version, and none promises a toolchain CI does not have."""
    stable = tomllib.loads((ROOT / "tools/toolchain_manifest.toml").read_text(encoding="utf-8"))[
        "rust"
    ]["stable"]
    plan = check.crates()
    packages = dict(plan)
    assert len(packages) >= 17
    assert "bridge/vendor/rayon-core/Cargo.toml" not in packages
    assert "crates/evo_substrate_core/Cargo.toml" in packages
    for path in ("engine/fuzz/Cargo.toml", "fuzz/Cargo.toml"):
        assert packages[path] == packages["engine/Cargo.toml"]
    for manifest, version in plan:
        assert version is not None, manifest
        assert _parts(version) <= _parts(stable), (manifest, version)


def test_the_check_refuses_a_missing_version_and_a_failed_build(tmp_path: Path) -> None:
    """Check a real crate with and without its declaration, lockfile and valid code.

    Parameters
    ----------
    tmp_path : Path
        Scratch repository for a dependency-free Rust library.
    """
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    assert check.main(["--list"], root=tmp_path) == 1
    package = tmp_path / "sample package"
    (package / "src").mkdir(parents=True)
    source = package / "src/lib.rs"
    valid = "pub fn size() -> usize { 4 }"
    source.write_text(valid, encoding="utf-8")
    manifest = package / "Cargo.toml"
    metadata = '[package]\nname = "sample"\nversion = "0.1.0"\nedition = "2021"\n'
    manifest.write_text(metadata, encoding="utf-8")
    subprocess.run(["git", "add", "sample package/Cargo.toml"], cwd=tmp_path, check=True)
    assert check.main([], root=tmp_path) == 1
    stable = tomllib.loads((ROOT / "tools/toolchain_manifest.toml").read_text(encoding="utf-8"))[
        "rust"
    ]["stable"]
    manifest.write_text(metadata + f'rust-version = "{stable}"\n', encoding="utf-8")
    assert check.crates(tmp_path) == [("sample package/Cargo.toml", stable)]
    assert check.main(["--list"], root=tmp_path) == 0
    assert check.main([], root=tmp_path) == 1
    assert not (package / "Cargo.lock").exists()
    subprocess.run(
        ["cargo", f"+{stable}", "generate-lockfile", "--offline"], cwd=package, check=True
    )
    source.write_text("pub fn size() -> usize { false }", encoding="utf-8")
    assert check.main([], root=tmp_path) == 1
    source.write_text(valid, encoding="utf-8")
    assert check.main([], root=tmp_path) == 0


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
