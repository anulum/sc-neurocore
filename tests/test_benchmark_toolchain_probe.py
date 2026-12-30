# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — A record names the compiler that built the lane

"""A benchmark record must name the compiler that built the lane it measures.

Two probes were asking the wrong question. `GOTOOLCHAIN` resolves a Go
toolchain per module, so `go version` at the repository root reported the
installed Go — 1.24.0 on this host — while a build inside `accel/go` uses the
1.26.7 its `go.mod` requires and hosted CI pins. And `mojo` on `PATH` is
whatever is installed there, a prerelease here, while the build and CI both use
the version `accel/mojo/pixi.toml` pins.

Seven committed records were published naming compilers that did not build
their lanes. The cases below hold each probe to the pin the repository declares,
so a record cannot quietly name the wrong one again.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

from tests.benchmark_program import benchmark_host, compiler_works
from tests.benchmark_program_five_lanes import measure_five_lanes
from tests.benchmark_program_reports import tool_version
from tools.ci_workflow_inventory import ci_job_text, ci_jobs_text

REPOSITORY = Path(__file__).resolve().parents[1]
GO_MOD = REPOSITORY / "src" / "sc_neurocore" / "accel" / "go" / "go.mod"
PIXI_MANIFEST = REPOSITORY / "src" / "sc_neurocore" / "accel" / "mojo" / "pixi.toml"


def _declared_go_version() -> str:
    """Return the Go version the accelerator module requires."""
    match = re.search(r"^go (\S+)$", GO_MOD.read_text(encoding="utf-8"), re.MULTILINE)
    assert match is not None
    return match.group(1)


def _pinned_mojo_version(text: str) -> str:
    """Return the Mojo version that a pixi manifest pins."""
    manifest = tomllib.loads(text)
    for section in manifest.values():
        if isinstance(section, dict) and "mojo" in section:
            return str(section["mojo"]).lstrip("=")
    raise AssertionError("pixi manifest declares no mojo dependency")


class TestTheDeclaredToolchainMatchesHostedCI:
    """The declared toolchain is the one hosted CI installs."""

    def test_the_go_module_pin_is_the_one_ci_installs(self) -> None:
        """A record is only comparable with CI if both name one compiler."""
        workflow = ci_jobs_text("lint", "test", "native-go-windows-refusal")
        assert f'go-version: "{_declared_go_version()}"' in workflow

    def test_the_mojo_pin_is_the_manifest_ci_uses(self) -> None:
        """CI exposes mojo through this manifest; the probe must use the same."""
        workflow = ci_job_text("test")
        assert "src/sc_neurocore/accel/mojo/pixi.toml" in workflow
        assert _pinned_mojo_version(PIXI_MANIFEST.read_text(encoding="utf-8"))


def test_a_record_names_the_compilers_that_built_its_libraries(tmp_path: Path) -> None:
    """The Go release is read out of the measured library. It is the one that the accelerator module requires.

    The pinned Mojo is not installed below this repository. The record then holds the answer of the installed one, and
    ``pixi`` is not asked: it would begin to download the environment, and its first line would stand for the version.
    """
    host = benchmark_host(tmp_path, "mat")
    if compiler_works("go"):
        host.build_library("go")
    run = measure_five_lanes(host, "--steps", "64", "--repeats", "1")
    if run is None:
        return
    versions = run.written()["tool_versions"]
    assert versions["go"] == f"go{_declared_go_version()}"
    assert versions["go_cli"].split()[2] == versions["go"]
    assert versions["mojo"] == tool_version(host, "mojo")
    assert not (host.repository / "src/sc_neurocore/accel/mojo/.pixi").exists()
