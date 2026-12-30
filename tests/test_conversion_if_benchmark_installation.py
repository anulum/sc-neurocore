# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — the dense IF comparison command of an installed package
"""Run the dense IF comparison command from a package outside the checkout.

A wheel carries the comparison scripts in ``conversion/benchmark_resources``; a
checkout keeps them in ``benchmarks``. The command and the digests of a report
look beside their own file, so both modules run here as unaltered copies in an
installation of their own. Coverage names a file by its path below the child's
folder, so the lines of a copy count for the module it was copied from.
"""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

import pytest

from sc_neurocore.conversion.if_benchmark_identity import source_digests
from tests.studio_linked_installation import (
    REPOSITORY,
    linked_installation,
    run_in_installation,
)

_COMMAND = """
import json
from sc_neurocore.conversion.if_benchmark_cli import main

try:
    answer = {"status": main(["--help"])}
except FileNotFoundError as refusal:
    answer = {"refusal": str(refusal)}
print(json.dumps(answer))
"""

_DIGESTS = """
import json
from sc_neurocore.conversion.if_benchmark_identity import source_digests

print(json.dumps(source_digests()))
"""


@pytest.fixture
def installation(tmp_path: Path) -> Path:
    """Lay out an installation that has no comparison scripts yet."""
    return linked_installation(
        tmp_path / "installed",
        real_files=["conversion/if_benchmark_cli.py", "conversion/if_benchmark_identity.py"],
    )


def _bring_the_scripts(installation: Path) -> None:
    """Add what the build puts beside the package: the scripts and the build declaration."""
    resources = installation / "sc_neurocore/conversion/benchmark_resources"
    resources.mkdir()
    scripts = sorted((REPOSITORY / "benchmarks").glob("*ann_to_snn_replay*.py"))
    for file in (*scripts, REPOSITORY / "pyproject.toml"):
        shutil.copy2(file, resources / file.name)


def test_the_command_runs_the_script_that_the_package_brought(installation: Path) -> None:
    """No checkout lies beside this package, so the script can only be its own."""
    _bring_the_scripts(installation)
    assert run_in_installation(installation, _COMMAND) == {"status": 0}


def test_the_command_refuses_a_package_without_the_script(installation: Path) -> None:
    """Neither the package nor a checkout around it holds the script."""
    assert run_in_installation(installation, _COMMAND) == {
        "refusal": "the complete dense IF comparison resource is absent"
    }


def test_source_digests_use_the_same_repository_paths_on_every_host() -> None:
    """Every key identifies the bytes of a repository file, with forward slashes throughout."""
    digests = source_digests()
    assert {
        "src/sc_neurocore/conversion/if_benchmark_identity.py",
        "src/sc_neurocore/accel/rust/safety/if_native/src/lib.rs",
        "src/sc_neurocore/accel/go/conversion/cshared/abi.h",
        "src/sc_neurocore/accel/mojo/kernels/ann_to_snn.mojo",
        "src/sc_neurocore/accel/julia/conversion/ann_to_snn.jl",
        "benchmarks/bench_ann_to_snn_replay.py",
        "pyproject.toml",
    } <= digests.keys()
    for name, digest in digests.items():
        path = (REPOSITORY / name).resolve()
        assert name == path.relative_to(REPOSITORY).as_posix()
        assert digest == hashlib.sha256(path.read_bytes()).hexdigest()


def test_an_installed_package_names_the_digests_of_its_checkout(installation: Path) -> None:
    """A report from the wheel and one from the checkout bind the same sources."""
    _bring_the_scripts(installation)
    digests = run_in_installation(installation, _DIGESTS)
    assert digests == source_digests()
    assert {"benchmarks/bench_ann_to_snn_replay.py", "pyproject.toml"} <= digests.keys()
