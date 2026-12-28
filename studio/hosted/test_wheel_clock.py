# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Installed Studio clocks without a native bridge

"""Build an actual wheel and run the Linux Python-only acceptance cases outside the checkout."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import sysconfig
from zipfile import ZipFile

from tests import test_studio_distribution as builds
from tools.host_limits import time_limit

distribution_source = builds.distribution_source


def test_installed_model_clocks(distribution_source: Path, tmp_path: Path) -> None:
    """Verify the shipped sources before combining any installed coverage with the checkout."""
    result = builds.build_distribution(distribution_source, "build_wheel", tmp_path / "wheel")
    assert result.returncode == 0, result.stdout + result.stderr
    (wheel,) = (tmp_path / "wheel").glob("*.whl")
    installed = tmp_path / "installed"
    with ZipFile(wheel) as archive:
        archive.extractall(installed)

    dependencies = tmp_path / "dependencies"
    dependencies.mkdir()
    for entry in Path(sysconfig.get_path("purelib")).iterdir():
        if entry.name.startswith("sc_neurocore") or entry.suffix == ".pth":
            continue
        (dependencies / entry.name).symlink_to(entry)
    modules = (
        "model_catalogue.py",
        "model_simulate.py",
        "experiment_spec.py",
        "model_run_contract.py",
        "model_capabilities.py",
        "state_layout.py",
        "replay_notebook.py",
    )
    checkout = Path(__file__).resolve().parents[2] / "src"
    for module in modules:
        relative = Path("sc_neurocore/studio") / module
        assert (installed / relative).read_bytes() == (checkout / relative).read_bytes()

    # Do not process editable-install path files or inherit the checkout's import path.
    runner = [
        sys.executable,
        "-I",
        "-S",
        "-c",
        "import runpy, sys; sys.path[:0] = sys.argv[1:3]; del sys.argv[1:3]; "
        "runpy.run_module('coverage', run_name='__main__', alter_sys=True)",
        str(installed),
        str(dependencies),
        "run",
        "--rcfile=/dev/null",
        "--parallel-mode",
    ]
    cases = [
        "-m",
        "pytest",
        "--noconftest",
        "-o",
        "addopts=",
        "-p",
        "no:cacheprovider",
        "-q",
        "--tb=short",
        str(Path(__file__).with_name("wheel_clock_cases.py").resolve()),
    ]
    counters = Path(os.environ.get("STUDIO_CLOCK_COVERAGE_DIR", tmp_path))
    contract = installed / "sc_neurocore/studio/model_run_contract.py"
    # Branch counters cannot be merged with the statement-only distribution job.
    # Run the resource mutations in a fresh interpreter each time. Collecting
    # source tests here can preload classes whose files are removed by the cases.
    for destination, options in (
        (counters, ["--include=" + ",".join(str(contract.parent / name) for name in modules)]),
        (counters / "branches", ["--branch", f"--include={contract}"]),
    ):
        destination.mkdir(exist_ok=True)
        outcome = subprocess.run(
            [*runner, *options, *cases],
            cwd=tmp_path,
            timeout=time_limit(600),
            check=False,
            capture_output=True,
            text=True,
            env={
                **os.environ,
                "STUDIO_TEST_EXTRACTED_WHEEL": str(installed.resolve()),
                "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
                "COVERAGE_FILE": str(destination / ".coverage"),
            },
        )
        assert outcome.returncode == 0, outcome.stdout + outcome.stderr
        assert (
            contract.read_bytes()
            == (checkout / "sc_neurocore/studio/model_run_contract.py").read_bytes()
        )
