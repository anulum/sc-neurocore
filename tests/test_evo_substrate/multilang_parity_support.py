# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Evolution runner parity fixtures and schema assertions

"""Shared fixtures for cross-language evolution-runner parity tests."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Protocol, cast

import pytest

from sc_neurocore.accel.mojo.isa_baseline import pin_isa
from tests.engine_requirement import require_engine
from tests.julia_requirement import require_julia_executable
from tools.host_limits import time_limit

JsonObject = dict[str, Any]
RunEvolution = Callable[[str], JsonObject]


class EvoRunner(Protocol):
    """Typed boundary for the optional PyO3 evolution runner."""

    def py_evolve_run(self, config_json: str) -> str:
        """Run one evolution configuration and return JSON."""
        ...


def rust_runner() -> EvoRunner:
    """Load the optional Rust runner through its import boundary."""
    module = require_engine("sc_neurocore.evo_substrate.evo_substrate_core")
    return cast(EvoRunner, module)


REPO_ROOT = Path(__file__).resolve().parents[2]

INDUSTRIAL = REPO_ROOT / "tests/fixtures/evo_substrate/industrial.json"


@pytest.fixture(scope="module")
def cfg_json() -> str:
    """Return the fixed-seed evolution configuration as JSON."""
    return INDUSTRIAL.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def rust_output(cfg_json: str) -> JsonObject:
    """Run the Rust evolution backend for the shared configuration."""
    runner = rust_runner()
    return cast(JsonObject, json.loads(runner.py_evolve_run(cfg_json)))


@pytest.fixture(scope="module")
def rust_runner_backend() -> EvoRunner:
    """Load the Rust evolution runner or skip when its extension is absent."""
    return rust_runner()


def _run_subprocess(cmd: list[str], cfg_json: str, cwd: str | None = None) -> JsonObject:
    """Give a runner the configuration on its standard input and return the JSON that it prints."""
    proc = subprocess.run(
        cmd,
        input=cfg_json,
        capture_output=True,
        text=True,
        cwd=cwd,
        timeout=time_limit(600),
    )
    try:
        proc.check_returncode()
    except subprocess.CalledProcessError as error:
        error.add_note(proc.stderr[:500])
        raise
    return cast(JsonObject, json.loads(proc.stdout))


@pytest.fixture(params=["rust", "julia", "go", "mojo"])
def evolve(request: pytest.FixtureRequest) -> RunEvolution:
    """Invoke the selected compiled extension or command in a bounded child process."""
    return cast(RunEvolution, request.getfixturevalue(f"run_{request.param}"))


@pytest.fixture(scope="session")
def run_rust() -> RunEvolution:
    """Keep a stalled native run inside the same timeout as the other processes."""
    rust_runner()
    child = (
        "import sys\n"
        "from sc_neurocore.evo_substrate.evo_substrate_core import py_evolve_run\n"
        "print(py_evolve_run(sys.stdin.read()))\n"
    )
    return partial(_run_subprocess, [sys.executable, "-c", child])


@pytest.fixture(scope="session")
def run_julia() -> RunEvolution:
    """Use the repository's Julia project without loading user startup files."""
    julia = require_julia_executable()
    script = REPO_ROOT / "src/sc_neurocore/accel/julia/evo_substrate/evo_runner.jl"
    return partial(
        _run_subprocess, [julia, "--startup-file=no", f"--project={script.parent}", str(script)]
    )


@pytest.fixture(scope="session")
def run_go(tmp_path_factory: pytest.TempPathFactory) -> RunEvolution:
    """Build the Go command once per worker from the current checkout."""
    go = shutil.which("go")
    if go is None:
        if os.environ.get("SC_NEUROCORE_REQUIRE_GO") == "1":
            pytest.fail("The Go evolution runner requires go on PATH")
        pytest.skip("Go toolchain is absent")
    go_dir = REPO_ROOT / "src/sc_neurocore/accel/go/evo_substrate"
    binary = tmp_path_factory.mktemp("go_evolution") / "evo_substrate_bench"
    subprocess.run(
        [go, "build", "-o", str(binary), "."],
        cwd=go_dir,
        check=True,
        timeout=time_limit(120),
    )
    return partial(_run_subprocess, [str(binary), "--runner"])


@pytest.fixture(scope="session")
def run_mojo(tmp_path_factory: pytest.TempPathFactory) -> RunEvolution:
    """Build once with the locked toolchain and start a new process for each input."""
    mojo_dir = REPO_ROOT / "src/sc_neurocore/accel/mojo"
    pixi = shutil.which("pixi")
    if pixi is None:
        if os.environ.get("SC_NEUROCORE_REQUIRE_MOJO") == "1":
            pytest.fail("The Mojo evolution runner requires pixi on PATH")
        pytest.skip("Pixi toolchain is absent")
    binary = tmp_path_factory.mktemp("mojo_evolution") / "evo_runner"
    command = [pixi, "run", "--locked"]
    compiler = "mojo"
    if os.environ.get("SC_NEUROCORE_MOJO_QEMU") == "1":
        # The emulator needs an executable path. Pixi supplies the same locked
        # compiler and runtime on hosts without the target instruction set.
        compiler = str(mojo_dir / ".pixi/envs/default/bin/mojo")
        command.extend(["qemu-x86_64-static", "-cpu", "max"])
    subprocess.run(
        pin_isa([*command, compiler, "build", "-o", str(binary), "kernels/evo_runner.mojo"]),
        cwd=mojo_dir,
        check=True,
        timeout=time_limit(900),
    )
    return partial(_run_subprocess, [*command, str(binary)], cwd=str(mojo_dir))


@pytest.fixture(scope="module")
def julia_output(cfg_json: str, run_julia: RunEvolution) -> JsonObject:
    """Run the shared configuration through Julia."""
    return run_julia(cfg_json)


@pytest.fixture(scope="module")
def go_output(cfg_json: str, run_go: RunEvolution) -> JsonObject:
    """Run the shared configuration through Go."""
    return run_go(cfg_json)


@pytest.fixture(scope="module")
def mojo_output(cfg_json: str, run_mojo: RunEvolution) -> JsonObject:
    """Run the shared configuration through Mojo."""
    return run_mojo(cfg_json)
