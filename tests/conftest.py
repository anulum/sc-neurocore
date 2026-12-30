# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Shared test configuration and fixtures for SC-NeuroCore

"""Shared test configuration and fixtures for SC-NeuroCore."""

import os
import shlex
import shutil
import subprocess
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from filelock import FileLock

from tests.native_lane_requirement import require_native_lane
from tests.reload_guard import restore_first_party_reloads

# Session-wide fixtures moved out of former star-imported support modules (F403 programme, C1-C6).
pytest_plugins = (
    "tests.fixtures.advanced_plasticity",
    "tests.fixtures.gotm_brain",
    "tests.process_end_watch",
)


_REPO_ROOT = Path(__file__).resolve().parents[1]
_CARGO_LIB_LOCK = _REPO_ROOT / "target" / ".cargo-lib-test.lock"
_CARGO_LIB_TEST_PREFIX = ("cargo", "test", "--no-default-features", "--jobs", "1")


def _run_cargo_lib_test(test_filter: str) -> subprocess.CompletedProcess[str]:
    """Run ``cargo test <test_filter> --lib`` serialised by a cross-process lock.

    pytest-xdist distributes the UltraScale+ and DCLS Rust contract tests across
    workers (CI uses ``--dist loadfile``), so without serialisation their
    ``cargo test`` subprocesses can run concurrently against the shared
    workspace ``target`` directory and race during a build. The selected
    contracts do not use the optional Z3 supervisor, while the separate v3
    Engine workflow tests the default-feature crate. Disabling default features
    here avoids rebuilding bundled Z3 inside the Python matrix, and one Cargo
    build job bounds compiler memory use without changing the tested contracts.

    Parameters
    ----------
    test_filter : str
        Substring passed to ``cargo test`` to select the library tests to run.

    Returns
    -------
    subprocess.CompletedProcess[str]
        The completed ``cargo`` process with captured text output.

    Raises
    ------
    AssertionError
        If ``cargo test`` exits with a non-zero status. The exception includes
        the complete captured standard output and standard error.
    """
    cargo = shutil.which("cargo")
    if cargo is None:
        pytest.skip("Cargo CLI is unavailable; skipping Rust library contract")

    _CARGO_LIB_LOCK.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(_CARGO_LIB_LOCK)):
        command = [cargo, *_CARGO_LIB_TEST_PREFIX[1:], test_filter, "--lib"]
        completed = subprocess.run(
            command,
            cwd=_REPO_ROOT / "engine",
            check=False,
            capture_output=True,
            text=True,
        )
    if completed.returncode != 0:
        raise AssertionError(
            f"{shlex.join(command)} exited with code {completed.returncode}\n"
            f"--- stdout ---\n{completed.stdout}\n"
            f"--- stderr ---\n{completed.stderr}"
        )
    return completed


@pytest.fixture
def cargo_lib_test() -> Callable[[str], subprocess.CompletedProcess[str]]:
    """Provide a lock-serialised ``cargo test <filter> --lib`` runner.

    Returns
    -------
    Callable[[str], subprocess.CompletedProcess[str]]
        Callable taking a ``cargo test`` filter substring and returning the
        completed process; raises ``AssertionError`` with complete Cargo output
        on failure.
    """
    return _run_cargo_lib_test


@pytest.fixture
def pixi_cli() -> str:
    """Resolve Pixi for tests that execute an optional Mojo toolchain."""
    executable = shutil.which("pixi")
    if executable is None:
        pytest.skip("Pixi CLI is unavailable; skipping Mojo toolchain contract")
    return executable


@pytest.fixture
def mojo_cli() -> str:
    """Resolve Mojo for tests that compile an optional native backend."""
    executable = shutil.which("mojo")
    if executable is None:
        pytest.skip("Mojo CLI is unavailable; skipping native backend build contract")
    return executable


@pytest.fixture(autouse=True)
def restore_repo_cwd() -> Iterator[None]:
    """Keep process-wide CWD changes from leaking across tests."""
    os.chdir(_REPO_ROOT)
    try:
        yield
    finally:
        os.chdir(_REPO_ROOT)


@pytest.fixture(autouse=True)
def seed_random() -> Iterator[None]:
    """Seed numpy RNG before every test for deterministic results."""
    np.random.seed(42)
    yield


@pytest.fixture(autouse=True)
def restore_first_party_module_identity() -> Iterator[None]:
    """Restore any first-party module reloaded during a test to its original identities.

    ``importlib.reload`` of an ``sc_neurocore`` module rebinds its classes to fresh objects; a
    test that forgets to restore them leaks those identities to whichever later test lands in
    the same worker, which passes under ``-n auto --dist loadfile`` but fails a serial run
    deterministically. This guard makes the whole reload-without-restore class a no-op — see
    :mod:`tests.reload_guard`.
    """
    with restore_first_party_reloads():
        yield


@pytest.fixture(autouse=True)
def require_built_native_lane(request: pytest.FixtureRequest) -> None:
    """Skip a backend parametrisation whose lane was never built in this checkout.

    A backend-parametrised test dispatches through the model's accelerator
    module, which every such suite imports as ``backends``. Where that module
    reports the lane unloadable, the lane was never built here and the case
    would fail with ``<lane> backend is unavailable`` — a statement about the
    toolchain wearing the shape of a defect in the model.

    The gate is deliberately narrow: it fires only for a string ``backend``
    parameter on a module that has a ``backends`` attribute, and only for the
    lanes :mod:`tests.native_lane_requirement` covers. Hosted CI sets the
    ``SC_NEUROCORE_REQUIRE_*`` switches, so a lane that fails to build there is
    a hard error rather than a skip.
    """
    callspec = getattr(request.node, "callspec", None)
    lane = callspec.params.get("backend") if callspec is not None else None
    accel = getattr(request.module, "backends", None)
    if isinstance(lane, str) and isinstance(accel, ModuleType):
        require_native_lane(accel, lane, subject=request.module.__name__)
