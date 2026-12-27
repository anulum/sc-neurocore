# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — real Poisson backend loading contracts

"""Build and resolve every maintained seeded Poisson execution surface."""

from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path

import numpy as np

from sc_neurocore.accel import poisson as backends
from sc_neurocore.accel.mojo.isa_baseline import pin_isa
from tools.host_limits import time_limit

_REPOSITORY = Path(__file__).resolve().parents[1]


def _contract() -> tuple[float, float, int, int, float]:
    return (250.0, 1.0, 0xACE1, 1, -1.0)


def test_rust_engine_package_reexports_the_seeded_batch() -> None:
    """Reach the production PyO3 batch through the installed package boundary."""
    import sc_neurocore_engine

    events, final_rng = sc_neurocore_engine.py_poisson_simulate(*_contract())
    assert np.asarray(events).tolist() == [1]
    assert 1 <= final_rng <= 0xFFFF


def test_rust_stateful_reset_replays_the_rng_state() -> None:
    """The same-name PyO3 class exposes and restores its explicit seed."""
    import sc_neurocore_engine

    neuron = sc_neurocore_engine.PoissonNeuron(rate_hz=250.0, dt_ms=1.0, seed=42)
    first = [neuron.step() for _ in range(100)]
    neuron.reset()
    state = neuron.get_state()
    assert state["rate_hz"] == 250.0
    assert state["dt_ms"] == 1.0
    assert state["rng_state"] == state["initial_seed"] == 42
    assert [neuron.step() for _ in range(100)] == first


def test_julia_loader_executes_the_committed_module() -> None:
    """Load Julia source and execute the complete rate/RNG batch."""
    assert backends.ensure_julia_loaded()
    events, final_rng = backends.simulate_julia(*_contract())
    assert events.tolist() == [1]
    assert 1 <= final_rng <= 0xFFFF


def test_go_c_shared_build_reproduces_the_committed_header(tmp_path: Path) -> None:
    """Build the cgo package and keep its public C ABI reproducible."""
    source = _REPOSITORY / "src/sc_neurocore/accel/go/neurons/poisson"
    output = tmp_path / "libpoisson.so"
    subprocess.run(
        ["go", "build", "-buildmode=c-shared", "-o", str(output), "."],
        cwd=source,
        check=True,
        capture_output=True,
        text=True,
        timeout=time_limit(120),
    )
    library = ctypes.CDLL(str(output))
    assert library.poisson_simulate_c is not None
    assert output.with_suffix(".h").read_bytes() == (source / "libpoisson.h").read_bytes()


def test_mojo_shared_build_exports_the_real_batch_symbol(tmp_path: Path, mojo_cli: str) -> None:
    """Compile the maintained Mojo source and resolve its exported C ABI."""
    source = _REPOSITORY / "src/sc_neurocore/accel/mojo/kernels/poisson.mojo"
    output = tmp_path / "libpoisson.so"
    subprocess.run(
        pin_isa([mojo_cli, "build", "--emit", "shared-lib", "-o", str(output), str(source)]),
        check=True,
        capture_output=True,
        text=True,
        timeout=time_limit(120),
    )
    library = ctypes.CDLL(str(output))
    assert library.poisson_simulate_c is not None


def test_staged_go_and_mojo_artifacts_reload_through_dispatcher() -> None:
    """Resolve actual staged libraries through the production loaders."""
    assert backends.ensure_go_loaded()
    assert backends.ensure_mojo_loaded()
    for simulate in (backends.simulate_go, backends.simulate_mojo):
        events, final_rng = simulate(*_contract())
        assert events.tolist() == [1]
        assert 1 <= final_rng <= 0xFFFF
