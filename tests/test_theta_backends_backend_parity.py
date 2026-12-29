# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Focused free-test suite (backend_parity) from former test_theta_backends.py

"""Parity of the theta neuron backends against Python."""

from __future__ import annotations

import numpy as np
import pytest
import subprocess
from sc_neurocore.accel import (
    theta as backends,
)
from sc_neurocore.neurons.models.theta import (
    ThetaNeuron,
)
from tests.theta_backends_support import (
    _assert_phase_parity,
    _COMPILED_BACKENDS,
    _configured,
    _GOLDENS,
    _REPOSITORY,
    _run,
)
from tools.host_limits import time_limit


def test_every_acceleration_backend_is_executable() -> None:
    """Expose all four real compiled lanes without a skipped parity surface."""
    ThetaNeuron().simulate(1, 0.0, backend="rust")
    assert backends.ensure_julia_loaded()
    assert backends.ensure_go_loaded()
    assert backends.ensure_mojo_loaded()


@pytest.mark.parametrize("backend", _COMPILED_BACKENDS)
def test_public_accelerator_trace_matches_default_neuron(backend: str) -> None:
    """Direct native trace entrypoints preserve the default neuron's phase."""
    neuron = ThetaNeuron()
    expected, expected_spikes = neuron.simulate(120, 0.5, backend="python")
    if backend == "rust":
        trace, spikes, final = backends.simulate_rust(120, 0.5)
    elif backend == "julia":
        assert backends.ensure_julia_loaded()
        trace, spikes, final = backends.simulate_julia(0.0, 0.01, 120, 0.5)
    elif backend == "go":
        assert backends.ensure_go_loaded()
        trace, spikes, final = backends.simulate_go(0.0, 0.01, 120, 0.5)
    else:
        assert backends.ensure_mojo_loaded()
        trace, spikes, final = backends.simulate_mojo(0.0, 0.01, 120, 0.5)
    _assert_phase_parity(trace, expected)
    assert spikes == expected_spikes
    _assert_phase_parity(final, neuron.theta)


@pytest.mark.parametrize(("current", "expected_spikes"), _GOLDENS)
@pytest.mark.parametrize("backend", _COMPILED_BACKENDS)
def test_compiled_backends_match_python_golden(
    backend: str,
    current: float,
    expected_spikes: int,
) -> None:
    """Preserve exact events and a tight circular cross-libm phase envelope."""
    reference_trace, reference_spikes, reference_state = _run("python", current=current)
    trace, spikes, state = _run(backend, current=current)
    assert reference_spikes == expected_spikes
    assert spikes == reference_spikes
    _assert_phase_parity(trace, reference_trace)
    _assert_phase_parity(state, reference_state)


def test_rust_safety_executable_matches_python_trace() -> None:
    """Run the actual accel/rust/safety Theta module against the Python trace."""
    command = [
        "cargo",
        "run",
        "--quiet",
        "--release",
        "--manifest-path",
        "src/sc_neurocore/accel/rust/Cargo.toml",
        "--example",
        "theta_trace",
        "--",
        "0.0",
        "0.01",
        "400",
        "0.5",
    ]
    completed = subprocess.run(
        command,
        cwd=_REPOSITORY,
        capture_output=True,
        text=True,
        timeout=time_limit(1800),
        check=True,
    )
    rows = [
        line.split() for line in completed.stdout.splitlines() if line.startswith("THETA_TRACE ")
    ]
    assert len(rows) == 400
    rust_events = [int(row[1]) for row in rows]
    rust_trace = np.asarray([float(row[2]) for row in rows], dtype=np.float64)
    python_trace, python_spikes, _ = _run("python", current=0.5, n_steps=400)
    assert sum(rust_events) == python_spikes
    _assert_phase_parity(rust_trace, python_trace)


@pytest.mark.parametrize("backend", _COMPILED_BACKENDS)
def test_full_parameter_contract_matches_python(backend: str) -> None:
    """Carry phase and timestep across every full-parameter native ABI."""
    reference_trace, reference_spikes, reference_state = _run(
        "python", current=2.2, n_steps=400, factory=_configured
    )
    trace, spikes, state = _run(backend, current=2.2, n_steps=400, factory=_configured)
    assert reference_spikes > 0
    assert spikes == reference_spikes
    _assert_phase_parity(trace, reference_trace)
    _assert_phase_parity(state, reference_state)


@pytest.mark.parametrize("backend", _COMPILED_BACKENDS)
def test_empty_run_preserves_state(backend: str) -> None:
    """Return an empty trace without discarding the initial phase."""
    neuron = _configured()
    before = neuron.theta
    trace, spikes = neuron.simulate(0, 2.0, backend=backend)
    assert trace.shape == (0,)
    assert spikes == 0
    assert neuron.theta == before


@pytest.mark.parametrize("backend", _COMPILED_BACKENDS)
def test_complete_packets_preserve_aligned_event_vectors(backend: str) -> None:
    """Match every event sample, phase sample, and final phase."""
    reference = _configured()
    candidate = _configured()
    expected_phase, expected_events = reference.simulate_complete(400, 2.2, "python")
    phase, events = candidate.simulate_complete(400, 2.2, backend)
    _assert_phase_parity(phase, expected_phase)
    np.testing.assert_array_equal(events, expected_events)
    _assert_phase_parity(candidate.theta, reference.theta)
