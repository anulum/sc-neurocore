# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Perfect Integrator backend parity contracts

"""Exercise every compiled Perfect Integrator lane against Python."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.accel import perfect_integrator as backends
from sc_neurocore.neurons.models.perfect_integrator import PerfectIntegratorNeuron
from tests.perfect_integrator_backends_support import (
    COMPILED_BACKENDS,
    GOLDENS,
    configured_neuron,
    run_backend,
)


def test_every_acceleration_backend_is_executable() -> None:
    """Expose all four real compiled lanes without a skipped parity surface."""
    PerfectIntegratorNeuron().simulate(1, backend="rust")
    assert backends.ensure_julia_loaded()
    assert backends.ensure_go_loaded()
    assert backends.ensure_mojo_loaded()


@pytest.mark.parametrize(("current", "expected_spikes"), GOLDENS)
@pytest.mark.parametrize("backend", COMPILED_BACKENDS)
def test_compiled_backends_match_python_golden(
    backend: str,
    current: float,
    expected_spikes: int,
) -> None:
    """Preserve the complete bit-exact trace and source-bound events."""
    reference_trace, reference_spikes, reference_state = run_backend("python", current=current)
    trace, spikes, state = run_backend(backend, current=current)
    assert reference_spikes == expected_spikes
    assert spikes == reference_spikes
    np.testing.assert_array_equal(trace, reference_trace)
    assert state == reference_state


@pytest.mark.parametrize("backend", ("julia", "go", "mojo"))
def test_full_parameter_contract_matches_python(backend: str) -> None:
    """Carry every maintained numeric field across each full-parameter ABI."""
    reference_trace, reference_spikes, reference_state = run_backend(
        "python", current=2.2, n_steps=300, factory=configured_neuron
    )
    trace, spikes, state = run_backend(backend, current=2.2, n_steps=300, factory=configured_neuron)
    assert spikes == reference_spikes == 75
    np.testing.assert_array_equal(trace, reference_trace)
    assert state == reference_state


@pytest.mark.parametrize("backend", COMPILED_BACKENDS)
def test_empty_run_preserves_state(backend: str) -> None:
    """Return an empty trace without discarding the initial voltage."""
    neuron = PerfectIntegratorNeuron() if backend == "rust" else configured_neuron()
    before = neuron.v
    trace, spikes = neuron.simulate(0, 2.0, backend=backend)
    assert trace.shape == (0,)
    assert spikes == 0
    assert neuron.v == before


def test_rust_accepts_complete_non_default_source_contract() -> None:
    """Carry every maintained numeric field and source selector through PyO3."""
    neuron = configured_neuron()
    expected = configured_neuron()
    trace, events = neuron.simulate_complete(20, 2.2, backend="rust")
    expected_trace, expected_events = expected.simulate_complete(20, 2.2, backend="python")
    np.testing.assert_array_equal(trace, expected_trace)
    np.testing.assert_array_equal(events, expected_events)
    assert neuron.v == expected.v


@pytest.mark.parametrize("backend", COMPILED_BACKENDS)
def test_source_exact_threshold_packet_is_preserved(backend: str) -> None:
    """Prove strict equality custody across every compiled complete packet."""
    neuron = PerfectIntegratorNeuron.naud_gerstner_2012()
    voltage, events = neuron.simulate_complete(6, 5.0, backend=backend)
    np.testing.assert_array_equal(voltage, [0.5, 1.0, 0.0, 0.5, 1.0, 0.0])
    np.testing.assert_array_equal(events, [0, 0, 1, 0, 0, 1])
