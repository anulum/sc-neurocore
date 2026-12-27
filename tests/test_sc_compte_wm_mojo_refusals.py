# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — what the Mojo working-memory network refuses, and what it computes at its bounds
"""Give the built Mojo network states, inputs and run bounds at and beyond its limits."""

from __future__ import annotations

import ctypes
import hashlib
import os

import numpy as np
import pytest

from sc_neurocore.accel.mojo.native_library import load_mojo_library
from sc_neurocore.accel.mojo.sc_compte_wm_network import (
    ABSENCE,
    LIBRARY_PATH,
    SOURCE_PATH,
    SCCompteWMMojoNetwork,
)
from sc_neurocore.network import (
    CounterPoissonDrive,
    SCCompteWMNetwork,
    SCCompteWMNetworkSpec,
    SCCompteWMStimulus,
)
from tests.sc_compte_wm_cases import (
    LONG_WINDOW_MS,
    REFUSED_RUNS,
    REFUSED_STATES,
    REFUSED_STEPS,
    no_events,
    with_fault,
)

if ABSENCE and os.environ.get("SC_NEUROCORE_REQUIRE_MOJO") != "1":
    pytest.skip(ABSENCE, allow_module_level=True)


@pytest.mark.parametrize(("field", "value", "refusal"), REFUSED_STATES)
def test_a_state_outside_the_envelope_is_refused(field: str, value: object, refusal: str) -> None:
    """The constructor checks the counter, shapes, voltages and gates of a given state."""
    state = with_fault(SCCompteWMMojoNetwork().state(), field, value)
    with pytest.raises(ValueError, match=refusal):
        SCCompteWMMojoNetwork(state=state)


@pytest.mark.parametrize(("arguments", "refusal"), REFUSED_STEPS)
def test_a_step_with_an_input_that_does_not_fit_moves_nothing(
    arguments: dict[str, object], refusal: str
) -> None:
    """Event counts and currents are checked before the kernel sees them."""
    network = SCCompteWMMojoNetwork()
    before = network.state().sha256()
    with pytest.raises(ValueError, match=refusal):
        network.step(**arguments)
    assert network.state().sha256() == before


def test_more_events_than_a_gate_holds_are_refused() -> None:
    """The Mojo lane bounds each count, because the kernel adds it to the gate."""
    events = no_events()
    events["external_exc_events"][5] = 1_000_001
    with pytest.raises(ValueError, match="^external_exc_events must contain bounded "):
        SCCompteWMMojoNetwork().step(**events)


@pytest.mark.parametrize(("duration", "window", "stimuli", "refusal"), REFUSED_RUNS)
def test_a_run_without_whole_steps_is_refused(
    duration: float, window: float | None, stimuli: tuple[SCCompteWMStimulus, ...], refusal: str
) -> None:
    """The run is refused before its first step."""
    network = SCCompteWMMojoNetwork()
    with pytest.raises(ValueError, match=refusal):
        network.run(duration, stimuli=stimuli, statistics_window_ms=window)
    assert network.state().step_index == 0


def test_a_long_window_of_whole_steps_is_accepted() -> None:
    """The rounding of the division does not make 699,098 steps a broken number."""
    receipt = SCCompteWMMojoNetwork().run(0.04, statistics_window_ms=LONG_WINDOW_MS)
    assert receipt.steps == 2
    assert [(window.start_ms, window.end_ms) for window in receipt.windows] == [(0.0, 0.04)]


def test_a_current_that_leaves_the_voltage_range_moves_nothing() -> None:
    """A strong negative current drives the cells below the lower bound; nothing is committed."""
    network = SCCompteWMMojoNetwork()
    before = network.state().sha256()
    with pytest.raises(ValueError, match="^Mojo atomic network step rejected .* status 4$"):
        network.step(np.full(2048, -1.0e9))
    assert network.state().sha256() == before


def test_a_cell_far_above_the_threshold_spikes_as_in_python() -> None:
    """A stimulus of 5 microamperes is one spike in every cell, whatever voltage it would reach."""
    stimulus = SCCompteWMStimulus(0.0, 0.02, 5.0e6, kind="global_current", center_deg=None)
    network, reference = SCCompteWMMojoNetwork(), SCCompteWMNetwork()
    receipt = network.run(0.02, stimuli=(stimulus,), statistics_window_ms=0.02)
    expected = reference.run(0.02, stimuli=(stimulus,), statistics_window_ms=0.02)
    assert receipt.excitatory_spikes == expected.excitatory_spikes == 2048
    assert receipt.spike_sha256 == expected.spike_sha256
    np.testing.assert_array_equal(network.state().v_exc_mv, np.full(2048, -60.0))
    np.testing.assert_array_equal(network.state().refractory_exc_ms, np.full(2048, 2.0))


def test_a_given_state_is_copied_and_reset_returns_to_the_start() -> None:
    """The network owns its state; a reset gives the rest at step 0 and keeps the specification."""
    fresh = SCCompteWMMojoNetwork().state()
    given = SCCompteWMMojoNetwork().state()
    given.step_index = 7
    given.v_exc_mv[:] = -55.0
    network = SCCompteWMMojoNetwork(SCCompteWMNetworkSpec(seed=9), state=given)
    given.v_exc_mv[:] = 0.0
    assert network.state().step_index == 7
    np.testing.assert_array_equal(network.state().v_exc_mv, np.full(2048, -55.0))
    network.reset()
    assert network.state().sha256() == fresh.sha256()
    np.testing.assert_array_equal(network.state().v_inh_mv, np.full(512, -70.0))
    assert network.spec.seed == 9


def test_the_provenance_is_the_digest_of_both_files() -> None:
    """The two digests are those of the kernel's source and of the library that was loaded."""
    provenance = SCCompteWMMojoNetwork().provenance
    assert provenance.source_sha256 == hashlib.sha256(SOURCE_PATH.read_bytes()).hexdigest()
    assert provenance.library_sha256 == hashlib.sha256(LIBRARY_PATH.read_bytes()).hexdigest()


def test_every_whole_rate_of_the_envelope_is_sampled() -> None:
    """The exported counter function serves each rate up to 32 events for a step, as Python does."""
    function = load_mojo_library(LIBRARY_PATH).sc_compte_wm_network_counter_poisson_c
    unsigned, number = ctypes.c_uint64, ctypes.c_double
    function.argtypes = [ctypes.c_int64, number, number, *[unsigned] * 3, ctypes.c_int64]
    function.restype = ctypes.c_int32
    events = np.zeros(256, dtype=np.uint64)
    refused = [
        rate
        for rate in range(1, 32_001)
        if function(1, float(rate), 1.0, 42, 0, 0, events.ctypes.data) != 0
    ]
    assert refused == []
    for rate in (12_765.0, 27_300.0, 32_000.0):
        assert function(256, rate, 1.0, 42, 0, 3, events.ctypes.data) == 0
        expected, _ = CounterPoissonDrive(256, rate, 1.0, 42, 0).sample(3)
        np.testing.assert_array_equal(events.astype(np.int64), expected)
