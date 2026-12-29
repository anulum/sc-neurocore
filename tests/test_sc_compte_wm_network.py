# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — executable 2,560-cell SC Compte network tests

"""Focused full-population dynamics, parity, protocol, and receipt tests."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from sc_neurocore.network import (
    SCCompteWMNetwork,
    SCCompteWMNetworkSpec,
    SCCompteWMStimulus,
)
from sc_neurocore.neurons.models.compte_wm import CompteWMNeuron
from tests.sc_compte_wm_cases import (
    LONG_WINDOW_MS,
    REFUSED_RUNS,
    REFUSED_STATES,
    REFUSED_STEPS,
    with_fault,
)


def _zero_events() -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Return one zero for each excitatory and each inhibitory cell."""
    return np.zeros(2048, dtype=np.int64), np.zeros(512, dtype=np.int64)


def test_network_enrols_every_cell_and_returns_defensive_state() -> None:
    """The state holds 2,048 and 512 cells; a change of the returned copy stays outside."""
    network = SCCompteWMNetwork()
    state = network.state()
    assert state.v_exc_mv.shape == (2048,)
    assert state.v_inh_mv.shape == (512,)
    assert state.recurrent_nmda.shape == (2048,)
    assert state.recurrent_gabaa.shape == (512,)
    state.v_exc_mv[0] = 0.0
    assert network.state().v_exc_mv[0] == -70.0
    assert network.spec.allow_recurrent_autapses is False


def test_isolated_excitatory_external_impulse_matches_preserved_cell_model() -> None:
    """One external event moves one cell as it moves the single-cell model."""
    network = SCCompteWMNetwork()
    exc_events, inh_events = _zero_events()
    exc_events[17] = 1
    receipt = network.step(
        external_exc_events=exc_events,
        external_inh_events=inh_events,
    )
    original = CompteWMNeuron()
    assert original.step(external_spike=True) == 0
    state = network.state()
    assert state.v_exc_mv[17] == pytest.approx(original.v, rel=0.0, abs=2e-14)
    assert state.external_ampa_exc[17] == pytest.approx(original.s_ampa, abs=2e-14)
    assert receipt.excitatory_input.total_events == 1
    assert not np.any(receipt.excitatory_spikes)


def test_fft_ring_coupling_matches_independent_dense_target_oracle() -> None:
    """The recurrent excitation of one cell is that of a dense sum over all sources."""
    spec = SCCompteWMNetworkSpec()
    seed_network = SCCompteWMNetwork(spec)
    state = seed_network.state()
    source = np.zeros(2048, dtype=np.float64)
    source[[0, 37, 1024, 1901]] = [0.2, 0.4, 0.1, 0.3]
    state.recurrent_nmda[:] = source
    state.v_exc_mv[:] = -60.0
    network = SCCompteWMNetwork(spec, state=state)
    exc_events, inh_events = _zero_events()
    network.step(external_exc_events=exc_events, external_inh_events=inh_events)

    dt = spec.dt_ms
    target = 113
    kernel = spec.connectivity_footprint("ee", 0.0, spec.preferred_angles_deg("excitatory"))
    indices = (target - np.arange(2048)) % 2048
    aggregate_0 = float(np.dot(kernel[indices], source) - kernel[0] * source[target])
    source_mid = source * (1.0 - 0.5 * dt / spec.tau_nmda_ms)
    aggregate_mid = float(np.dot(kernel[indices], source_mid) - kernel[0] * source_mid[target])
    v0 = -60.0
    g_l = spec.excitatory.leak_conductance_ns / 1000.0
    g_nmda = spec.recurrent_conductance_ns("ee") / 1000.0

    def dv(voltage: float, aggregate: float) -> float:
        """Return the slope of the target cell in mV per ms."""
        block = 1.0 / (1.0 + spec.magnesium_mm / 3.57 * math.exp(-0.062 * voltage))
        return (
            -g_l * (voltage - spec.excitatory.leak_reversal_mv)
            - g_nmda * aggregate * block * voltage
        ) / spec.excitatory.capacitance_nf

    midpoint_v = v0 + 0.5 * dt * dv(v0, aggregate_0)
    expected = v0 + dt * dv(midpoint_v, aggregate_mid)
    assert network.state().v_exc_mv[target] == pytest.approx(expected, rel=0.0, abs=2e-13)


def test_counter_driven_runs_are_repeatable_and_seed_separated() -> None:
    """The same seed gives the same receipt, and another seed gives another one."""
    first = SCCompteWMNetwork().run(0.1, statistics_window_ms=0.1)
    second = SCCompteWMNetwork().run(0.1, statistics_window_ms=0.1)
    third = SCCompteWMNetwork(SCCompteWMNetworkSpec(seed=43)).run(0.1, statistics_window_ms=0.1)
    assert first == second
    assert first.input_sha256 != third.input_sha256
    assert first.final_state_sha256 != third.final_state_sha256


def test_global_protocol_current_spikes_and_refractory_clamps_full_population() -> None:
    """A strong current gives one spike in every excitatory cell and holds it at the reset."""
    network = SCCompteWMNetwork()
    stimulus = SCCompteWMStimulus(
        start_ms=0.0,
        duration_ms=0.02,
        current_pa=600_000.0,
        kind="global_current",
        center_deg=None,
    )
    receipt = network.run(0.02, stimuli=(stimulus,), statistics_window_ms=0.02)
    assert receipt.excitatory_spikes == 2048
    assert receipt.windows[0].statistics is not None
    state = network.state()
    assert np.all(state.v_exc_mv == network.spec.excitatory.reset_mv)
    assert np.all(state.refractory_exc_ms == network.spec.excitatory.refractory_ms)
    exc_events, inh_events = _zero_events()
    network.step(external_exc_events=exc_events, external_inh_events=inh_events)
    assert np.all(network.state().v_exc_mv == network.spec.excitatory.reset_mv)


def test_step_validation_is_atomic_and_requires_complete_event_override() -> None:
    """Half of the events, or a current that is not finite, leaves the state as it was."""
    network = SCCompteWMNetwork()
    before = network.state().sha256()
    with pytest.raises(ValueError, match="supplied together"):
        network.step(external_exc_events=np.zeros(2048, dtype=np.int64))
    assert network.state().sha256() == before
    current = np.zeros(2048, dtype=np.float64)
    current[4] = np.nan
    with pytest.raises(ValueError, match="finite"):
        network.step(current)
    assert network.state().sha256() == before


def test_protocol_epochs_fail_closed_outside_run() -> None:
    """A stimulus that ends after the run is refused."""
    stimulus = SCCompteWMStimulus(0.08, 0.04, 200.0, center_deg=90.0)
    with pytest.raises(ValueError, match="within"):
        SCCompteWMNetwork().run(0.1, stimuli=(stimulus,), statistics_window_ms=0.1)


@pytest.mark.parametrize(("field", "value", "refusal"), REFUSED_STATES)
def test_a_state_outside_the_envelope_is_refused(field: str, value: object, refusal: str) -> None:
    """The constructor checks the counter, shapes, voltages and gates of a given state."""
    state = with_fault(SCCompteWMNetwork().state(), field, value)
    with pytest.raises(ValueError, match=refusal):
        SCCompteWMNetwork(state=state)


@pytest.mark.parametrize(("arguments", "refusal"), REFUSED_STEPS)
def test_a_step_with_an_input_that_does_not_fit_moves_nothing(
    arguments: dict[str, Any], refusal: str
) -> None:
    """Event counts and currents are checked before the state changes."""
    network = SCCompteWMNetwork()
    before = network.state().sha256()
    with pytest.raises(ValueError, match=refusal):
        network.step(**arguments)
    assert network.state().sha256() == before


@pytest.mark.parametrize(("duration", "window", "stimuli", "refusal"), REFUSED_RUNS)
def test_a_run_without_whole_steps_is_refused(
    duration: float, window: float | None, stimuli: tuple[SCCompteWMStimulus, ...], refusal: str
) -> None:
    """The run is refused before its first step."""
    network = SCCompteWMNetwork()
    before = network.state().sha256()
    with pytest.raises(ValueError, match=refusal):
        network.run(duration, stimuli=stimuli, statistics_window_ms=window)
    assert network.state().step_index == 0
    assert network.state().sha256() == before


def test_a_long_window_of_whole_steps_is_accepted() -> None:
    """The rounding of the division does not make 699,098 steps a broken number."""
    receipt = SCCompteWMNetwork().run(0.04, statistics_window_ms=LONG_WINDOW_MS)
    assert receipt.steps == 2
    assert [(window.start_ms, window.end_ms) for window in receipt.windows] == [(0.0, 0.04)]


@pytest.mark.parametrize("name", ["start_ms", "duration_ms", "current_pa"])
def test_text_is_not_accepted_as_a_stimulus_number(name: str) -> None:
    """A number copied as text from a form must be parsed before building a stimulus."""
    fields: dict[str, Any] = {"start_ms": 0.0, "duration_ms": 0.02, "current_pa": 1.0}
    fields[name] = "1.0"
    with pytest.raises(TypeError, match=rf"^{name} must be a number$"):
        SCCompteWMStimulus(**fields)


@pytest.mark.parametrize(
    ("arguments", "refusal"),
    [
        ({"start_ms": -0.02}, "^start_ms must be finite and non-negative"),
        ({"duration_ms": 0.0}, "^duration_ms must be finite and non-negative, with positive dur"),
        ({"current_pa": math.inf}, "^current_pa must be finite and non-negative"),
        ({"current_pa": 9.1e9}, r"^current_pa must not exceed 9e\+09 pA$"),
        ({"kind": "other"}, "^kind must be 'localized_cue' or 'global_current'$"),
        ({"center_deg": None}, "^localized cues require a finite center_deg$"),
        ({"center_deg": math.nan}, "^localized cues require a finite center_deg$"),
        ({"kind": "global_current"}, "^global currents require center_deg=None$"),
    ],
)
def test_a_stimulus_that_states_no_epoch_is_refused(
    arguments: dict[str, Any], refusal: str
) -> None:
    """An epoch has a start, a length and a current, and only a localised cue has a centre."""
    with pytest.raises(ValueError, match=refusal):
        SCCompteWMStimulus(**{"start_ms": 0.0, "duration_ms": 0.02, "current_pa": 1.0, **arguments})


def test_the_input_digest_tells_every_accepted_current_apart() -> None:
    """The strongest currents of both directions and their neighbours have digests of their own."""
    digests = set()
    for current in (9.0e9, 8.9e9, 0.0, 1.0e-9, -8.9e9, -9.0e9):
        state = SCCompteWMNetwork().state()
        state.refractory_exc_ms[5] = 2.0
        network = SCCompteWMNetwork(state=state)
        receipt = network.step(np.where(np.arange(2048) == 5, current, 0.0))
        digests.add(receipt.input_sha256)
    assert len(digests) == 6


def test_reset_returns_to_the_start_from_a_given_state() -> None:
    """A network that began at step 7 has the initial state of a new network after a reset."""
    state = SCCompteWMNetwork().state()
    state.step_index = 7
    state.v_exc_mv[:] = -55.0
    network = SCCompteWMNetwork(state=state)
    assert network.state().step_index == 7
    network.reset()
    assert network.state().sha256() == SCCompteWMNetwork().state().sha256()
    assert network.state().step_index == 0


def test_a_localised_cue_drives_the_cells_around_its_centre() -> None:
    """Without events each cell integrates leak and cue, and those above the threshold spike."""
    peak_pa, centre = 1_000_000.0, 512
    spec = SCCompteWMNetworkSpec(external_rate_hz=1.0e-12)
    network = SCCompteWMNetwork(spec)
    cue = SCCompteWMStimulus(0.0, 0.02, peak_pa, center_deg=90.0)
    receipt = network.run(0.02, stimuli=(cue,), statistics_window_ms=0.02)
    expected = []
    for cell in range(2048):
        distance = abs(cell - centre) * 360.0 / 2048
        current_na = 500.0 * (1.0 + math.cos(math.pi * distance / 18.0)) if distance < 18.0 else 0.0
        rise = current_na / 0.5
        rise_at_midpoint = (current_na - 0.025 * 0.01 * rise) / 0.5
        expected.append(-70.0 + 0.02 * rise_at_midpoint >= -50.0)
    assert 0 < sum(expected) < 2048
    np.testing.assert_array_equal(network.state().refractory_exc_ms == 2.0, expected)
    assert receipt.excitatory_spikes == sum(expected)
    assert receipt.windows[0].statistics is not None
    assert receipt.windows[0].statistics.bump_angle_deg == pytest.approx(90.0, abs=1e-9)


@pytest.mark.parametrize("structured", [False, True])
def test_inhibitory_cells_take_the_selected_excitatory_projection(structured: bool) -> None:
    """One step with open NMDA gates gives the voltage of a dense sum over the footprint."""
    spec = SCCompteWMNetworkSpec(structured_ei=structured)
    state = SCCompteWMNetwork(spec).state()
    source = np.zeros(2048, dtype=np.float64)
    source[[0, 37, 1024, 1901]] = [0.2, 0.4, 0.1, 0.3]
    state.recurrent_nmda[:] = source
    state.v_inh_mv[:] = -60.0
    network = SCCompteWMNetwork(spec, state=state)
    exc_events, inh_events = _zero_events()
    network.step(external_exc_events=exc_events, external_inh_events=inh_events)

    distance = (np.arange(2048) * 360.0 / 2048 + 180.0) % 360.0 - 180.0
    gaussian = np.exp(-0.5 * (distance / 18.0) ** 2)
    base = (1.0 - 1.25 * gaussian.mean()) / (1.0 - gaussian.mean())
    footprint = base + (1.25 - base) * gaussian if structured else np.ones(2048)

    def slope(voltage: float, gates: float) -> float:
        """Return the slope of one inhibitory cell in mV per ms."""
        block = 1.0 / (1.0 + math.exp(-0.062 * voltage) / 3.57)
        return (-0.020 * (voltage + 70.0) - 0.292e-3 * gates * block * voltage) / 0.2

    for target in (0, 9, 256, 475):
        gates = float(np.dot(footprint[(4 * target - np.arange(2048)) % 2048], source))
        midpoint = -60.0 + 0.01 * slope(-60.0, gates)
        expected = -60.0 + 0.02 * slope(midpoint, gates * (1.0 - 0.01 / 100.0))
        assert network.state().v_inh_mv[target] == pytest.approx(expected, rel=0.0, abs=2e-13)


@pytest.mark.parametrize("autapses", [False, True])
def test_a_cell_takes_its_own_gate_only_where_autapses_are_allowed(autapses: bool) -> None:
    """One step gives the voltages of dense sums that include or leave out the cell itself."""
    spec = SCCompteWMNetworkSpec(allow_recurrent_autapses=autapses)
    state = SCCompteWMNetwork(spec).state()
    state.v_exc_mv[:] = -60.0
    state.v_inh_mv[:] = -60.0
    state.recurrent_nmda[[5, 700]] = [0.9, 0.4]
    state.recurrent_gabaa[[3, 200]] = [0.7, 0.2]
    network = SCCompteWMNetwork(spec, state=state)
    exc_events, inh_events = _zero_events()
    network.step(external_exc_events=exc_events, external_inh_events=inh_events)

    footprint = spec.connectivity_footprint("ee", 0.0, spec.preferred_angles_deg("excitatory"))
    own = 0.9 * footprint[0] if autapses else 0.0
    from_excitatory = own + 0.4 * footprint[695]
    from_inhibitory = 0.7 + 0.2 if autapses else 0.2

    def after_one_step(capacitance: float, leak: float, nmda: float, gabaa: float) -> float:
        """Integrate one cell from -60 mV by the midpoint rule while its gates decay."""

        def slope(voltage: float, elapsed_ms: float) -> float:
            """Return the slope in mV per ms with the gates of that time."""
            open_nmda = nmda * (1.0 - elapsed_ms / 100.0)
            open_gabaa = gabaa * (1.0 - elapsed_ms / 10.0)
            block = 1.0 / (1.0 + math.exp(-0.062 * voltage) / 3.57)
            return (
                -leak * (voltage + 70.0)
                - open_nmda * block * voltage
                - open_gabaa * (voltage + 70.0)
            ) / capacitance

        return -60.0 + 0.02 * slope(-60.0 + 0.01 * slope(-60.0, 0.0), 0.01)

    excitatory = after_one_step(0.5, 0.025, 0.381e-3 * from_excitatory, 1.336e-3 * 0.9)
    inhibitory = after_one_step(0.2, 0.020, 0.292e-3 * 1.3, 1.024e-3 * from_inhibitory)
    assert network.state().v_exc_mv[5] == pytest.approx(excitatory, rel=0.0, abs=2e-13)
    assert network.state().v_inh_mv[3] == pytest.approx(inhibitory, rel=0.0, abs=2e-13)
