# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — COBALIFNeuron public behavioural contract tests

"""Source defaults, RK4 recurrence, refractory timing, and safety contracts."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from sc_neurocore.neurons.models.coba_lif import COBALIFNeuron

_State = tuple[float, float, float, float]


def _snapshot(neuron: COBALIFNeuron) -> _State:
    """Return every mutable runtime state through public attributes."""
    return neuron.v, neuron.g_e, neuron.g_i, neuron.refractory_time


def _derivatives(
    neuron: COBALIFNeuron,
    v: float,
    g_e: float,
    g_i: float,
    current: float,
) -> tuple[float, float, float]:
    """Independently evaluate the sourced continuous right-hand sides."""
    synaptic = g_e * (v - neuron.e_e) + g_i * (v - neuron.e_i)
    return (
        (-neuron.g_l * (v - neuron.e_l) - synaptic + current) / neuron.c_m,
        -g_e / neuron.tau_e,
        -g_i / neuron.tau_i,
    )


def _rk4_reference(
    neuron: COBALIFNeuron,
    v: float,
    g_e: float,
    g_i: float,
    current: float,
) -> tuple[float, float, float]:
    """Advance the three sourced equations with independent classical RK4."""
    dt = neuron.dt
    k1v, k1e, k1i = _derivatives(neuron, v, g_e, g_i, current)
    k2v, k2e, k2i = _derivatives(
        neuron,
        v + 0.5 * dt * k1v,
        g_e + 0.5 * dt * k1e,
        g_i + 0.5 * dt * k1i,
        current,
    )
    k3v, k3e, k3i = _derivatives(
        neuron,
        v + 0.5 * dt * k2v,
        g_e + 0.5 * dt * k2e,
        g_i + 0.5 * dt * k2i,
        current,
    )
    k4v, k4e, k4i = _derivatives(
        neuron,
        v + dt * k3v,
        g_e + dt * k3e,
        g_i + dt * k3i,
        current,
    )
    return (
        v + (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v),
        g_e + (dt / 6.0) * (k1e + 2.0 * k2e + 2.0 * k3e + k4e),
        g_i + (dt / 6.0) * (k1i + 2.0 * k2i + 2.0 * k3i + k4i),
    )


def _decay_reference(value: float, tau: float, dt: float) -> float:
    """Advance one conductance decay with independent classical RK4."""
    k1 = -value / tau
    k2 = -(value + 0.5 * dt * k1) / tau
    k3 = -(value + 0.5 * dt * k2) / tau
    k4 = -(value + dt * k3) / tau
    return value + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def test_factory_defaults_match_brette_benchmark_one() -> None:
    """Keep the maintained factory aligned with Brette et al. Benchmark 1."""
    neuron = COBALIFNeuron()

    assert _snapshot(neuron) == (-60.0, 0.0, 0.0, 0.0)
    assert (
        neuron.c_m,
        neuron.g_l,
        neuron.e_l,
        neuron.e_e,
        neuron.e_i,
        neuron.tau_e,
        neuron.tau_i,
        neuron.v_threshold,
        neuron.v_reset,
        neuron.refractory_period,
        neuron.dt,
    ) == (200.0, 10.0, -60.0, 0.0, -80.0, 5.0, 10.0, -50.0, -60.0, 5.0, 0.1)


def test_default_step_preserves_resting_state() -> None:
    """Zero drive leaves the source resting fixed point unchanged."""
    neuron = COBALIFNeuron()

    outputs = [neuron.step(0.0) for _ in range(20)]

    assert outputs == [0] * 20
    assert _snapshot(neuron) == pytest.approx((-60.0, 0.0, 0.0, 0.0))


def test_conductance_injections_precede_the_coupled_rk4_candidate() -> None:
    """Boundary conductance events participate in every RK4 stage."""
    neuron = COBALIFNeuron()
    expected = _rk4_reference(neuron, neuron.v, 5.0, 3.0, 0.0)

    assert neuron.step(0.0, delta_ge=5.0, delta_gi=3.0) == 0

    assert _snapshot(neuron) == pytest.approx((*expected, 0.0), rel=0.0, abs=1.0e-14)


def test_excitatory_and_inhibitory_reversals_have_opposite_effects() -> None:
    """The two source reversal potentials drive membrane voltage oppositely."""
    rest = COBALIFNeuron()
    excited = COBALIFNeuron()
    inhibited = COBALIFNeuron()

    rest.step(0.0)
    excited.step(0.0, delta_ge=20.0)
    inhibited.step(0.0, delta_gi=20.0)

    assert excited.v > rest.v > inhibited.v


def test_spike_resets_voltage_and_preserves_rk4_conductance_candidate() -> None:
    """Threshold handling occurs after the complete coupled RK4 candidate."""
    neuron = COBALIFNeuron(v=-51.0)
    _, expected_ge, expected_gi = _rk4_reference(neuron, neuron.v, 5.0, 0.0, 1.0e5)

    assert neuron.step(1.0e5, delta_ge=5.0) == 1

    assert neuron.v == neuron.v_reset
    assert neuron.g_e == pytest.approx(expected_ge, rel=0.0, abs=1.0e-14)
    assert neuron.g_i == pytest.approx(expected_gi, rel=0.0, abs=1.0e-14)
    assert neuron.refractory_time == neuron.refractory_period


def test_refractory_hold_is_exactly_five_milliseconds() -> None:
    """The source refractory interval neither loses nor gains a float residue step."""
    neuron = COBALIFNeuron(v=-51.0, e_l=-65.0)
    assert neuron.step(1.0e5) == 1

    for _ in range(50):
        assert neuron.step(0.0) == 0
        assert neuron.v == neuron.v_reset

    assert neuron.refractory_time == 0.0
    assert neuron.step(0.0) == 0
    assert neuron.v < neuron.v_reset


def test_conductances_decay_with_rk4_during_refractory_hold() -> None:
    """Absolute refractoriness holds voltage but does not freeze synapses."""
    neuron = COBALIFNeuron(v=-60.0, g_e=5.0, g_i=3.0, refractory_time=0.1)
    expected_ge = _decay_reference(neuron.g_e, neuron.tau_e, neuron.dt)
    expected_gi = _decay_reference(neuron.g_i, neuron.tau_i, neuron.dt)

    assert neuron.step(500.0, delta_ge=1.0, delta_gi=2.0) == 0

    assert neuron.v == neuron.v_reset
    assert neuron.g_e == pytest.approx(
        _decay_reference(6.0, neuron.tau_e, neuron.dt), rel=0.0, abs=1.0e-14
    )
    assert neuron.g_i == pytest.approx(
        _decay_reference(5.0, neuron.tau_i, neuron.dt), rel=0.0, abs=1.0e-14
    )
    assert neuron.g_e != expected_ge
    assert neuron.g_i != expected_gi
    assert neuron.refractory_time == 0.0


def test_python_batch_matches_repeated_public_steps() -> None:
    """The Python batch path is the exact public step recurrence, not a surrogate."""
    batched = COBALIFNeuron(v=-59.0, g_e=1.0, g_i=0.5)
    stepped = COBALIFNeuron(v=-59.0, g_e=1.0, g_i=0.5)

    trace, spikes = batched.simulate(
        300,
        current=650.0,
        delta_ge=0.15,
        delta_gi=0.07,
        backend="python",
    )
    expected_trace = []
    expected_spikes = 0
    for _ in range(300):
        expected_spikes += stepped.step(650.0, 0.15, 0.07)
        expected_trace.append(stepped.v)

    np.testing.assert_array_equal(trace, np.asarray(expected_trace))
    assert spikes == expected_spikes
    assert _snapshot(batched) == _snapshot(stepped)


def test_reset_restores_leak_reversal_and_clears_all_runtime_state() -> None:
    """Reset preserves configuration while restoring the complete runtime state."""
    neuron = COBALIFNeuron(e_l=-62.0, dt=0.05)
    neuron.step(100.0, delta_ge=5.0, delta_gi=2.0)

    neuron.reset()

    assert _snapshot(neuron) == (-62.0, 0.0, 0.0, 0.0)
    assert neuron.dt == 0.05


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("v", float("nan")),
        ("v", -250.0),
        ("g_e", -1.0),
        ("g_i", float("inf")),
        ("g_e", 1.1e9),
        ("refractory_time", 5.1),
        ("c_m", 0.0),
        ("g_l", -1.0),
        ("tau_e", 0.0),
        ("tau_i", float("nan")),
        ("e_l", float("inf")),
        ("e_e", float("nan")),
        ("e_i", float("inf")),
        ("v_threshold", float("nan")),
        ("v_reset", -250.0),
        ("refractory_period", 0.0),
        ("dt", 0.0),
    ],
)
def test_invalid_runtime_state_or_parameters_do_not_mutate(field: str, value: float) -> None:
    """Malformed stored contracts fail before any runtime state mutation."""
    neuron = COBALIFNeuron(v=-60.0, g_e=1.0, g_i=2.0)
    setattr(neuron, field, value)
    before = _snapshot(neuron)

    with pytest.raises(ValueError):
        neuron.step(0.0)

    assert _snapshot(neuron) == before


@pytest.mark.parametrize(
    ("current", "delta_ge", "delta_gi"),
    [
        (float("nan"), 0.0, 0.0),
        (0.0, -1.0, 0.0),
        (0.0, 0.0, float("inf")),
        (0.0, float("nan"), 0.0),
    ],
)
def test_invalid_step_inputs_do_not_mutate(
    current: float,
    delta_ge: float,
    delta_gi: float,
) -> None:
    """Malformed boundary inputs fail before any runtime state mutation."""
    neuron = COBALIFNeuron(v=-60.0, g_e=1.0, g_i=2.0)
    before = _snapshot(neuron)

    with pytest.raises(ValueError):
        neuron.step(current, delta_ge=delta_ge, delta_gi=delta_gi)

    assert _snapshot(neuron) == before


def test_voltage_candidate_outside_safety_envelope_does_not_mutate() -> None:
    """A raw suprathreshold RK4 candidate is validated before voltage reset."""
    neuron = COBALIFNeuron(v=90.0, g_e=0.0, g_i=0.0)
    before = _snapshot(neuron)

    with pytest.raises(ValueError):
        neuron.step(1.0e8)

    assert _snapshot(neuron) == before


def test_conductance_candidate_outside_safety_envelope_does_not_mutate() -> None:
    """Oversized boundary conductance events fail before RK4 or mutation."""
    neuron = COBALIFNeuron(g_e=1.0, g_i=2.0)
    before = _snapshot(neuron)

    with pytest.raises(ValueError):
        neuron.step(0.0, delta_ge=1.1e9)

    assert _snapshot(neuron) == before


def test_a_refused_python_batch_leaves_the_state_from_before_it() -> None:
    """The conductance passes its bound in the third step, and the batch counts as a whole."""
    neuron = COBALIFNeuron(g_e=1.0, g_i=2.0)
    before = _snapshot(neuron)
    held = COBALIFNeuron(v=-50.0, g_e=1.0, g_i=2.0, refractory_time=5.0)
    held_before = _snapshot(held)
    held.step(0.0, delta_ge=4.0e8)
    assert _snapshot(held) != held_before
    held = COBALIFNeuron(v=-50.0, g_e=1.0, g_i=2.0, refractory_time=5.0)

    with pytest.raises(ValueError, match="conductance candidate outside"):
        held.simulate(10, 0.0, delta_ge=4.0e8, backend="python")
    with pytest.raises(ValueError, match="candidate"):
        neuron.simulate(10, 0.0, delta_ge=4.0e8, backend="python")

    assert _snapshot(held) == held_before
    assert _snapshot(neuron) == before


def test_a_refractory_period_shorter_than_a_step_is_refused() -> None:
    """The hold is counted in whole steps, so it lasts at least one."""
    assert COBALIFNeuron(refractory_period=0.1, dt=0.1).refractory_period == 0.1

    with pytest.raises(ValueError, match="at least one timestep"):
        COBALIFNeuron(refractory_period=0.05, dt=0.1)


@pytest.mark.parametrize(
    ("settings", "refusal"),
    [
        ({"g_e": 1.0, "tau_e": 1.0e-200}, "excitatory conductance candidate must be finite"),
        ({"g_i": 1.0, "tau_i": 1.0e-200}, "inhibitory conductance candidate must be finite"),
    ],
)
def test_a_decay_beyond_the_number_range_is_refused_during_the_hold(
    settings: dict[str, float], refusal: str
) -> None:
    """While the voltage is held, a conductance that leaves the numbers still refuses the step."""
    neuron = COBALIFNeuron(refractory_time=1.0, **settings)
    before = _snapshot(neuron)

    with pytest.raises(ValueError, match=refusal):
        neuron.step(0.0)

    assert _snapshot(neuron) == before


@pytest.mark.parametrize(
    ("n_steps", "backend", "refusal"),
    [
        (-1, "auto", "n_steps must be a non-negative integer"),
        (True, "auto", "n_steps must be a non-negative integer"),
        (3, "fortran", "backend must be auto/python/rust/julia/go/mojo, got 'fortran'"),
    ],
)
def test_a_batch_of_no_valid_length_or_lane_is_refused(
    n_steps: int, backend: str, refusal: str
) -> None:
    """A count that is none and a lane that does not exist change nothing."""
    neuron = COBALIFNeuron(g_e=1.0, g_i=2.0)
    before = _snapshot(neuron)

    with pytest.raises(ValueError, match=refusal):
        neuron.simulate(n_steps, 650.0, backend=backend)

    assert _snapshot(neuron) == before


@pytest.mark.parametrize("name", ["g_e", "g_i"])
@pytest.mark.parametrize("hold", [0.0, 1.0])
def test_a_conductance_that_rounds_below_zero_is_refused(name: str, hold: float) -> None:
    """Seven of the smallest numbers leave less than nothing after a step of 1.8 time constants.

    The exact decay is positive for every step. Only the rounding of numbers next to zero is not.
    """
    settings: dict[str, float] = {name: 7 * 5e-324, "tau_e": 5.0, "tau_i": 5.0, "dt": 9.0}
    neuron = COBALIFNeuron(refractory_period=9.0, refractory_time=hold, **settings)
    before = _snapshot(neuron)

    with pytest.raises(ValueError, match="conductance candidate must remain non-negative"):
        neuron.step(0.0)

    assert _snapshot(neuron) == before


def test_no_accepted_or_held_step_leaves_the_voltage_envelope() -> None:
    """The held voltage is the reset, which was checked before, also where it is a bound itself.

    Every other voltage is refused before the threshold is asked, so the last check of the
    envelope finds nothing.
    """
    extremes = (1.0e-300, 1.0e-6, 0.03, 0.4, 1.0, 1.6, 2.8, 30.0, 1.0e6, 1.0e300)
    voltages = set()
    for ratio, reset, hold in itertools.product(extremes, (-200.0, -60.0, 100.0), (0, 1)):
        neuron = COBALIFNeuron(
            g_e=1.0,
            tau_e=1.0 / ratio,
            dt=1.0,
            refractory_time=float(hold),
            v_threshold=-61.0,
            v_reset=reset,
        )
        try:
            spike = neuron.step(0.0)
        except ValueError as refusal:
            assert hold == 0 or "must be finite" in str(refusal)
            continue
        assert -200.0 <= neuron.v <= 100.0
        assert neuron.v == reset or not (hold or spike)
        voltages.add(neuron.v)
    assert {-200.0, -60.0, 100.0} <= voltages
