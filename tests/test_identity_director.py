# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for the Director of the identity substrate

"""What the Director measures, names and corrects in a substrate with a given spike history."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from sc_neurocore.identity import DirectorController, IdentitySubstrate, StateDecoder
from sc_neurocore.identity.director import GROW_FRACTION, PRUNE_THRESHOLD

_NEURONS = 40
_Spikes = npt.NDArray[np.bool_]


def _substrate(spikes: _Spikes | None = None, neurons: int = _NEURONS) -> IdentitySubstrate:
    """Return a substrate that has recorded the spikes, one row for each step."""
    substrate = IdentitySubstrate(neurons, 8, 4, seed=3)
    if spikes is not None:
        substrate.spike_history.extend(spikes.astype(np.int8))
    return substrate


def _poisson(rate_hz: float, steps: int = 500, neurons: int = _NEURONS) -> _Spikes:
    """Return independent spikes at a rate, in steps of 1 ms."""
    drawn: _Spikes = np.random.default_rng(5).random((steps, neurons)) < rate_hz * 0.001
    return drawn


def _every(steps: int) -> _Spikes:
    """Return neurons that fire at the same distance each, one after the other."""
    return np.asarray((np.arange(500)[:, None] + np.arange(_NEURONS)) % steps == 0)


def _bursts() -> _Spikes:
    """Return neurons with five spikes in a row at the beginning and in the middle."""
    return np.repeat((np.arange(500) % 250 < 5)[:, None], _NEURONS, axis=1)


def test_the_rate_is_that_of_one_neuron() -> None:
    """At 10 Hz each, forty neurons fire in a third of the steps; that share is no rate."""
    spikes = _poisson(10.0)
    measured = DirectorController(_substrate(spikes)).monitor()
    assert measured["mean_rate"] == pytest.approx(spikes.mean() * 1000.0)
    assert 8.0 < measured["mean_rate"] < 12.0
    assert spikes.any(axis=1).mean() * 1000.0 > 300.0


def test_the_rate_does_not_grow_with_the_network() -> None:
    """Eight times as many neurons with the same spikes have the same statistics."""
    spikes = _poisson(10.0)
    small = DirectorController(_substrate(spikes)).monitor()
    large = DirectorController(_substrate(np.hstack([spikes] * 8), 8 * _NEURONS)).monitor()
    for name in ("mean_rate", "cv", "fano"):
        assert large[name] == pytest.approx(small[name])


def test_the_last_steps_count_with_the_step_of_the_network() -> None:
    """A substrate that runs with steps of 2 ms has half the rate for the same spikes."""
    substrate = IdentitySubstrate(_NEURONS, 8, 4)
    assert substrate.dt == 0.001
    substrate.step(dt=0.002)
    assert substrate.dt == 0.002
    substrate.spike_history.extend(np.ones((300, _NEURONS), dtype=np.int8))
    substrate.spike_history.extend(_every(50).astype(np.int8))
    assert DirectorController(substrate).monitor()["mean_rate"] == pytest.approx(10.0)
    expected = np.mean(substrate.spike_history) / 0.002
    assert substrate.health_check()["mean_rate"] == pytest.approx(expected)


@pytest.mark.parametrize(
    ("spikes", "found"),
    [
        (_poisson(10.0), []),
        (_poisson(40.0), ["rate_too_high"]),
        (_poisson(2.0), ["rate_too_low"]),
        (np.zeros((500, _NEURONS), dtype=bool), ["silent"]),
        (np.zeros((100, _NEURONS), dtype=bool), []),
        (_every(100), ["too_regular"]),
        (_bursts(), ["too_chaotic", "bursty"]),
    ],
)
def test_each_pattern_has_its_diagnosis(spikes: _Spikes, found: list[str]) -> None:
    """Ten spikes a second at random are well; the other patterns leave one bound or two."""
    assert DirectorController(_substrate(spikes)).diagnose() == found


def test_a_short_history_is_not_judged() -> None:
    """Forty-nine steps give no measurement, and the report says so."""
    director = DirectorController(_substrate(_poisson(100.0, steps=49)))
    measured = director.monitor()
    assert (measured["mean_rate"], measured["n_steps"]) == (0.0, 49)
    assert all(math.isnan(measured[name]) for name in ("cv", "fano", "perm_entropy"))
    assert director.diagnose() == []
    assert "Diagnosis: healthy" in director.report()


def test_the_connectivity_is_measured_against_pairs_and_against_what_was_built() -> None:
    """A new network is neither; seven neurons all connected are dense; lost weights are sparse."""
    assert DirectorController(_substrate()).diagnose() == []
    assert DirectorController(_substrate(neurons=7)).diagnose() == ["connectivity_too_dense"]
    substrate = _substrate()
    weights = substrate.proj_ee.data
    weights[weights.size // 2 :] = 0.0
    assert DirectorController(substrate).diagnose() == []
    weights[weights.size // 25 :] = 0.0
    assert DirectorController(substrate).diagnose() == ["connectivity_too_sparse"]


def _weights(substrate: IdentitySubstrate) -> dict[str, npt.NDArray[Any]]:
    """Return a copy of the weights that the Director may change."""
    return {
        name: getattr(substrate, name).data.copy() for name in ("proj_ee", "proj_ie", "proj_ii")
    }


@pytest.mark.parametrize(
    ("spikes", "factors"),
    [
        (_poisson(10.0), {}),
        (_poisson(40.0), {"proj_ie": 1.1}),
        (_poisson(2.0), {"proj_ie": 0.9}),
        (np.zeros((500, _NEURONS), dtype=bool), {"proj_ie": 0.9}),
        (_bursts(), {"proj_ie": 1.05, "proj_ii": 1.05}),
    ],
)
def test_the_inhibition_follows_the_activity(spikes: _Spikes, factors: dict[str, float]) -> None:
    """More of it for too many spikes and for bursts, less for too few, and nothing else moves."""
    substrate = _substrate(spikes)
    director = DirectorController(substrate)
    before = _weights(substrate)
    director.correct()
    for name, after in _weights(substrate).items():
        np.testing.assert_allclose(after, before[name] * factors.get(name, 1.0))
    assert f"Corrections applied: {1 if factors else 0}" in director.report()


def test_weights_move_together_when_the_firing_is_chaotic() -> None:
    """Their distances from the mean shrink by a twentieth; a zero stays a zero."""
    substrate = _substrate(_bursts())
    weights = substrate.proj_ee.data
    weights[:] = np.where(np.arange(weights.size) % 2, 0.9, 0.1)
    weights[0] = 0.0
    before = weights.copy()
    DirectorController(substrate).correct()
    mean = before[1:].mean()
    np.testing.assert_allclose(weights[1:], mean + 0.95 * (before[1:] - mean))
    assert weights[0] == 0.0


def test_a_network_that_lost_every_weight_has_none_to_move() -> None:
    """Bursts without a connection: a few connections grow, and nothing divides by zero."""
    substrate = _substrate(_bursts())
    substrate.proj_ee.data[:] = 0.0
    DirectorController(substrate).correct()
    grown = substrate.proj_ee.data[substrate.proj_ee.data > 0]
    assert grown.size == max(1, int(substrate.proj_ee.data.size * GROW_FRACTION))
    assert grown.min() >= 0.01
    assert grown.max() < 0.1


def test_regular_firing_gets_noise_that_can_be_repeated() -> None:
    """Weights stay at zero or above, a zero stays zero, and equal networks get equal noise."""
    results = []
    for _ in range(2):
        substrate = _substrate(_every(100))
        weights = substrate.proj_ee.data
        weights[:3] = [0.0, 1e-6, 1e-6]
        director = DirectorController(substrate)
        director.correct()
        first = weights.copy()
        director.correct()
        assert weights[0] == 0.0
        assert weights.min() >= 0.0
        assert not np.allclose(first, 0.5)
        assert not np.allclose(weights - first, first - 0.5)
        results.append(weights.copy())
    np.testing.assert_array_equal(results[0], results[1])


def test_weak_weights_go_when_nearly_all_pairs_are_connected() -> None:
    """Those below a hundredth become zero, and then the network is not dense any more."""
    substrate = _substrate(neurons=7)
    weights = substrate.proj_ee.data
    weights[:4] = [0.001, 0.005, 0.009, PRUNE_THRESHOLD]
    director = DirectorController(substrate)
    director.correct()
    assert weights[:4].tolist() == [0.0, 0.0, 0.0, PRUNE_THRESHOLD]
    assert np.all(weights[4:] == 0.5)
    assert director.diagnose() == []


def test_the_report_names_every_measurement_and_finding() -> None:
    """Rate, variability and entropy with their bounds, and the diagnosis."""
    lines = DirectorController(_substrate(_every(100))).report().splitlines()
    assert lines[0] == "Rate: 10.0 Hz (target: 5.0-20.0)"
    assert lines[1] == "CV: 0.00 (target: 0.5-1.5)"
    assert lines[2].startswith("Fano: 0.50 (target: 0.5-2.0)")
    assert lines[3].startswith("Permutation entropy: ")
    assert lines[4:] == ["Corrections applied: 0", "Diagnosis: too_regular"]


@pytest.mark.parametrize(
    ("spikes", "healthy", "word"),
    [
        (_poisson(10.0), True, "OK"),
        (np.zeros((500, _NEURONS), dtype=bool), False, "DEGRADED"),
        (_poisson(150.0), False, "DEGRADED"),
        (_every(100), False, "DEGRADED"),
        (_poisson(10.0, steps=99), None, "not measured yet"),
    ],
)
def test_the_health_is_a_judgement_only_after_a_measurement(
    spikes: _Spikes, healthy: bool | None, word: str
) -> None:
    """The bounds are wider than those of the Director; the summary for a session repeats them."""
    substrate = _substrate(spikes)
    assert substrate.health_check()["is_healthy"] is healthy
    assert f"Health: {word}." in StateDecoder(substrate).generate_priming_context()


def test_a_substrate_without_cortical_connections_can_be_summarised() -> None:
    """The summary leaves out the line on the weights, and the Director finds nothing to say."""
    substrate = _substrate(_poisson(10.0))
    assert "E-E weights: mean=0.5000" in StateDecoder(substrate).generate_priming_context()
    substrate.proj_ee.data = np.zeros(0)
    assert "E-E weights" not in StateDecoder(substrate).generate_priming_context()
    assert DirectorController(substrate).diagnose() == []


def test_the_spectral_entropy_tells_a_rhythm_from_noise() -> None:
    """All neurons at once every 20 ms have fewer frequencies; silence has none."""
    entropy = []
    for spikes in (
        np.zeros((1000, _NEURONS), dtype=bool),
        np.repeat((np.arange(1000) % 20 == 0)[:, None], _NEURONS, axis=1),
        _poisson(10.0, steps=1000),
    ):
        entropy.append(_substrate(spikes).health_check()["spectral_entropy"])
    assert entropy[0] == 0.0
    assert entropy[1] == pytest.approx(math.log2(10), abs=0.1)
    assert entropy[2] > 7.0
