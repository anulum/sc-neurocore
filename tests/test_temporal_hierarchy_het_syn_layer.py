# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestHetSynLayer from former test_temporal_hierarchy.py

"""The layer with a time constant per synapse, against the equations of HetSyn (arXiv:2508.11644)."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.temporal_hierarchy import HetSynLayer


def _layer(weights: list[list[float]], taus: list[list[float]], tau_reset: float) -> HetSynLayer:
    """Return a layer with the given weights and time constants (ms) and the threshold 1."""
    layer = HetSynLayer(n_inputs=len(weights[0]), n_neurons=len(weights), tau_reset=tau_reset)
    layer.W[:] = weights
    layer.tau[:] = taus
    return layer


def test_one_input_spike_decays_and_does_not_add_up() -> None:
    """A synapse of 0.4 that keeps 0.9 per step gives 0.4, 0.36, 0.324 and never a spike."""
    layer = _layer([[0.4]], [[-1 / np.log(0.9)]], tau_reset=5.0)
    potentials, spikes = [], []
    for step in range(20):
        spikes.append(layer.step(np.array([1.0 if step == 0 else 0.0]))[0])
        potentials.append(layer.v[0])
    np.testing.assert_allclose(potentials, 0.4 * 0.9 ** np.arange(20))
    assert not any(spikes)


def test_every_synapse_keeps_its_own_time_constant() -> None:
    """Two synapses of one neuron decay side by side, at 2 and at 50 ms."""
    layer = _layer([[0.3, 0.6]], [[2.0, 50.0]], tau_reset=5.0)
    layer.step(np.ones(2), dt=0.5)
    for _ in range(9):
        layer.step(np.zeros(2), dt=0.5)
    assert layer.v[0] == pytest.approx(0.3 * np.exp(-4.5 / 2.0) + 0.6 * np.exp(-4.5 / 50.0))


def test_a_spike_starts_a_reset_current_that_decays() -> None:
    """The step after the spike lacks the whole threshold, the next ones less and less."""
    layer = _layer([[1.5]], [[20.0]], tau_reset=4.0)
    assert layer.step(np.array([1.0])).tolist() == [1.0]
    for step in range(1, 6):
        assert layer.step(np.array([0.0])).tolist() == [0.0]
        wanted = 1.5 * np.exp(-step / 20.0) - np.exp(-(step - 1) / 4.0)
        assert layer.v[0] == pytest.approx(wanted)


def test_equal_time_constants_give_a_leaky_integrate_and_fire_neuron() -> None:
    """Proposition 1 of the paper: ``v = rho * v + w * x - threshold * (last spike)``."""
    rng = np.random.default_rng(3)
    weights = rng.normal(0.2, 0.3, (4, 6))
    layer = _layer(weights.tolist(), [[8.0] * 6] * 4, tau_reset=8.0)
    v, last, fired = np.zeros(4), np.zeros(4), 0.0
    for x in (rng.random((300, 6)) < 0.3).astype(float):
        spikes = layer.step(x)
        v = np.exp(-1 / 8.0) * v + weights @ x - last
        last = (v >= 1.0).astype(float)
        np.testing.assert_allclose(layer.v, v, atol=1e-12)
        np.testing.assert_array_equal(spikes, last)
        fired += last.sum()
    assert fired > 100


def test_the_time_constants_are_log_normal_with_the_given_mean() -> None:
    """Their mean is `tau_mean`, their logarithm spreads by `tau_std`; the statistics say the same."""
    layer = HetSynLayer(n_inputs=300, n_neurons=300, tau_mean=5.0, tau_std=0.5)
    assert layer.tau.shape == layer.W.shape == (300, 300)
    assert layer.tau.mean() == pytest.approx(5.0, rel=0.01)
    assert np.log(layer.tau).std() == pytest.approx(0.5, rel=0.02)
    stats = layer.tau_stats
    assert stats["mean"] == layer.tau.mean() and stats["std"] == layer.tau.std()
    assert stats["median"] == pytest.approx(5.0 * np.exp(-0.125), rel=0.01)
    assert (stats["min"], stats["max"]) == (layer.tau.min(), layer.tau.max())
    assert layer.tau_reset == 5.0
    wide = HetSynLayer(n_inputs=300, n_neurons=300, tau_std=3.0).tau_stats
    assert (wide["min"], wide["max"]) == (0.5, 100.0)


def test_a_reset_forgets_the_run() -> None:
    """The same input gives the same spikes again after a reset, and others without it."""
    layer = HetSynLayer(n_inputs=8, n_neurons=16, threshold=0.5)
    inputs = np.random.default_rng(1).random((40, 8))
    first = [layer.step(x) for x in inputs]
    again = [layer.step(x) for x in inputs]
    layer.reset()
    np.testing.assert_array_equal(layer.v, np.zeros(16))
    np.testing.assert_array_equal([layer.step(x) for x in inputs], first)
    assert not np.array_equal(again, first)
