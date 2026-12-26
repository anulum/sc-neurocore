# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Whole time steps in the durations that users give

"""A duration holds the steps that it says, although its quotient by the step falls just short."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats import (
    autocorrelation_time,
    compound_poisson_process,
    cross_correlation,
    fano_factor,
    gamma_process,
    gpfa,
    gpfa_transform,
    homogeneous_poisson,
    inhomogeneous_poisson,
    spade_detect,
    surrogate_dither,
)
from sc_neurocore.analysis.spike_stats.neural_decoders import NDT3Decoder
from sc_neurocore.experiments.tcbo_demo_engine import TCBODemoEngine
from sc_neurocore.identity.encoder import TraceEncoder
from sc_neurocore.utils.steps import steps_within
from tests.spade_gpfa_support import _sync_trains


@pytest.mark.parametrize(
    ("duration", "dt", "steps"),
    [
        (0.3, 0.1, 3),
        (0.7, 0.001, 700),
        (1.0, 1 / 30000, 30000),
        (2.5, 1.0, 2),
        (0.299, 0.1, 2),
        (0.0, 0.1, 0),
        (0.05, 0.1, 0),
        (1e9, 1.0, 1_000_000_000),
    ],
)
def test_a_duration_holds_its_whole_steps(duration: float, dt: float, steps: int) -> None:
    """A meant whole number counts in full, and a started step does not count."""
    assert steps_within(duration, dt) == steps


@pytest.mark.parametrize(
    ("duration", "dt"),
    [
        (1.0, 0.0),
        (1.0, -0.1),
        (-1.0, 0.1),
        (math.nan, 0.1),
        (1.0, math.nan),
        (math.inf, 0.1),
        (1.0, math.inf),
        (1e300, 1e-300),
    ],
)
def test_a_duration_that_cannot_be_counted_is_refused(duration: float, dt: float) -> None:
    """The refusal names both numbers."""
    with pytest.raises(ValueError, match="^cannot count steps of ") as refusal:
        steps_within(duration, dt)
    assert f"{dt} in {duration}:" in str(refusal.value)


def test_a_generated_train_has_every_step() -> None:
    """0.7 s at steps of 1 ms are 700 steps in every generator."""
    trains = [
        homogeneous_poisson(20.0, 0.7),
        inhomogeneous_poisson(lambda time: 20.0, 0.7),
        gamma_process(20.0, 2.0, 0.7),
        compound_poisson_process(5.0, 3.0, 0.7),
    ]
    assert [train.size for train in trains] == [700] * 4


def test_a_dithered_spike_moves_as_far_as_it_may() -> None:
    """0.3 ms at steps of 0.1 ms move a spike by up to three steps to each side."""
    train = np.zeros(21, dtype=np.int8)
    train[10] = 1
    moved = {
        int(np.flatnonzero(surrogate_dither(train, dither_ms=0.3, dt=1e-4, seed=seed))[0]) - 10
        for seed in range(100)
    }
    assert moved == {-3, -2, -1, 0, 1, 2, 3}


def test_the_autocorrelation_reaches_the_lag_that_is_asked_for() -> None:
    """0.3 ms and 0.31 ms at steps of 0.1 ms ask for the same lags, 0.2 ms for fewer."""
    train = np.tile([1, 1, 1, 1, 1, 0, 0, 0, 0, 0], 20)
    shorter, asked, longer = (
        autocorrelation_time(train, dt=1e-4, max_lag_ms=lag) for lag in (0.2, 0.3, 0.31)
    )
    assert shorter < asked == longer


def test_the_correlogram_reaches_the_lag_that_is_asked_for() -> None:
    """0.3 ms at steps of 0.1 ms are three lags to each side."""
    train = np.tile([1, 0, 0, 1, 0], 10)
    _, lags = cross_correlation(train, train, max_lag_ms=0.3, dt=1e-4)
    assert lags == pytest.approx([-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3])


def test_the_windows_of_the_fano_factor_have_their_whole_width() -> None:
    """Windows of three steps hold three spikes and none in turn: variance 2.25, mean 1.5."""
    train = np.tile([1, 1, 1, 0, 0, 0], 20)
    assert fano_factor(train, window_ms=0.3, dt=1e-4) == pytest.approx(1.5)


def test_the_bins_of_the_pattern_search_have_their_whole_width() -> None:
    """The same steps give the same patterns, whether a step is called 1 ms or 0.1 ms."""
    trains = _sync_trains(n_neurons=4, n_steps=900, sync_every=30)
    found = [
        spade_detect(trains, bin_ms=bin_ms, dt=dt, n_surrogates=20, alpha=0.5)
        for bin_ms, dt in ((3.0, 1e-3), (0.3, 1e-4))
    ]
    assert found[0]
    assert found[1] == found[0]


def test_the_bins_of_the_latent_trajectories_have_their_whole_width() -> None:
    """60 steps of 0.1 ms are 20 bins of 0.3 ms, in the fit and in the projection."""
    generator = np.random.default_rng(3)
    trains: list[np.ndarray[Any, Any]] = [
        (generator.random(60) < 0.4).astype(np.int8) for _ in range(4)
    ]
    fitted = gpfa(trains, n_latents=1, bin_ms=0.3, dt=1e-4, max_iter=2, backend="python")
    assert fitted["trajectories"].shape[1] == 20
    projected = gpfa_transform(trains, fitted, bin_ms=0.3, dt=1e-4)
    assert projected.shape[1] == 20


def test_the_bins_of_the_decoder_have_their_whole_width() -> None:
    """Three spikes in a row fill each bin of 0.3 ms at steps of 0.1 ms."""
    binned, _ = NDT3Decoder(d_model=4, bin_size_ms=0.3).bin_and_embed([np.ones(60)], dt=0.1)
    assert binned.tolist() == [[3.0]] * 20


def test_an_encoded_text_has_every_step() -> None:
    """15 ms at steps of 0.03 ms are 500 steps."""
    assert TraceEncoder(n_neurons=4).encode("a trace", duration_ms=15, dt=3e-5).shape == (4, 500)


def test_a_scenario_runs_every_step() -> None:
    """0.7 s at steps of 2 ms are 350 steps."""
    engine = TCBODemoEngine(N=4, dt=0.002)
    name = next(iter(engine.get_scenarios()))
    assert len(engine.run_scenario(name, duration_s=0.7, subsample=1)) == 350
