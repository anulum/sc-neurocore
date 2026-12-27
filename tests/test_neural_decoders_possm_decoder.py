# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the state-space model over spikes

"""The state-space model over spikes against the exact solution between its steps."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats.neural_decoders import POSSMDecoder


def test_state_matrix_of_a_step() -> None:
    """State n shrinks by exp(-dt / 2) and turns by pi n dt."""
    decay, _ = POSSMDecoder(d_model=4, d_state=5).discretise(0.1)
    np.testing.assert_allclose(np.abs(decay), np.exp(-0.05))
    np.testing.assert_allclose(np.angle(decay), 0.1 * np.pi * np.arange(5), atol=1e-15)


def test_two_half_steps_make_a_whole_one() -> None:
    """With constant input the recurrence is exact, so its steps may be divided."""
    model = POSSMDecoder(d_model=4, d_state=5)
    whole_a, whole_b = model.discretise(0.6)
    half_a, half_b = model.discretise(0.3)
    np.testing.assert_allclose(half_a**2, whole_a)
    np.testing.assert_allclose(half_a[:, None] * half_b + half_b, whole_b)


def test_the_length_of_a_step_counts() -> None:
    """Samples of 0.5 that repeat those of 1.0 give the same output at the same times."""
    trains = [(np.random.default_rng(unit).random(40) < 0.3).astype(float) for unit in range(3)]
    model = POSSMDecoder(d_model=6, d_state=4)
    coarse = model.encode_causal(trains, dt=1.0)
    fine = model.encode_causal([np.repeat(train, 2) for train in trains], dt=0.5)
    np.testing.assert_allclose(fine[1::2], coarse, atol=1e-14)
    # Without a length the steps have that of the model.
    np.testing.assert_array_equal(model.encode_causal(trains), coarse)
    np.testing.assert_allclose(
        POSSMDecoder(d_model=6, d_state=4, dt=0.5).encode_causal(trains),
        model.encode_causal(trains, dt=0.5),
    )


def test_single_steps_keep_the_state() -> None:
    """Without input the output decays by the state alone, and a reset forgets it."""
    model = POSSMDecoder(d_model=3, d_state=1, dt=0.5)
    model.step(np.ones(3))
    first, second = model.step(np.zeros(3)), model.step(np.zeros(3))
    np.testing.assert_allclose(second, np.exp(-0.25) * first)
    model.reset()
    np.testing.assert_array_equal(model.step(np.zeros(3)), np.zeros(3))


def test_no_output_depends_on_a_later_sample() -> None:
    """A further spike changes nothing before its own step."""
    model = POSSMDecoder(d_model=8, d_state=4, seed=5)
    train = np.zeros(30)
    train[5] = 1.0
    before = model.encode_causal([train])
    train[25] = 1.0
    after = model.encode_causal([train])
    np.testing.assert_array_equal(after[:25], before[:25])
    assert not np.array_equal(after[25], before[25])


def test_trains_of_different_length() -> None:
    """The shorter train is filled up with zeros, and no train gives no rows."""
    model = POSSMDecoder(d_model=8)
    long, short = np.ones(12), np.ones(7)
    padded = np.concatenate([short, np.zeros(5)])
    np.testing.assert_array_equal(
        model.encode_causal([long, short]), model.encode_causal([long, padded])
    )
    assert model.encode_causal([]).shape == (0, 8)


@pytest.mark.parametrize("seed", [1, 2])
def test_a_seed_names_one_model(seed: int) -> None:
    """Equal seeds give equal outputs, and another seed gives others."""
    train = [np.ones(4)]
    first = POSSMDecoder(d_model=4, seed=seed).encode_causal(train)
    np.testing.assert_array_equal(first, POSSMDecoder(d_model=4, seed=seed).encode_causal(train))
    assert not np.array_equal(first, POSSMDecoder(d_model=4, seed=seed + 1).encode_causal(train))
