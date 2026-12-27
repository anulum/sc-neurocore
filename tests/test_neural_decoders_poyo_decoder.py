# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the cross-attention over spike tokens

"""The cross-attention over spike tokens in cases that can be worked out by hand."""

from __future__ import annotations

import numpy as np

from sc_neurocore.analysis.spike_stats.neural_decoders import (
    POYODecoder,
    sinusoidal_position_encode,
)


def _train(*spikes: int) -> np.ndarray[tuple[int], np.dtype[np.uint8]]:
    """Return a train of 100 samples with spikes at the given places."""
    train = np.zeros(100, dtype=np.uint8)
    train[list(spikes)] = 1
    return train


def test_one_spike_is_read_by_every_latent() -> None:
    """With one token all weight lies on it, and its time enters as the sinusoidal code."""
    model = POYODecoder(d_model=16, n_latents=8)
    early, late = model.encode([_train(10)], dt=0.5), model.encode([_train(90)], dt=0.5)
    np.testing.assert_allclose(early, np.tile(early[0], (8, 1)))
    codes = sinusoidal_position_encode(np.array([5.0, 45.0]), 16)
    np.testing.assert_allclose(late[0] - early[0], codes[1] - codes[0], atol=1e-14)


def test_latents_lie_between_the_tokens() -> None:
    """Each latent of two spikes is a mean of the two tokens with weights that add up to 1."""
    model = POYODecoder(d_model=16, n_latents=8)
    first, second = model.encode([_train(10)])[0], model.encode([_train(90)])[0]
    both = model.encode([_train(10, 90)])
    share = (both - second) @ (first - second) / np.sum((first - second) ** 2)
    assert np.all((share > 0.0) & (share < 1.0))
    np.testing.assert_allclose(both, np.outer(share, first) + np.outer(1.0 - share, second))


def test_units_have_embeddings_of_their_own() -> None:
    """The same spike of another unit gives another token."""
    model = POYODecoder(d_model=16, n_latents=4)
    silent = _train()
    assert not np.allclose(
        model.encode([_train(10), silent]), model.encode([silent, _train(10)]), atol=1e-4
    )


def test_no_spikes() -> None:
    """Without tokens the latents are zeros of the usual shape."""
    np.testing.assert_array_equal(POYODecoder().encode([_train()]), np.zeros((32, 64)))
    np.testing.assert_array_equal(POYODecoder().encode([]), np.zeros((32, 64)))


def test_reading_equal_latents() -> None:
    """Every query reads the common value of latents that are all alike."""
    model = POYODecoder(d_model=4, n_latents=3)
    value = np.array([1.0, -2.0, 0.5, 3.0])
    queries = np.random.default_rng(2).normal(size=(5, 4))
    np.testing.assert_allclose(
        model.decode(np.tile(value, (3, 1)), queries), np.tile(value, (5, 1))
    )


def test_a_reset_draws_the_same_weights_again() -> None:
    """The latents of a recording are the same before and after a reset."""
    model = POYODecoder(d_model=16, n_latents=4)
    trains = [_train(10, 30), _train(20)]
    before = model.encode(trains)
    model.reset()
    np.testing.assert_array_equal(model.encode(trains), before)
