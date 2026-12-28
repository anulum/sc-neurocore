# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the predictive codec computed in Python

"""The predictive codec with ``backend="python"``, on hosts with the Rust engine and without it."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.spike_codec import PredictiveSpikeCodec

PREDICTORS = ("ema", "lfsr", "context", "world_model")


@pytest.mark.parametrize("predictor", PREDICTORS)
def test_python_restores_every_spike_and_writes_the_packet_of_the_host(predictor: str) -> None:
    """The packet is the same as with the backend that the host chooses by itself.

    Parameters
    ----------
    predictor : str
        Kind of the prediction.
    """
    spikes = (np.random.default_rng(42).random((200, 16)) < 0.05).astype(np.int8)
    codec = PredictiveSpikeCodec(predictor=predictor, backend="python")
    assert codec.backend == "python"
    data, result = codec.compress(spikes)
    assert result.predictor_type == predictor
    np.testing.assert_array_equal(codec.decompress(data, 200, 16), spikes)
    assert PredictiveSpikeCodec(predictor=predictor).compress(spikes)[0] == data


@pytest.mark.parametrize("predictor", ("ema", "context", "world_model"))
def test_silence_is_predicted_at_every_position(predictor: str) -> None:
    """Without a spike there is no error to store.

    Parameters
    ----------
    predictor : str
        Kind of a prediction that draws nothing at random.
    """
    codec = PredictiveSpikeCodec(predictor=predictor, backend="python")
    silence = np.zeros((100, 8), dtype=np.int8)
    data, result = codec.compress(silence)
    assert (result.prediction_accuracy, result.error_sparsity) == (1.0, 1.0)
    np.testing.assert_array_equal(codec.decompress(data, 100, 8), silence)


def test_the_generator_starts_again_from_the_seed_of_the_packet() -> None:
    """The decoder draws the numbers of the encoder, whatever its own seed is."""
    spikes = (np.random.default_rng(7).random((300, 5)) < 0.5).astype(np.int8)
    first, second = (
        PredictiveSpikeCodec(predictor="lfsr", alpha_q8=16, seed=seed, backend="python")
        for seed in (0xACE1, 0x1234)
    )
    data, _ = first.compress(spikes)
    assert second.compress(spikes)[0] != data
    np.testing.assert_array_equal(second.decompress(data, 300, 5), spikes)


def test_channels_that_always_fire_are_restored() -> None:
    """The fixed-point rate of a channel without a pause does not leave its range."""
    codec = PredictiveSpikeCodec(predictor="lfsr", alpha_q8=50, seed=0xBEEF, backend="python")
    firing = np.ones((50, 4), dtype=np.int8)
    np.testing.assert_array_equal(codec.decompress(codec.compress(firing)[0], 50, 4), firing)
