# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Numerical boundaries and bounded memory

"""Exercise invalid horizons and exact spike-encoding boundary behaviour."""

from __future__ import annotations
from collections.abc import Callable
from typing import Any
import numpy as np
import pytest
from sc_neurocore.encoding.encoders import (
    rate_encode,
    latency_encode,
    phase_encode,
    burst_encode,
    rank_order_encode,
    delta_encode,
    sigma_delta_encode,
)

Encoder = Callable[..., np.ndarray[Any, Any]]
TIMED = [rate_encode, latency_encode, phase_encode, burst_encode, rank_order_encode]


def test_nonpositive_burst_inputs_are_silent() -> None:
    """Nonpositive values emit no spikes while small positive bursts retain one spike."""
    out = burst_encode(np.array([-1.0, 0.0, 0.01, 0.8, 2.0]), 3, max_burst=5)
    np.testing.assert_array_equal(out.sum(axis=0), [0, 0, 1, 3, 3])


@pytest.mark.parametrize("encode", TIMED)
@pytest.mark.parametrize("horizon", [0, -1, True, 1.5])
def test_timed_encoders_reject_invalid_horizons(encode: Encoder, horizon: Any) -> None:
    """A nonpositive or noninteger horizon cannot wrap indexing or produce empty activity."""
    with pytest.raises(ValueError, match="T"):
        encode(np.ones(2), horizon)


@pytest.mark.parametrize("encode", [delta_encode, sigma_delta_encode])
@pytest.mark.parametrize("threshold", [0.0, -1.0, np.nan, np.inf])
def test_error_encoders_require_positive_finite_thresholds(
    encode: Encoder, threshold: float
) -> None:
    """Error accumulation needs a strictly positive finite event threshold."""
    with pytest.raises(ValueError, match="threshold"):
        encode(np.ones(3), threshold)


@pytest.mark.parametrize("field", ["max_burst", "n_phases"])
def test_discrete_encoder_controls_must_be_positive(field: str) -> None:
    """Burst and phase controls cannot create negative or zero loop strides."""
    encode = burst_encode if field == "max_burst" else phase_encode
    with pytest.raises(ValueError, match=field):
        encode(np.ones(2), 3, **{field: 0})


@pytest.mark.parametrize("encode", TIMED + [delta_encode, sigma_delta_encode])
@pytest.mark.parametrize(
    "values", [np.array([np.nan]), np.zeros((1, 1, 1)), np.array(["bad"]), np.array([1j])]
)
def test_encoders_reject_undefined_or_wrong_rank_inputs(
    encode: Encoder, values: np.ndarray[Any, Any]
) -> None:
    """Inputs must be finite real vectors or supported time-by-channel matrices."""
    with pytest.raises(ValueError):
        if encode in TIMED:
            encode(values, 3)
        else:
            encode(values)


def test_rank_horizon_and_signed_error_signals_remain_valid() -> None:
    """Rank collisions use the final valid step, and signed temporal signals are supported."""
    out = rank_order_encode(np.array([0.8, 0.2, 0.0, -0.1]), 1)
    np.testing.assert_array_equal(out, [[1, 1, 0, 0]])
    signal = np.array([[-0.2, 0.3], [0.4, -0.5]])
    assert delta_encode(signal).shape == signal.shape
    assert sigma_delta_encode(signal).shape == signal.shape
    for encode in (delta_encode, sigma_delta_encode):
        with pytest.raises(ValueError):
            encode(np.array([]))


INTEGERS = ["int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64"]


@pytest.mark.parametrize("dtype", ["int8", "uint8"])
@pytest.mark.parametrize("threshold", [0.5, 1.0, 127.0, 128.0, 254.5, 255.0])
def test_every_change_of_an_eight_bit_signal_is_measured(dtype: str, threshold: float) -> None:
    """All 65,536 pairs of values spike as their difference in a wider type says."""
    values = np.arange(256).astype(np.uint8).view(dtype)
    pairs = np.array(np.meshgrid(values, values)).reshape(2, -1)
    change = np.abs(pairs[1].astype(np.int64) - pairs[0].astype(np.int64))
    spikes = delta_encode(pairs, threshold=threshold)
    assert not spikes[0].any()
    assert np.array_equal(spikes[1], change > threshold)


@pytest.mark.parametrize("dtype", INTEGERS)
def test_the_ends_of_an_integer_type_are_as_far_apart_as_they_are(dtype: str) -> None:
    """The largest change of a type exceeds one less than itself and not itself."""
    lowest, highest = int(np.iinfo(dtype).min), int(np.iinfo(dtype).max)
    signal = np.array([lowest, highest, highest, lowest], dtype=dtype)
    assert delta_encode(signal, threshold=0.5).ravel().tolist() == [0, 1, 0, 1]
    assert delta_encode(signal, threshold=1e300).sum() == 0
    if highest < 2**53:
        assert delta_encode(signal, threshold=highest - lowest - 1).sum() == 2
        assert delta_encode(signal, threshold=highest - lowest).sum() == 0


@pytest.mark.parametrize("dtype", ["int64", "uint64"])
def test_neighbours_that_a_float_cannot_tell_apart_differ(dtype: str) -> None:
    """A step of one above 2**53 exceeds a half."""
    signal = np.array([2**53, 2**53 + 1, 2**53 + 1], dtype=dtype)
    assert delta_encode(signal, threshold=0.5).ravel().tolist() == [0, 1, 0]


def test_a_change_of_a_flag_is_a_change() -> None:
    """True and false are one apart."""
    signal = np.array([False, True, True, False])
    assert delta_encode(signal, threshold=0.5).ravel().tolist() == [0, 1, 0, 1]


@pytest.mark.parametrize("dtype", [*INTEGERS, "float32", "float64"])
def test_a_larger_value_of_every_type_fires_earlier(dtype: str) -> None:
    """The order holds over the whole range, and values up to zero stay silent."""
    highest = int(np.iinfo(dtype).max) if dtype in INTEGERS else 1000
    lowest = int(np.iinfo(dtype).min) if dtype in INTEGERS else -1000
    signal = np.array([1, highest, 0, highest // 2, lowest], dtype=dtype)
    spikes = rank_order_encode(signal, T=5)
    assert np.argwhere(spikes).tolist() == [[0, 1], [1, 3], [2, 0]]


def test_a_set_flag_fires_before_an_unset_one() -> None:
    """Only the set flag spikes, in the first step."""
    spikes = rank_order_encode(np.array([False, True]), T=2)
    assert spikes.tolist() == [[0, 1], [0, 0]]
