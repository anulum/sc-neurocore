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
