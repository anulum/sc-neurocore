# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the input range of latency_encode

"""Tests of values outside the unit interval in ``latency_encode``."""

from __future__ import annotations

import numpy as np
import pytest
from sc_neurocore.datasets.encoding import (
    latency_encode,
)


class TestLatencyEncodeStrict:
    """Values outside the unit interval are refused, or clipped on request."""

    def test_strict_default_raises_on_value_above_one(self) -> None:
        """By default a value above 1 is rejected."""
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            latency_encode(np.array([0.5, 1.5]), T=50)

    def test_strict_default_raises_on_negative_value(self) -> None:
        """By default a negative value is rejected."""
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            latency_encode(np.array([-0.1, 0.5]), T=50)

    def test_strict_false_keeps_legacy_silent_clip(self) -> None:
        """With strict off, values are clipped as before."""
        # Above-1 values fold to spike-time 0 (clip on the resulting
        # spike_time after multiplying by tau*(1-v))
        spikes = latency_encode(np.array([1.5, 0.0]), T=10, tau=5.0, strict=False)
        assert spikes.shape == (10, 2)
        # value=1.5 → spike_time = 5*(1-1.5) = -2.5 → clipped to 0
        assert bool(spikes[0, 0])
        # value=0 → spike_time = 5 → fires at index 5
        assert bool(spikes[5, 1])

    def test_strict_default_accepts_boundary_values(self) -> None:
        """Values of 0 and 1 are accepted."""
        spikes = latency_encode(np.array([0.0, 1.0]), T=10, tau=5.0)
        assert spikes.shape == (10, 2)

    def test_strict_default_accepts_interior_values(self) -> None:
        """Interior values are encoded by latency."""
        spikes = latency_encode(np.array([0.25, 0.75]), T=20, tau=4.0)
        assert spikes.shape == (20, 2)
        # 0.75 should fire earlier than 0.25
        first_a = int(np.argmax(spikes[:, 0]))
        first_b = int(np.argmax(spikes[:, 1]))
        assert first_b < first_a

    @pytest.mark.parametrize("values", [[np.nan], [0.5, np.nan], [np.nan, 0.5]])
    def test_nan_is_refused_in_both_modes(self, values: list[float]) -> None:
        """NaN lies on no side of the interval, so clipping has no step for it."""
        with pytest.raises(ValueError, match=r"\[0, 1\] when strict=True; got min=nan"):
            latency_encode(values, T=10)
        with pytest.raises(ValueError, match="a spike time is NaN"):
            latency_encode(values, T=10, strict=False)

    @pytest.mark.filterwarnings("ignore:invalid value encountered in multiply:RuntimeWarning")
    @pytest.mark.parametrize("tau", [float("nan"), float("inf")])
    def test_a_time_constant_without_a_spike_time_is_refused(self, tau: float) -> None:
        """The largest value has no spike time when ``tau`` is NaN or infinite."""
        with pytest.raises(ValueError, match="a spike time is NaN"):
            latency_encode([1.0], T=10, tau=tau)

    @pytest.mark.parametrize("strict", [True, False])
    def test_no_values_give_an_empty_raster(self, strict: bool) -> None:
        """Without values no value lies outside the interval."""
        spikes = latency_encode([], T=10, strict=strict)
        assert spikes.shape == (10, 0) and spikes.dtype == np.bool_
