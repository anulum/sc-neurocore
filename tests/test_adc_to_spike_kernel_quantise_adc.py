# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestQuantiseAdc from former test_adc_to_spike_kernel.py

"""Focused suite: TestQuantiseAdc from former test_adc_to_spike_kernel.py."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sc_neurocore.sensors.adc_to_spike_kernel import (
    ADCSpikeWindowConfig,
    quantise_adc,
)


class TestQuantiseAdc:
    """Sample centring and Q-format conversion across the three width regimes."""

    def test_equal_width_signed_identity(self) -> None:
        """Signed samples with matching ADC/Q widths preserve two's-complement codes."""
        cfg = ADCSpikeWindowConfig(adc_width=16, q_int=8, q_frac=8, signed_input=True)
        assert quantise_adc(0, cfg) == 0
        assert quantise_adc(1, cfg) == 1
        assert quantise_adc((1 << 16) - 1, cfg) == -1  # two's-complement -1

    def test_offset_binary_centres_mid_scale(self) -> None:
        """Offset-binary input recentres mid-scale to zero before Q conversion."""
        cfg = ADCSpikeWindowConfig(adc_width=16, q_int=8, q_frac=8, signed_input=False)
        assert quantise_adc(1 << 15, cfg) == 0  # mid-scale -> zero
        assert quantise_adc(0, cfg) == -(1 << 15)  # bottom -> most negative

    def test_up_shift_when_q_total_exceeds_adc_width(self) -> None:
        """Narrow ADC samples are left-shifted into the wider Q-format."""
        cfg = ADCSpikeWindowConfig(adc_width=12, q_int=8, q_frac=8, signed_input=True)
        # centred 1 -> 1 << (16 - 12) = 16.
        assert quantise_adc(1, cfg) == 16

    def test_round_down_signed_both_directions(self) -> None:
        """Wide ADC samples use sign-aware half-offset rounding before down-shift."""
        cfg = ADCSpikeWindowConfig(adc_width=20, q_int=8, q_frac=8, signed_input=True)
        # positive: (16 + 8) >> 4 = 1; negative centred -16 -> (-16 - 8) >> 4 = -2.
        assert quantise_adc(16, cfg) == 1
        assert quantise_adc((1 << 20) - 16, cfg) == -2

    def test_saturates_to_q_bounds(self) -> None:
        """Quantisation clamps samples that exceed the configured Q-format range."""
        cfg = ADCSpikeWindowConfig(adc_width=16, q_int=4, q_frac=4, signed_input=True)
        # Large positive sample round-down still exceeds Q4.4 max -> clamp to q_max.
        assert quantise_adc((1 << 15) - 1, cfg) == cfg.q_max
        assert quantise_adc(1 << 15, cfg) == cfg.q_min

    @pytest.mark.parametrize("signed", [True, False], ids=["two's complement", "offset binary"])
    @pytest.mark.parametrize("kind", [np.int8, np.int16, np.int32, np.uint8, np.uint16])
    def test_narrow_numpy_integers_count_by_their_value(self, kind: Any, signed: bool) -> None:
        """A field read from an array and a sample of the converter's own type do not overflow."""
        plain = ADCSpikeWindowConfig(signed_input=signed)
        narrow = ADCSpikeWindowConfig(kind(16), kind(8), kind(8), kind(8), signed, kind(100))
        assert (narrow.q_min, narrow.q_max) == (plain.q_min, plain.q_max)
        for sample in (0, 100, 32767, 40000, 65535):
            expected = quantise_adc(sample, plain)
            assert quantise_adc(sample, narrow) == expected
            of_the_converter: Any = np.uint16(sample)
            assert quantise_adc(of_the_converter, narrow) == expected
