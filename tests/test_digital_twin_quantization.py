# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestQuantization from former test_digital_twin.py

"""Focused suite: TestQuantization from former test_digital_twin.py."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.digital_twin import FPGAMismatchModel


class TestQuantization:
    """Fixed-point quantisation in the digital twin."""

    def test_q88_quantization(self) -> None:
        """Values land on the Q8.8 grid."""
        model = FPGAMismatchModel(quantization_bits=16)
        x = np.array([0.123456789, -0.987654321, 0.5])
        q = model.quantize(x)
        # Q8.8 => 256 levels per integer, step = 1/256
        step = 1.0 / 256
        for val in q:
            remainder = abs(val) % step
            assert remainder < 1e-10 or abs(remainder - step) < 1e-10

    def test_quantize_preserves_shape(self) -> None:
        """Quantisation keeps the shape."""
        model = FPGAMismatchModel()
        x = np.random.randn(5, 3)
        assert model.quantize(x).shape == (5, 3)

    def test_quantize_zero(self) -> None:
        """Zero quantises to zero."""
        model = FPGAMismatchModel()
        assert model.quantize(np.array([0.0]))[0] == 0.0

    @pytest.mark.parametrize(
        ("bits", "smallest", "largest"),
        [(16, -128.0, 127.99609375), (8, -8.0, 7.9375), (7, -8.0, 7.875), (2, -1.0, 0.5)],
    )
    def test_the_range_of_the_format_is_kept(
        self, bits: int, smallest: float, largest: float
    ) -> None:
        """Values beyond the format end at its limits, also after a variation."""
        model = FPGAMismatchModel(quantization_bits=bits, weight_cv=0.1, threshold_cv=0.1)
        far = np.array([-1e6, -300.0, 300.0, 1e6])
        expected = [smallest, smallest, largest, largest]
        assert model.quantize(far).tolist() == expected
        assert model.perturb_weights(far).tolist() == expected
        assert model.perturb_thresholds(far).tolist() == expected
