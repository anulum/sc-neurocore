# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Digital twin rounding on a signed fixed-point grid

"""Compare digital twin weights with representable hardware codes."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.compiler.precision_config import PrecisionConfig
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

    def test_narrow_integer_weights_saturate_before_scaling(self) -> None:
        """Check all signed 16-bit input values and both ends of unsigned words."""
        model = FPGAMismatchModel()
        signed = np.arange(-32768, 32768, dtype=np.int16)
        unsigned = np.array([0, 1, 128, 256, 65535], dtype=np.uint16)
        small = np.array([-128, -1, 0, 1, 127], dtype=np.int8)
        for weights in (signed, unsigned, small):
            original = weights.copy()
            expected = np.clip(weights.astype(np.float64), -128.0, 32767 / 256)
            np.testing.assert_array_equal(model.quantize(weights), expected)
            np.testing.assert_array_equal(weights, original)

    @pytest.mark.parametrize(
        ("bits", "storage"), [(16, "float16"), (32, "float32"), (54, "float64")]
    )
    def test_codes_match_the_compiler_at_ties_and_limits(self, bits: int, storage: str) -> None:
        """Keep both format endpoints and round exact halves to the even code."""
        limits = np.finfo(storage)
        scale = 1 << (bits // 2)
        values = np.array(
            [limits.min, -2.5 / scale, -1.5 / scale, 0.5 / scale, 1.5 / scale, limits.max],
            dtype=storage,
        )
        with np.errstate(over="raise", invalid="raise"):
            quantised = FPGAMismatchModel(quantization_bits=bits).quantize(values)
        compiler = PrecisionConfig(bits, bits // 2)
        codes = [int(value * scale) for value in quantised]
        assert codes == [compiler.encode(value) for value in values]
        assert codes == [-(1 << (bits - 1)), -2, -2, 0, 2, (1 << (bits - 1)) - 1]

    def test_widest_grid_keeps_adjacent_codes_distinct(self) -> None:
        """The largest representable signed word depends on the host floating point types."""
        bits = np.finfo(np.longdouble).nmant + 2
        scale = 1 << (bits // 2)
        top = (1 << (bits - 1)) - 1
        codes = [top - 1, top, top + 1]
        values = np.array(codes, dtype=np.longdouble) / scale
        model = FPGAMismatchModel(quantization_bits=bits)
        assert [int(v * scale) for v in model.quantize(values)] == [top - 1, top, top]
        upper = np.array([2 ** (bits - 1 - bits // 2)], dtype=np.float64)
        assert int(model.quantize(upper)[0] * scale) == top
        for invalid in (0, bits + 1):
            with pytest.raises(ValueError, match="quantization_bits"):
                FPGAMismatchModel(quantization_bits=invalid).quantize(values)

    def test_values_without_a_real_code_are_refused(self) -> None:
        """A non-finite or complex weight has no signed fixed-point code."""
        model = FPGAMismatchModel()
        for value in (np.nan, np.inf, -np.inf, 1 + 2j):
            with pytest.raises(ValueError, match="finite real"):
                model.quantize(np.array([value]))
