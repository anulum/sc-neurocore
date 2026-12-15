# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestFixedPointQuantizationGuards from former test_quantisation_pipeline.py

"""Focused suite: TestFixedPointQuantizationGuards from former test_quantisation_pipeline.py."""

from __future__ import annotations

from typing import Any, cast
import warnings

import numpy as np
import pytest


class TestFixedPointQuantizationGuards:
    """Fail-closed branches in the fixed-point quantisation backend."""

    def test_coerce_q_format_rejects_non_format_type(self) -> None:
        """A value that is no Q format is rejected."""
        from sc_neurocore.compiler.fixed_point_quantization import _coerce_q_format

        with pytest.raises(TypeError, match="Expected QFormat or Q-format string"):
            _coerce_q_format(cast(Any, 123))

    def test_quantize_weights_rejects_block_floating_string(self) -> None:
        """Quantising refuses a block-floating format."""
        from sc_neurocore.compiler.fixed_point_quantization import quantize_weights as qw

        with pytest.raises(ValueError, match="quantize_block_floating"):
            qw(np.array([0.5]), fmt="BFP16E3X32")

    def test_dequantize_weights_rejects_block_floating_string(self) -> None:
        """Dequantising refuses a block-floating format."""
        from sc_neurocore.compiler.fixed_point_quantization import (
            dequantize_weights as dqw,
        )

        with pytest.raises(ValueError, match="dequantize_block_floating"):
            dqw(np.array([1]), fmt="BFP16E3X32")

    def test_mixed_precision_scale_must_stay_finite(self) -> None:
        """A near-denormal weight whose per-tensor scale overflows is rejected."""
        from sc_neurocore.compiler.fixed_point_quantization import quantize_weights as qw
        from sc_neurocore.compiler.quantizer import QFormatMixed

        # A near-denormal weight makes the per-tensor scale overflow to inf.
        with pytest.raises(ValueError, match="per-tensor scale must be finite"):
            qw(np.array([1e-308]), fmt=QFormatMixed(scale_per_tensor=True))

    def test_quantization_error_rejects_mixed_format(self) -> None:
        """The error report refuses a mixed-precision format."""
        from sc_neurocore.compiler.fixed_point_quantization import quantization_error
        from sc_neurocore.compiler.quantizer import QFormatMixed

        with pytest.raises(TypeError, match="not QFormatMixed"):
            quantization_error(np.array([0.5, 0.3]), fmt=cast(Any, QFormatMixed()))

    @pytest.mark.parametrize("rounding", ["nearest", "floor", "stochastic"])
    def test_unclipped_huge_weights_saturate_without_int64_sign_flip(self, rounding: str) -> None:
        """Unclipped extreme positive/negative weights saturate cleanly without warnings."""
        from sc_neurocore.compiler.fixed_point_quantization import quantize_weights as qw

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            if rounding == "stochastic":
                q = qw(
                    np.array([1e20, -1e20, 0.5], dtype=np.float64),
                    fmt="Q8.8",
                    rounding=rounding,
                    clip=False,
                    rng=7,
                )
            else:
                q = qw(
                    np.array([1e20, -1e20, 0.5], dtype=np.float64),
                    fmt="Q8.8",
                    rounding=rounding,
                    clip=False,
                )
        assert isinstance(q, np.ndarray)
        assert not caught
        assert int(q[0]) == 32767
        assert int(q[1]) == -32768
        assert int(q[2]) == 128

    def test_stochastic_rounding_supports_deterministic_rng_and_rejects_invalid_rng(
        self,
    ) -> None:
        """Stochastic rounding replays identically from an explicit seed or Generator."""
        from sc_neurocore.compiler.fixed_point_quantization import quantize_weights as qw
        from sc_neurocore.compiler.quantizer import QFormatMixed

        values = np.full(64, 128.5 / 256.0, dtype=np.float64)
        q_seed_a = qw(values, fmt="Q8.8", rounding="stochastic", rng=123)
        q_seed_b = qw(values, fmt="Q8.8", rounding="stochastic", rng=123)
        q_gen = qw(
            values,
            fmt="Q8.8",
            rounding="stochastic",
            rng=np.random.default_rng(123),
        )
        assert isinstance(q_seed_a, np.ndarray)
        assert isinstance(q_seed_b, np.ndarray)
        assert isinstance(q_gen, np.ndarray)
        np.testing.assert_array_equal(q_seed_a, q_seed_b)
        np.testing.assert_array_equal(q_seed_a, q_gen)

        q_mixed_a, s_a = qw(values, fmt=QFormatMixed(rounding="stochastic"), rng=99)
        q_mixed_b, s_b = qw(values, fmt=QFormatMixed(rounding="stochastic"), rng=99)
        assert isinstance(q_mixed_a, np.ndarray)
        assert isinstance(q_mixed_b, np.ndarray)
        np.testing.assert_array_equal(q_mixed_a, q_mixed_b)
        assert s_a == s_b

        with pytest.raises(TypeError, match="rng must be"):
            qw(values, fmt="Q8.8", rounding="stochastic", rng=cast(Any, True))
        with pytest.raises(TypeError, match="rng must be"):
            qw(values, fmt="Q8.8", rounding="stochastic", rng=cast(Any, "bad"))

    def test_dequantize_weights_rejects_nonfinite_values_and_bool_scale(self) -> None:
        """Dequantisation rejects non-finite payloads and boolean scale flags."""
        from sc_neurocore.compiler.fixed_point_quantization import (
            dequantize_weights as dqw,
        )

        with pytest.raises(ValueError, match="quantized must contain only finite"):
            dqw(np.array([np.nan, 1.0]), fmt="Q8.8")
        with pytest.raises(ValueError, match="quantized must contain only finite"):
            dqw(np.array([np.inf]), fmt="Q8.8")
        with pytest.raises(TypeError, match="scale must be a real number"):
            dqw(np.array([1]), fmt="Q8.8", scale=cast(Any, True))
        with pytest.raises(ValueError, match="scale must be finite and positive"):
            dqw(np.array([1]), fmt="Q8.8", scale=0.0)
        with pytest.raises(ValueError, match="scale must be finite and positive"):
            dqw(np.array([1]), fmt="Q8.8", scale=float("inf"))

    def test_dequantize_alias_qformat_and_unscaled_mixed_clip(self) -> None:
        """Dequantise alias, direct QFormat objects, and unscaled mixed clipping work."""
        from sc_neurocore.compiler.fixed_point_quantization import (
            dequantize,
            quantize_weights as qw,
        )
        from sc_neurocore.compiler.q_format import QFormat, QFormatMixed

        q_direct = qw(np.array([0.5, -0.5]), fmt=QFormat(8, 8))
        assert isinstance(q_direct, np.ndarray)
        np.testing.assert_allclose(dequantize(q_direct, fmt=QFormat(8, 8)), [0.5, -0.5])

        q_unscaled, scale = qw(
            np.array([200.0, -200.0]),
            fmt=QFormatMixed(scale_per_tensor=False),
            clip=True,
        )
        assert isinstance(q_unscaled, np.ndarray)
        assert scale == 1.0
        np.testing.assert_array_equal(q_unscaled, [32767, -32768])

    @pytest.mark.parametrize(
        ("fmt", "weights", "expected_codes"),
        [
            ("Q1.63", [0.75, -0.75], [6917529027641081856, -6917529027641081856]),
            (
                "Q64.0",
                [float(3 * (1 << 61)), -float(3 * (1 << 61))],
                [6917529027641081856, -6917529027641081856],
            ),
            (
                "Q32.32",
                [1_500_000_000.0, -1_500_000_000.0],
                [6442450944000000000, -6442450944000000000],
            ),
        ],
    )
    @pytest.mark.parametrize("rounding", ["nearest", "floor", "stochastic"])
    @pytest.mark.parametrize("clip", [False, True])
    def test_valid_signed_64bit_formats_preserve_full_int64_range(
        self,
        fmt: str,
        weights: list[float],
        expected_codes: list[int],
        rounding: str,
        clip: bool,
    ) -> None:
        """Signed 64-bit Q-formats preserve exact codes above 2^62 under errstate raise."""
        from sc_neurocore.compiler.fixed_point_quantization import (
            dequantize_weights as dqw,
            quantize_weights as qw,
        )

        arr = np.array(weights, dtype=np.float64)
        with np.errstate(all="raise"):
            q = qw(arr, fmt=fmt, rounding=rounding, clip=clip, rng=17)
            assert isinstance(q, np.ndarray)
            assert q.dtype == np.int64
            np.testing.assert_array_equal(q, np.array(expected_codes, dtype=np.int64))
            recovered = dqw(q, fmt=fmt)
            np.testing.assert_allclose(recovered, arr, rtol=0.0, atol=0.0)

    def test_q1_63_endpoints_saturate_cleanly_without_overflow(self) -> None:
        """Q1.63 endpoints +/-1.0 map cleanly to [INT64_MAX, INT64_MIN] under errstate raise."""
        from sc_neurocore.compiler.fixed_point_quantization import quantize_weights as qw

        with np.errstate(all="raise"):
            q = qw(np.array([1.0, -1.0], dtype=np.float64), fmt="Q1.63", clip=True)
        assert isinstance(q, np.ndarray)
        assert int(q[0]) == (1 << 63) - 1
        assert int(q[1]) == -(1 << 63)

    def test_q_weights_to_sc_probabilities_rejects_out_of_range_and_nonfinite(
        self,
    ) -> None:
        """SC probability conversion refuses non-finite or out-of-range fixed-point codes."""
        from sc_neurocore.compiler.fixed_point_quantization import (
            q_weights_to_sc_probabilities,
        )

        with pytest.raises(ValueError, match="quantized must contain only finite"):
            q_weights_to_sc_probabilities(np.array([np.nan]), fmt="Q8.8")
        with pytest.raises(ValueError, match="within \\[-32768, 32767\\]"):
            q_weights_to_sc_probabilities(np.array([32768]), fmt="Q8.8")
        with pytest.raises(ValueError, match="within \\[-32768, 32767\\]"):
            q_weights_to_sc_probabilities(np.array([-32769]), fmt="Q8.8")
        # Codes held as binary64 take the float path, which has its own range check.
        for outside in (32768.0, -32769.0):
            with pytest.raises(ValueError, match="within \\[-32768, 32767\\]"):
                q_weights_to_sc_probabilities(np.array([0.0, outside]), fmt="Q8.8")
        inside = q_weights_to_sc_probabilities(np.array([-32768.0, 32767.0]), fmt="Q8.8")
        assert inside.tolist() == [0.0, 1.0]

    def test_quantization_error_rejects_empty_and_handles_zero_signal_without_warning(
        self,
    ) -> None:
        """Empty weights fail cleanly and exact all-zero weights give finite 0 dB SNR."""
        from sc_neurocore.compiler.fixed_point_quantization import quantization_error

        with pytest.raises(ValueError, match="weights must not be empty"):
            quantization_error(np.array([], dtype=np.float64), fmt="Q8.8")

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            stats = quantization_error(np.zeros(8, dtype=np.float64), fmt="Q8.8")
        assert not caught
        assert stats["max_abs_error"] == 0.0
        assert stats["mean_abs_error"] == 0.0
        assert stats["rmse"] == 0.0
        assert stats["snr_db"] == 0.0

        s1 = quantization_error(
            np.full(32, 128.5 / 256.0), fmt="Q8.8", rounding="stochastic", rng=11
        )
        s2 = quantization_error(
            np.full(32, 128.5 / 256.0), fmt="Q8.8", rounding="stochastic", rng=11
        )
        assert s1 == s2


@pytest.mark.parametrize("width", [54, 55, 56, 63, 64])
def test_probability_conversion_preserves_boundary_codes(width: int) -> None:
    """Compare integer limits before any binary64 conversion can merge adjacent codes."""
    from sc_neurocore.compiler.quantizer import QFormat, q_weights_to_sc_probabilities

    fmt = QFormat(1, width - 1)
    limit = 1 << (width - 1)
    for value in (limit, -limit - 1, float(limit)):
        with pytest.raises(ValueError, match="within"):
            q_weights_to_sc_probabilities(np.array([value]), fmt)
    codes = np.array([-limit, -limit + 1, limit - 1], dtype=np.int64)
    actual = q_weights_to_sc_probabilities(codes, fmt)
    np.testing.assert_array_equal(actual, [0.0, 1 / (2 * limit - 1), 1.0])


@pytest.mark.parametrize("rounding", ["nearest", "floor", "stochastic"])
def test_wide_clipping_keeps_the_last_code(rounding: str) -> None:
    """Saturating to an integer endpoint differs from clipping to the last host float."""
    from sc_neurocore.compiler.quantizer import QFormat, QFormatMixed, quantize_weights

    fmt = QFormat(1, 63)
    mixed = QFormatMixed(fmt, fmt, scale_per_tensor=False)
    inputs = np.array([np.nextafter(1.0, 0.0), 1.0, 2.0, -2.0])
    expected = [(1 << 63) - 1024, (1 << 63) - 1, (1 << 63) - 1, -(1 << 63)]
    with np.errstate(all="raise"):
        direct = quantize_weights(inputs, fmt, rounding=rounding, rng=1)
        result = quantize_weights(inputs, mixed, rounding=rounding, rng=1)
    assert isinstance(result, tuple)
    np.testing.assert_array_equal(direct, expected)
    np.testing.assert_array_equal(result[0], expected)


def test_scalar_and_object_codes_preserve_shape_and_range() -> None:
    """Keep exact Python and NumPy codes including the code above the negative rail."""
    from sc_neurocore.compiler.quantizer import q_weights_to_sc_probabilities

    limit = 1 << 63
    scalar = q_weights_to_sc_probabilities(np.array(-limit + 1), "Q1.63")
    assert isinstance(scalar, np.ndarray) and scalar.shape == ()
    assert scalar.item() == 1 / (2 * limit - 1)
    codes = np.array([[np.int64(-limit + 1), limit - 1, "0"]], dtype=object)
    np.testing.assert_array_equal(
        q_weights_to_sc_probabilities(codes, "Q1.63"), [[scalar.item(), 1.0, 0.5]]
    )
    with pytest.raises(ValueError, match="within"):
        q_weights_to_sc_probabilities(np.array([float(limit)]), "Q1.63")
    with pytest.raises(ValueError, match="within"):
        q_weights_to_sc_probabilities(np.array([limit], dtype=np.uint64), "Q1.63")
