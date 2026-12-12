# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Fixed-point quantization

"""Fixed-point quantization implementation and utilities."""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any

import numpy as np

from .q_format import QFormat, QFormatMixed


def _fixed_integer_bounds(q: QFormat) -> tuple[int, int]:
    return -(1 << (q.total_bits - 1)), (1 << (q.total_bits - 1)) - 1


_INT64_MIN: int = -(1 << 63)
_INT64_MAX: int = (1 << 63) - 1
_FLOAT64_INT64_MIN: float = -float(1 << 63)
_FLOAT64_TWO_POW_63: float = float(1 << 63)


def _resolve_rng(
    rng: np.random.Generator | int | None,
) -> np.random.Generator | None:
    if rng is None:
        return None
    if isinstance(rng, np.random.Generator):
        return rng
    if type(rng) is int:
        return np.random.default_rng(rng)
    raise TypeError("rng must be None, an int seed, or a numpy.random.Generator")


def _validate_positive_scale(scale: float) -> float:
    if type(scale) is bool or not isinstance(scale, (int, float)):
        raise TypeError("scale must be a real number")
    scale_value = float(scale)
    if not math.isfinite(scale_value) or scale_value <= 0.0:
        raise ValueError("scale must be finite and positive")
    return scale_value


def _coerce_q_format(fmt: str | QFormat) -> QFormat:
    if isinstance(fmt, QFormat):
        return fmt
    if isinstance(fmt, str):
        return QFormat.from_string(fmt)
    raise TypeError(f"Expected QFormat or Q-format string, got {type(fmt)!r}")


def _finite_float_array(values: np.ndarray[Any, Any], *, label: str) -> np.ndarray[Any, Any]:
    arr = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{label} must contain only finite values")
    return arr


def _round_scaled(
    scaled: np.ndarray[Any, Any],
    rounding: str,
    *,
    rng: np.random.Generator | int | None = None,
) -> np.ndarray[Any, Any]:
    generator = _resolve_rng(rng)
    hi_mask = scaled >= _FLOAT64_TWO_POW_63
    lo_mask = scaled <= _FLOAT64_INT64_MIN
    in_range = np.where(hi_mask | lo_mask, 0.0, scaled)

    if rounding == "nearest":
        rounded = np.rint(in_range).astype(np.int64)
    elif rounding == "stochastic":
        floor = np.floor(in_range)
        probability = in_range - floor
        draws = (
            np.random.random(in_range.shape)
            if generator is None
            else generator.random(in_range.shape)
        )
        rounded = (floor + (draws < probability)).astype(np.int64)
    elif rounding == "floor":
        rounded = np.floor(in_range).astype(np.int64)
    else:
        raise ValueError(
            f"Unknown rounding mode: {rounding!r}. Use 'nearest', 'stochastic', or 'floor'."
        )

    result = np.where(hi_mask, np.int64(_INT64_MAX), rounded)
    result = np.where(lo_mask, np.int64(_INT64_MIN), result)
    return np.asarray(result, dtype=np.int64)


def _quantize_fixed_array(
    weights: np.ndarray[Any, Any],
    q: QFormat,
    *,
    rounding: str,
    clip: bool,
    rng: np.random.Generator | int | None = None,
) -> np.ndarray[Any, Any]:
    w = _finite_float_array(weights, label="weights")

    if clip:
        # Bound scaling by exact powers of two. Clamp the positive endpoint in
        # integer space so the last code survives even above binary64 precision.
        w = np.clip(w, q.min_value, -q.min_value)

    min_int, max_int = _fixed_integer_bounds(q)
    scaled = w * q.scale
    if clip and type(q) is QFormat and q.total_bits < 64 and rounding == "nearest" and rng is None:
        # Clipping a narrower signed word bounds rounding away from the int64 limits.
        quantized = np.rint(scaled).astype(np.int64)
    else:
        quantized = _round_scaled(scaled, rounding, rng=rng)
    return np.asarray(np.clip(quantized, min_int, max_int), dtype=np.int64)


def _mixed_tensor_scale(weights: np.ndarray[Any, Any], fmt: QFormatMixed) -> float:
    if not fmt.scale_per_tensor or weights.size == 0:
        return 1.0

    max_abs = float(np.max(np.abs(weights)))
    if max_abs == 0.0:
        return 1.0

    _, max_int = _fixed_integer_bounds(fmt.weight_fmt)
    return max_int / (max_abs * fmt.weight_fmt.scale)


def _quantize_mixed_precision_weights(
    weights: np.ndarray[Any, Any],
    fmt: QFormatMixed,
    *,
    rounding: str,
    clip: bool,
    rng: np.random.Generator | int | None = None,
) -> tuple[np.ndarray[Any, Any], float]:
    w = _finite_float_array(weights, label="weights")
    tensor_scale = _mixed_tensor_scale(w, fmt)
    if not math.isfinite(tensor_scale) or tensor_scale <= 0.0:
        raise ValueError("per-tensor scale must be finite and positive")

    if clip and not fmt.scale_per_tensor:
        w = np.clip(w, fmt.weight_fmt.min_value, -fmt.weight_fmt.min_value)

    min_int, max_int = _fixed_integer_bounds(fmt.weight_fmt)
    quantized = _round_scaled(
        w * fmt.weight_fmt.scale * tensor_scale,
        rounding,
        rng=rng,
    )
    return np.asarray(np.clip(quantized, min_int, max_int), dtype=np.int64), tensor_scale


def quantize_weights(
    weights: np.ndarray[Any, Any],
    fmt: str | QFormat | QFormatMixed = "Q8.8",
    rounding: str | None = None,
    clip: bool = True,
    *,
    rng: np.random.Generator | int | None = None,
) -> np.ndarray[Any, Any] | tuple[np.ndarray[Any, Any], float]:
    """Quantize float weights to fixed-point integers.

    Parameters
    ----------
    weights : np.ndarray
        Float weight matrix (any shape).
    fmt : str | QFormat | QFormatMixed
        Q-format string/object, e.g. ``"Q8.8"`` or ``QFormatMixed()``.
    rounding : str
        ``nearest`` (round half to even), ``stochastic``, or ``floor``.
    clip : bool
        If True, clip values to the representable range before quantization.
    rng : np.random.Generator | int | None
        Optional random generator or integer seed for reproducible
        stochastic rounding.
    """
    if isinstance(fmt, QFormatMixed):
        return _quantize_mixed_precision_weights(
            weights,
            fmt,
            rounding=rounding or fmt.rounding,
            clip=clip,
            rng=rng,
        )

    if isinstance(fmt, str) and fmt.upper().startswith("BFP"):
        raise ValueError(
            "Block-floating formats are supported via quantize_block_floating(); "
            "quantize_weights() is fixed-point only."
        )

    q = _coerce_q_format(fmt)
    return _quantize_fixed_array(
        weights,
        q,
        rounding=rounding or "nearest",
        clip=clip,
        rng=rng,
    )


def dequantize_weights(
    quantized: np.ndarray[Any, Any],
    fmt: str | QFormat | QFormatMixed = "Q8.8",
    scale: float = 1.0,
) -> np.ndarray[Any, Any]:
    """Convert quantized fixed-point weights back to float."""
    if isinstance(fmt, str) and fmt.upper().startswith("BFP"):
        raise ValueError("BFP formats require dequantize_block_floating().")
    scale_value = _validate_positive_scale(scale)
    q_arr = _finite_float_array(quantized, label="quantized")

    q = fmt.weight_fmt if isinstance(fmt, QFormatMixed) else _coerce_q_format(fmt)
    return np.asarray(q_arr / (q.scale * scale_value), dtype=np.float64)


def dequantize(
    quantized: np.ndarray[Any, Any],
    fmt: str | QFormat | QFormatMixed = "Q8.8",
    scale: float = 1.0,
) -> np.ndarray[Any, Any]:
    """Alias matching the mixed-precision public API."""
    return dequantize_weights(quantized, fmt=fmt, scale=scale)


def q_weights_to_sc_probabilities(
    quantized: np.ndarray[Any, Any], fmt: str | QFormat = "Q8.8"
) -> np.ndarray[Any, Any]:
    """Convert fixed-point quantized weights to SC probabilities in [0, 1]."""
    q = _coerce_q_format(fmt)
    min_int, max_int = _fixed_integer_bounds(q)
    codes = np.asarray(quantized)
    error = f"quantised values must lie within [{min_int}, {max_int}] for {q.q_label}"
    if codes.dtype.kind in "iu" and q.total_bits <= 64:
        if codes.size and (int(codes.min()) < min_int or int(codes.max()) > max_int):
            raise ValueError(error)
        # Offset in unsigned word arithmetic before conversion. Even the first
        # code above INT64_MIN must have a strictly positive probability.
        offsets = np.add(codes.astype(np.uint64), np.uint64(-min_int))
        return np.asarray(offsets / np.float64(max_int - min_int), dtype=np.float64)
    q_arr = _finite_float_array(codes, label="quantized")
    if codes.dtype.kind == "O" or (codes.dtype.kind == "f" and codes.itemsize > 8):
        # Object arrays can contain integers below INT64_MIN, and extended
        # floats can represent the final code even when binary64 cannot.
        result = np.empty_like(q_arr)
        for index, value in enumerate(codes.flat):
            if isinstance(value, np.integer):
                value = int(value)
            exact = (
                Fraction(*value.as_integer_ratio())
                if hasattr(value, "as_integer_ratio")
                else Fraction(value)
            )
            if not min_int <= exact <= max_int:
                raise ValueError(error)
            result.flat[index] = float((exact - min_int) / (max_int - min_int))
        return result
    if np.any((q_arr < min_int) | (q_arr > max_int) | (q_arr >= -min_int)):
        raise ValueError(error)
    return np.asarray((q_arr - min_int) / (max_int - min_int), dtype=np.float64)


def quantization_error(
    weights: np.ndarray[Any, Any],
    fmt: str | QFormat = "Q8.8",
    rounding: str = "nearest",
    *,
    rng: np.random.Generator | int | None = None,
) -> dict[str, float]:
    """Compute quantization error statistics."""
    w = _finite_float_array(weights, label="weights")
    if w.size == 0:
        raise ValueError("weights must not be empty")
    quantized = quantize_weights(w, fmt=fmt, rounding=rounding, rng=rng)
    if isinstance(quantized, tuple):
        raise TypeError("quantization_error expects a fixed-point QFormat, not QFormatMixed")
    recovered = dequantize_weights(quantized, fmt=fmt)
    error = w - recovered
    mae = float(np.mean(np.abs(error)))
    rmse = float(np.sqrt(np.mean(error**2)))
    signal_power = float(np.mean(w**2))
    snr = (
        0.0 if signal_power == 0.0 else float(10.0 * math.log10(signal_power / max(rmse**2, 1e-30)))
    )
    return {
        "max_abs_error": float(np.max(np.abs(error))),
        "mean_abs_error": mae,
        "rmse": rmse,
        "snr_db": snr,
    }
