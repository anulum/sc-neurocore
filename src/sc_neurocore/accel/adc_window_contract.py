# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — contract of the ADC-to-spike window encoder

"""What every backend of the ADC-to-spike window encoder accepts, and the call of its C interface.

The Python floor counts with integers of any size, the compiled kernels with 64 bits, and the results are 32-bit
arrays. Within the bounds of :func:`check_adc_window_contract` and on the samples of :func:`adc_window_samples` no
step of a compiled kernel leaves its 64 bits and no result its 32, so all backends return the same arrays.
"""

from __future__ import annotations

import ctypes
import operator
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

from sc_neurocore.accel.integer_codes import integer_codes

#: Widest converter whose centred samples and rounding offsets fit a signed 64-bit integer.
MAX_ADC_WIDTH = 62

#: Width of the integer that holds a window code or a spike count.
RESULT_BITS = 32

#: C signature of ``adc_to_spike_windows_c`` in the Go and the Mojo library.
ADC_WINDOW_ARGTYPES: tuple[Any, ...] = (*[ctypes.c_int64] * 7, *[ctypes.c_void_p] * 4)


def check_adc_window_contract(
    adc_width: int, q_int: int, q_frac: int, decimation: int, threshold_q: int
) -> None:
    """Refuse parameters for which the backends would not return the same arrays.

    A parameter that is no integer, such as 16.0, is a :class:`TypeError`.

    Parameters
    ----------
    adc_width : int
        Raw ADC sample width in bits.
    q_int : int
        Q-format integer bits.
    q_frac : int
        Q-format fractional bits.
    decimation : int
        Number of ADC samples averaged into one spike window.
    threshold_q : int
        Q-format magnitude that emits one spike.

    Raises
    ------
    ValueError
        If a parameter is out of its range.
    """
    adc_width, q_int, q_frac, decimation, threshold_q = map(
        operator.index, (adc_width, q_int, q_frac, decimation, threshold_q)
    )
    q_total = q_int + q_frac
    if adc_width <= 1:
        raise ValueError("adc_width must be greater than one")
    if adc_width > MAX_ADC_WIDTH:
        raise ValueError(f"adc_width must be at most {MAX_ADC_WIDTH}")
    if q_int <= 0 or q_frac < 0:
        raise ValueError("Q-format needs positive integer bits and non-negative fraction bits")
    if q_total > RESULT_BITS:
        raise ValueError(f"Q-format codes are {RESULT_BITS}-bit: q_int + q_frac must not exceed it")
    if decimation <= 0:
        raise ValueError("decimation must be positive")
    if threshold_q <= 0:
        raise ValueError("threshold_q must be positive")
    if q_total == RESULT_BITS and threshold_q == 1:
        raise ValueError(
            f"threshold_q must be at least 2 with {RESULT_BITS}-bit codes: "
            "the spike count of a full-scale negative window does not fit otherwise"
        )


def adc_window_arguments(
    adc_width: int, q_int: int, q_frac: int, decimation: int, signed_input: int, threshold_q: int
) -> tuple[int, int, int, int, int, int]:
    """Check the parameters and return them in the order in which every kernel takes them.

    Parameters
    ----------
    adc_width : int
        Raw ADC sample width in bits.
    q_int : int
        Q-format integer bits.
    q_frac : int
        Q-format fractional bits.
    decimation : int
        Number of ADC samples averaged into one spike window.
    signed_input : int
        ``0`` for offset-binary samples, anything else for two's complement.
    threshold_q : int
        Q-format magnitude that emits one spike.

    Returns
    -------
    tuple[int, int, int, int, int, int]
        The parameters as plain integers. A threshold that no code of the format reaches is returned as the smallest
        such threshold: it gives the same spike counts and fits 64 bits.
    """
    check_adc_window_contract(adc_width, q_int, q_frac, decimation, threshold_q)
    unreachable = (1 << (operator.index(q_int) + operator.index(q_frac) - 1)) + 1
    return (
        operator.index(adc_width),
        operator.index(q_int),
        operator.index(q_frac),
        operator.index(decimation),
        1 if signed_input else 0,
        min(operator.index(threshold_q), unreachable),
    )


def adc_window_samples(
    samples: npt.ArrayLike, adc_width: int, signed_input: int
) -> npt.NDArray[np.int64]:
    """Return the samples as 64-bit integers that every backend quantises alike.

    An offset-binary sample beyond its converter saturates. It is moved to the first value that does so before a
    kernel centres it, because centring a value near the 64-bit limits would wrap.

    Parameters
    ----------
    samples : npt.ArrayLike
        Raw ADC samples.
    adc_width : int
        Raw ADC sample width in bits.
    signed_input : int
        ``0`` for offset-binary samples, anything else for two's complement.

    Returns
    -------
    npt.NDArray[np.int64]
        The samples in one row, ``int64``.
    """
    codes = integer_codes(samples, np.int64, "ADC samples")
    return codes if signed_input else np.clip(codes, 0, 1 << operator.index(adc_width))


def encode_adc_windows(
    kernel: Callable[..., int],
    samples: npt.ArrayLike,
    adc_width: int,
    q_int: int,
    q_frac: int,
    decimation: int,
    signed_input: int,
    threshold_q: int,
) -> dict[str, npt.NDArray[Any]]:
    """Encode ADC samples into spike windows through a compiled kernel.

    Parameters
    ----------
    kernel : Callable[..., int]
        ``adc_to_spike_windows_c`` of the Go or the Mojo library.
    samples : npt.ArrayLike
        Raw ADC samples.
    adc_width : int
        Raw ADC sample width in bits.
    q_int : int
        Q-format integer bits.
    q_frac : int
        Q-format fractional bits.
    decimation : int
        Number of ADC samples averaged into one spike window.
    signed_input : int
        ``1`` for two's-complement samples, ``0`` for offset binary.
    threshold_q : int
        Q-format magnitude that emits one spike.

    Returns
    -------
    dict[str, npt.NDArray[Any]]
        ``window_values_q``, ``spike_counts`` and ``polarities``, one entry per completed window.

    Raises
    ------
    ValueError
        If fewer than ``decimation`` samples are given.
    """
    arguments = adc_window_arguments(
        adc_width, q_int, q_frac, decimation, signed_input, threshold_q
    )
    codes = adc_window_samples(samples, adc_width, signed_input)
    n_windows = codes.size // arguments[3]
    window_values: npt.NDArray[np.int32] = np.empty(n_windows, dtype=np.int32)
    spike_counts: npt.NDArray[np.int32] = np.empty(n_windows, dtype=np.int32)
    polarities: npt.NDArray[np.uint8] = np.empty(n_windows, dtype=np.uint8)
    status = kernel(
        n_windows,
        *arguments,
        codes.ctypes.data,
        window_values.ctypes.data,
        spike_counts.ctypes.data,
        polarities.ctypes.data,
    )
    if status != 0:
        # The parameters are within the contract, so the kernel can only refuse a run without a window.
        raise ValueError(f"need at least decimation={decimation} samples, got {codes.size}")
    return {
        "window_values_q": window_values,
        "spike_counts": spike_counts,
        "polarities": polarities.astype(np.bool_),
    }


__all__ = [
    "ADC_WINDOW_ARGTYPES",
    "MAX_ADC_WIDTH",
    "RESULT_BITS",
    "adc_window_arguments",
    "adc_window_samples",
    "check_adc_window_contract",
    "encode_adc_windows",
]
