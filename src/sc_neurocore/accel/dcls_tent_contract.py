# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — contract of the learnable-delay tent kernel

"""What every backend of the DCLS-max tent kernel accepts, and the call of its C interface.

The kernels read one byte for each spike flag and signed 16-bit Q8.8 words. :func:`dcls_tent_batch` refuses numbers and
shapes for which a backend would compute with other words, so that all of them return the same arrays.
"""

from __future__ import annotations

import ctypes
import operator
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

from sc_neurocore.accel.integer_codes import integer_codes

#: C signature of ``dcls_max_forward_batch_q88_c`` in the Go and the Mojo library.
DCLS_TENT_ARGTYPES: tuple[Any, ...] = (*[ctypes.c_int64] * 2, *[ctypes.c_void_p] * 9)


def spike_flags(spikes: npt.ArrayLike) -> npt.NDArray[np.uint8]:
    """Return one flag for each tap; any entry other than zero marks an active tap.

    Parameters
    ----------
    spikes : npt.ArrayLike
        Numbers of any type and shape.

    Returns
    -------
    npt.NDArray[np.uint8]
        The flags in row-major order.
    """
    given = np.asarray(spikes)
    flags = given if given.dtype == np.uint8 else (given != 0).astype(np.uint8)
    return np.ascontiguousarray(flags).reshape(-1)


def q88_words(values: npt.ArrayLike, name: str) -> npt.NDArray[np.int16]:
    """Return numbers as the signed 16-bit words that every backend computes with.

    A :class:`ValueError` says when one of them is no such word.

    Parameters
    ----------
    values : npt.ArrayLike
        Whole numbers of any type and shape.
    name : str
        What the numbers are, for the refusal.

    Returns
    -------
    npt.NDArray[np.int16]
        The words in row-major order.
    """
    return integer_codes(values, np.int16, f"DCLS {name} (signed Q8.8 words)")


def dcls_tent_batch(
    spikes: npt.ArrayLike,
    weights_q88: npt.ArrayLike,
    centres_q88: npt.ArrayLike,
    sigmas_q88: npt.ArrayLike,
    n_taps: int,
) -> tuple[
    npt.NDArray[np.uint8], npt.NDArray[np.int16], npt.NDArray[np.int16], npt.NDArray[np.int16]
]:
    """Check the words and the shapes of one batch.

    Parameters
    ----------
    spikes : npt.ArrayLike
        ``n_channels * n_taps`` spike flags, row-major per channel.
    weights_q88 : npt.ArrayLike
        ``n_channels * n_taps`` Q8.8 weights, row-major per channel.
    centres_q88 : npt.ArrayLike
        One tent centre for each channel.
    sigmas_q88 : npt.ArrayLike
        One tent half-width for each channel.
    n_taps : int
        Number of delay taps per channel.

    Returns
    -------
    tuple[npt.NDArray[np.uint8], npt.NDArray[np.int16], npt.NDArray[np.int16], npt.NDArray[np.int16]]
        The flags, the weights, the centres and the half-widths.

    Raises
    ------
    ValueError
        If shapes are inconsistent, a weight, a centre or a half-width is no signed Q8.8 word, or a half-width is not
        positive.
    """
    flags = spike_flags(spikes)
    weights = q88_words(weights_q88, "weights")
    centres = q88_words(centres_q88, "centres")
    sigmas = q88_words(sigmas_q88, "sigmas")
    if n_taps <= 0:
        raise ValueError(f"n_taps must be positive, got {n_taps}")
    if centres.size != sigmas.size:
        raise ValueError(f"centres/sigmas length mismatch: {centres.size} vs {sigmas.size}")
    if centres.size == 0:
        raise ValueError("DCLS batch requires at least one output channel")
    expected = centres.size * operator.index(n_taps)
    if flags.size != expected or weights.size != expected:
        raise ValueError(
            "DCLS batch spike/weight length must be n_channels * n_taps "
            f"({expected}): spikes={flags.size}, weights={weights.size}"
        )
    if np.any(sigmas <= 0):
        raise ValueError("every DCLS sigma must be positive")
    return flags, weights, centres, sigmas


def dcls_tent_buffers(n_channels: int) -> dict[str, npt.NDArray[Any]]:
    """Return the arrays that a kernel fills, in the order of its arguments.

    Parameters
    ----------
    n_channels : int
        Number of output channels.

    Returns
    -------
    dict[str, npt.NDArray[Any]]
        ``outputs_q88``, ``accumulators_q16_16``, ``overflow``, ``active_tap_counts`` and ``max_gates_q88``.
    """
    return {
        "outputs_q88": np.empty(n_channels, dtype=np.int16),
        "accumulators_q16_16": np.empty(n_channels, dtype=np.int32),
        "overflow": np.empty(n_channels, dtype=np.bool_),
        "active_tap_counts": np.empty(n_channels, dtype=np.int64),
        "max_gates_q88": np.empty(n_channels, dtype=np.int16),
    }


def contract_dcls_tent(
    kernel: Callable[..., int],
    spikes: npt.ArrayLike,
    weights_q88: npt.ArrayLike,
    centres_q88: npt.ArrayLike,
    sigmas_q88: npt.ArrayLike,
    n_taps: int,
) -> dict[str, npt.NDArray[Any]]:
    """Contract one batch through a compiled kernel.

    Parameters
    ----------
    kernel : Callable[..., int]
        ``dcls_max_forward_batch_q88_c`` of the Go or the Mojo library.
    spikes : npt.ArrayLike
        ``n_channels * n_taps`` spike flags, row-major per channel.
    weights_q88 : npt.ArrayLike
        ``n_channels * n_taps`` Q8.8 weights, row-major per channel.
    centres_q88 : npt.ArrayLike
        One tent centre for each channel.
    sigmas_q88 : npt.ArrayLike
        One tent half-width for each channel.
    n_taps : int
        Number of delay taps per channel.

    Returns
    -------
    dict[str, npt.NDArray[Any]]
        The filled arrays of :func:`dcls_tent_buffers`.

    Raises
    ------
    RuntimeError
        If the kernel declines the checked batch.
    """
    batch = dcls_tent_batch(spikes, weights_q88, centres_q88, sigmas_q88, n_taps)
    n_channels = batch[2].size
    buffers = dcls_tent_buffers(n_channels)
    arrays: list[npt.NDArray[Any]] = [*batch, *buffers.values()]
    addresses = [array.ctypes.data for array in arrays]
    status = kernel(n_channels, operator.index(n_taps), *addresses)
    if status != 0:
        raise RuntimeError(f"the DCLS library declined a checked batch: status {status}")
    return buffers


__all__ = [
    "DCLS_TENT_ARGTYPES",
    "contract_dcls_tent",
    "dcls_tent_batch",
    "dcls_tent_buffers",
    "q88_words",
    "spike_flags",
]
