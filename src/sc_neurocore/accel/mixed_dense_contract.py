# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — contract of the mixed-precision dense kernel

"""What every backend of the Q8.8 × Q16.16 dense kernel accepts, and the call of its C interface.

The kernels read 16-bit weights and 32-bit inputs and add their products in 64 bits. :func:`mixed_dense_codes` refuses
numbers and shapes for which a backend would compute with other codes or leave the 64 bits, so that all of them return
the same arrays.
"""

from __future__ import annotations

import ctypes
import operator
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

from sc_neurocore.accel.integer_codes import integer_codes

_I64_MAX = (1 << 63) - 1

#: C signature of ``mixed_dense_forward_batch_q88_q1616_c`` in the Go and the Mojo library.
MIXED_DENSE_ARGTYPES: tuple[Any, ...] = (*[ctypes.c_int64] * 3, *[ctypes.c_void_p] * 5)


def _magnitude(codes: npt.NDArray[np.signedinteger[Any]]) -> int:
    """Return the largest absolute value of a non-empty array; the lowest code has no positive twin."""
    return max(abs(int(codes.min())), abs(int(codes.max())))


def mixed_dense_codes(
    weights_q88: npt.ArrayLike, inputs_q1616: npt.ArrayLike, n_outputs: int, n_inputs: int
) -> tuple[npt.NDArray[np.int16], npt.NDArray[np.int32]]:
    """Check the shapes, the codes and the bound of the sums of one batch.

    Parameters
    ----------
    weights_q88 : npt.ArrayLike
        Row-major ``n_outputs * n_inputs`` Q8.8 weight codes.
    inputs_q1616 : npt.ArrayLike
        Row-major ``n_batch * n_inputs`` Q16.16 input codes.
    n_outputs : int
        Number of dense output channels.
    n_inputs : int
        Number of dense input channels.

    Returns
    -------
    tuple[npt.NDArray[np.int16], npt.NDArray[np.int32]]
        The weights and the inputs, each in one row.

    Raises
    ------
    ValueError
        If the shapes are inconsistent, a number is not a code of its format or a sum can exceed 64 bits.
    """
    if n_outputs <= 0 or n_inputs <= 0:
        raise ValueError(f"n_outputs and n_inputs must be positive, got {n_outputs}, {n_inputs}")
    weights = integer_codes(weights_q88, np.int16, "Q8.8 weights")
    inputs = integer_codes(inputs_q1616, np.int32, "Q16.16 inputs")
    rows, columns = operator.index(n_outputs), operator.index(n_inputs)
    n_weights = rows * columns
    if weights.size != n_weights:
        raise ValueError(
            f"weights length must be n_outputs * n_inputs ({n_weights}): got {weights.size}"
        )
    if inputs.size % columns != 0:
        raise ValueError(f"inputs length {inputs.size} is not a multiple of n_inputs {n_inputs}")
    if inputs.size:
        bound = _magnitude(weights) * _magnitude(inputs) * columns
        if bound > _I64_MAX:
            raise ValueError(
                "mixed-dense accumulation can exceed int64; reduce n_inputs or value range "
                f"(conservative bound {bound} > {_I64_MAX})"
            )
    return weights, inputs


def contract_mixed_dense(
    kernel: Callable[..., int],
    weights_q88: npt.ArrayLike,
    inputs_q1616: npt.ArrayLike,
    n_outputs: int,
    n_inputs: int,
) -> dict[str, npt.NDArray[Any]]:
    """Contract one batch through a compiled kernel.

    Parameters
    ----------
    kernel : Callable[..., int]
        ``mixed_dense_forward_batch_q88_q1616_c`` of the Go or the Mojo library.
    weights_q88 : npt.ArrayLike
        Row-major ``n_outputs * n_inputs`` Q8.8 weight codes.
    inputs_q1616 : npt.ArrayLike
        Row-major ``n_batch * n_inputs`` Q16.16 input codes.
    n_outputs : int
        Number of dense output channels.
    n_inputs : int
        Number of dense input channels.

    Returns
    -------
    dict[str, npt.NDArray[Any]]
        ``outputs_q1616``, ``overflow`` and ``underflow`` in one row of ``n_batch * n_outputs`` each.

    Raises
    ------
    RuntimeError
        If the kernel declines the checked batch.
    """
    weights, inputs = mixed_dense_codes(weights_q88, inputs_q1616, n_outputs, n_inputs)
    n_batch = inputs.size // operator.index(n_inputs)
    count = n_batch * operator.index(n_outputs)
    outputs: npt.NDArray[np.int32] = np.empty(count, dtype=np.int32)
    overflow: npt.NDArray[np.uint8] = np.empty(count, dtype=np.uint8)
    underflow: npt.NDArray[np.uint8] = np.empty(count, dtype=np.uint8)
    if n_batch:
        status = kernel(
            operator.index(n_outputs),
            operator.index(n_inputs),
            n_batch,
            weights.ctypes.data,
            inputs.ctypes.data,
            outputs.ctypes.data,
            overflow.ctypes.data,
            underflow.ctypes.data,
        )
        if status != 0:
            raise RuntimeError(f"the mixed-dense library declined a checked batch: status {status}")
    return {
        "outputs_q1616": outputs,
        "overflow": overflow.astype(np.bool_),
        "underflow": underflow.astype(np.bool_),
    }


__all__ = ["MIXED_DENSE_ARGTYPES", "contract_mixed_dense", "mixed_dense_codes"]
