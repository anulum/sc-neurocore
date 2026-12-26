# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Julia-backed mixed-precision dense MAC (juliacall dispatch)

"""Python entry point for the Julia mixed-precision Q8.8×Q16.16 dense kernel.

The integer dense MAC is exact, so the Julia backend is bit-identical to the
Rust, Go, Mojo and Python references. Julia boots lazily via ``juliacall``.
"""

from __future__ import annotations

import operator
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from sc_neurocore.accel.julia.kernel import JuliaKernel
from sc_neurocore.accel.mixed_dense_contract import mixed_dense_codes

_KERNEL = JuliaKernel(Path(__file__).resolve().parent / "mixed_dense.jl", "MixedDenseAccel")


def mixed_dense_forward_batch(
    weights_q88: npt.ArrayLike,
    inputs_q1616: npt.ArrayLike,
    n_outputs: int,
    n_inputs: int,
) -> dict[str, npt.NDArray[Any]]:
    """Contract one batch with the Julia kernel.

    An :class:`ImportError` says when Julia is not there, a :class:`ValueError` when the batch is out of the contract
    of :mod:`sc_neurocore.accel.mixed_dense_contract`.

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
    dict[str, npt.NDArray[Any]]
        Flat ``outputs_q1616``, ``overflow`` and ``underflow`` arrays of length ``n_batch * n_outputs``,
        bit-identical to the Python floor.
    """
    kernel = _KERNEL.require()
    weights, inputs = mixed_dense_codes(weights_q88, inputs_q1616, n_outputs, n_inputs)
    columns, rows = operator.index(n_inputs), operator.index(n_outputs)
    count = inputs.size // columns * rows
    outputs: npt.NDArray[np.int32] = np.empty(count, dtype=np.int32)
    overflow: npt.NDArray[np.uint8] = np.empty(count, dtype=np.uint8)
    underflow: npt.NDArray[np.uint8] = np.empty(count, dtype=np.uint8)
    kernel.mixed_dense_forward_batch_q88_q1616_b(
        weights, inputs, rows, columns, outputs, overflow, underflow
    )
    return {
        "outputs_q1616": outputs,
        "overflow": overflow.astype(np.bool_),
        "underflow": underflow.astype(np.bool_),
    }


__all__ = ["mixed_dense_forward_batch"]
