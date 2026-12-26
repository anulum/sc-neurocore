# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Mojo-backed mixed-precision dense MAC (ctypes dispatch)

r"""Python entry point for the Mojo-compiled mixed-precision dense kernel.

Build::

    cd src/sc_neurocore/accel/mojo/mixed_dense
    mojo build --emit shared-lib --target-cpu x86-64-v3 -o libmixed_dense.so mixed_dense.mojo

The ``.so`` is platform-specific and gitignored; the ``.mojo`` source is tracked.
``_HAS_MOJO_MIXED_DENSE`` is ``True`` iff the shared library is present at import
time. The integer kernel has no transcendental path, so this backend is
bit-identical to the Rust, Julia, Go and Python references.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy.typing as npt

from sc_neurocore.accel.mixed_dense_contract import MIXED_DENSE_ARGTYPES, contract_mixed_dense
from sc_neurocore.accel.mojo.isa_baseline import MOJO_TARGET_CPU
from sc_neurocore.accel.mojo.native_library import load_mojo_library
from sc_neurocore.accel.native_kernel import open_native_kernel

_KERNEL = open_native_kernel(
    Path(__file__).resolve().parent / "libmixed_dense.so",
    "mixed_dense_forward_batch_q88_q1616_c",
    MIXED_DENSE_ARGTYPES,
    build=(
        f"mojo build --emit shared-lib --target-cpu {MOJO_TARGET_CPU} "
        "-o libmixed_dense.so mixed_dense.mojo"
    ),
    load=load_mojo_library,
)
_HAS_MOJO_MIXED_DENSE = _KERNEL.available


def mixed_dense_forward_batch(
    weights_q88: npt.ArrayLike,
    inputs_q1616: npt.ArrayLike,
    n_outputs: int,
    n_inputs: int,
) -> dict[str, npt.NDArray[Any]]:
    """Contract one batch with the Mojo kernel.

    An :class:`ImportError` says when the library is not there, a :class:`ValueError` when the batch is out of the
    contract of :mod:`sc_neurocore.accel.mixed_dense_contract`.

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
    return contract_mixed_dense(_KERNEL.require(), weights_q88, inputs_q1616, n_outputs, n_inputs)


__all__ = ["mixed_dense_forward_batch"]
