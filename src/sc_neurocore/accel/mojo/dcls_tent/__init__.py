# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Mojo-backed DCLS-max Q8.8 tent kernel (ctypes dispatch)

r"""Python entry point for the Mojo-compiled DCLS-max tent kernel.

Build::

    cd src/sc_neurocore/accel/mojo/dcls_tent
    mojo build --emit shared-lib --target-cpu x86-64-v3 -o libdcls_tent.so dcls_tent.mojo

The ``.so`` is platform-specific and gitignored; the ``.mojo`` source is tracked.
``_HAS_MOJO_DCLS`` is ``True`` iff the shared library is present at import time.

The kernel is exact integer Q8.8 arithmetic with no transcendental path, so —
unlike the floating-point Mojo neuron kernels that tolerate last-ULP libm drift —
this backend is bit-identical to the Rust, Julia, Go and Python references.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy.typing as npt

from sc_neurocore.accel.dcls_tent_contract import DCLS_TENT_ARGTYPES, contract_dcls_tent
from sc_neurocore.accel.mojo.isa_baseline import MOJO_TARGET_CPU
from sc_neurocore.accel.mojo.native_library import load_mojo_library
from sc_neurocore.accel.native_kernel import open_native_kernel

_KERNEL = open_native_kernel(
    Path(__file__).resolve().parent / "libdcls_tent.so",
    "dcls_max_forward_batch_q88_c",
    DCLS_TENT_ARGTYPES,
    build=(
        f"mojo build --emit shared-lib --target-cpu {MOJO_TARGET_CPU} "
        "-o libdcls_tent.so dcls_tent.mojo"
    ),
    load=load_mojo_library,
)
_HAS_MOJO_DCLS = _KERNEL.available


def dcls_max_forward_batch(
    spikes: npt.ArrayLike,
    weights_q88: npt.ArrayLike,
    centres_q88: npt.ArrayLike,
    sigmas_q88: npt.ArrayLike,
    n_taps: int,
) -> dict[str, npt.NDArray[Any]]:
    """Contract one batch with the Mojo kernel.

    An :class:`ImportError` says when the library is not there, a :class:`ValueError` when the batch is out of the contract
    of :mod:`sc_neurocore.accel.dcls_tent_contract`.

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
    dict[str, npt.NDArray[Any]]
        ``outputs_q88``, ``accumulators_q16_16``, ``overflow``, ``active_tap_counts`` and ``max_gates_q88``,
        bit-identical to the Python floor.
    """
    return contract_dcls_tent(
        _KERNEL.require(), spikes, weights_q88, centres_q88, sigmas_q88, n_taps
    )


__all__ = ["dcls_max_forward_batch"]
