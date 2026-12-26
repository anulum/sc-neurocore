# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Julia-backed SCPN kernels (juliacall dispatch)

"""Python entry points for the Julia SCPN kernels in this directory.

The DCLS-max tent kernel is exact integer Q8.8 arithmetic, so the Julia backend
returns results that are bit-identical to the Rust, Go, Mojo and Python
references. Julia boots lazily via ``juliacall`` on first call (cold JIT warm-up
is a few seconds; warm calls are sub-millisecond).
"""

from __future__ import annotations

import operator
from pathlib import Path
from typing import Any

import numpy.typing as npt

from sc_neurocore.accel.dcls_tent_contract import dcls_tent_batch, dcls_tent_buffers
from sc_neurocore.accel.julia.kernel import JuliaKernel

_KERNEL = JuliaKernel(Path(__file__).resolve().parent / "dcls.jl", "DclsTentAccel")


def dcls_max_forward_batch(
    spikes: npt.ArrayLike,
    weights_q88: npt.ArrayLike,
    centres_q88: npt.ArrayLike,
    sigmas_q88: npt.ArrayLike,
    n_taps: int,
) -> dict[str, npt.NDArray[Any]]:
    """Contract one batch with the Julia kernel.

    An :class:`ImportError` says when Julia is not there, a :class:`ValueError` when the batch is out of the contract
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
    kernel = _KERNEL.require()
    batch = dcls_tent_batch(spikes, weights_q88, centres_q88, sigmas_q88, n_taps)
    buffers = dcls_tent_buffers(batch[2].size)
    kernel.dcls_max_forward_batch_q88_b(*batch, operator.index(n_taps), *buffers.values())
    return buffers


__all__ = ["dcls_max_forward_batch"]
