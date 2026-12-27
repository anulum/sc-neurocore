# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — typed ctypes facade for the Mojo contrastive/ssl library

"""Typed ctypes facade for the Mojo contrastive self-supervised learning kernels.

The library exports the InfoNCE loss, one CSDP phase and the goodness score of
:mod:`sc_neurocore.contrastive.ssl`. The dispatcher
:mod:`sc_neurocore.accel.contrastive_ssl` validates every input before it calls
these functions, so a non-zero status here is an internal contract breach and
raises :class:`RuntimeError`.
"""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np
import numpy.typing as npt

from sc_neurocore.accel.finite_vector import C_INT_MAX
from sc_neurocore.accel.mojo.isa_baseline import MOJO_TARGET_CPU
from sc_neurocore.accel.mojo.native_library import load_mojo_library
from sc_neurocore.accel.native_kernel import open_native_kernel

_BUILD = (
    f"mojo build --emit shared-lib --target-cpu {MOJO_TARGET_CPU} "
    "-o libcontrastive_ssl.so contrastive_ssl.mojo"
)
_INFONCE = open_native_kernel(
    Path(__file__).resolve().parent / "libcontrastive_ssl.so",
    "contrastive_ssl_infonce_c",
    [ctypes.c_int32, ctypes.c_int32, ctypes.c_double, *([ctypes.c_void_p] * 3)],
    build=_BUILD,
    load=load_mojo_library,
    restype=ctypes.c_int32,
)
_CSDP = open_native_kernel(
    Path(__file__).resolve().parent / "libcontrastive_ssl.so",
    "contrastive_ssl_csdp_c",
    [
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int32,
        *([ctypes.c_void_p] * 4),
    ],
    build=_BUILD,
    load=load_mojo_library,
    restype=ctypes.c_int32,
)
_GOODNESS = open_native_kernel(
    Path(__file__).resolve().parent / "libcontrastive_ssl.so",
    "contrastive_ssl_goodness_c",
    [ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p],
    build=_BUILD,
    load=load_mojo_library,
    restype=ctypes.c_int32,
)
_HAS_MOJO_CONTRASTIVE_SSL = all(kernel.available for kernel in (_INFONCE, _CSDP, _GOODNESS))


def _check(status: int, kernel: str) -> None:
    """Raise a refusal of the kernel, which only an input that nobody validated can reach."""
    if status != 0:
        raise RuntimeError(f"Mojo {kernel} refused validated input with status {status}")


def infonce_loss(
    view_a: npt.NDArray[np.float64],
    view_b: npt.NDArray[np.float64],
    temperature: float,
) -> float:
    """Return the mean InfoNCE loss of two validated (batch, features) views.

    An :class:`ImportError` names the command that builds the library where this host has no library of these sources. A
    :class:`RuntimeError` says that the kernel refused an input that the caller did not validate.

    Parameters
    ----------
    view_a : npt.NDArray[np.float64]
        First view of shape (batch, features), C-contiguous and finite, ``features >= 1``.
    view_b : npt.NDArray[np.float64]
        Second view, alike.
    temperature : float
        Finite, positive temperature.

    Returns
    -------
    float
        The loss; ``0.0`` for a batch of fewer than two rows.

    Raises
    ------
    ValueError
        If the batch or feature count exceeds the signed 32-bit limit.
    """
    batch, features = view_a.shape
    if batch > C_INT_MAX or features > C_INT_MAX:
        raise ValueError("view shape exceeds the signed-32-bit limit of the Mojo lane")
    loss = np.zeros(1, dtype=np.float64)
    status = _INFONCE.require()(
        batch,
        features,
        temperature,
        view_a.ctypes.data,
        view_b.ctypes.data,
        loss.ctypes.data,
    )
    _check(status, "InfoNCE")
    return float(loss[0])


def csdp_update(
    weights: npt.NDArray[np.float64],
    pre: npt.NDArray[np.float64],
    post: npt.NDArray[np.float64],
    lr: float,
    decay: float,
    *,
    positive: bool,
) -> npt.NDArray[np.float64]:
    """Return one CSDP phase applied to validated weights.

    An :class:`ImportError` names the command that builds the library where this host has no library of these sources. A
    :class:`RuntimeError` says that the kernel refused an input that the caller did not validate.

    Parameters
    ----------
    weights : npt.NDArray[np.float64]
        Weights of shape (n_post, n_pre), C-contiguous and finite.
    pre : npt.NDArray[np.float64]
        Presynaptic spike rates of shape (n_pre,), C-contiguous and finite.
    post : npt.NDArray[np.float64]
        Postsynaptic spike rates of shape (n_post,), C-contiguous and finite.
    lr : float
        Learning rate, finite and not negative.
    decay : float
        Weight decay, finite and not negative.
    positive : bool
        ``True`` for the Hebbian phase, ``False`` for the anti-Hebbian phase.

    Returns
    -------
    npt.NDArray[np.float64]
        The updated weights of shape (n_post, n_pre), in a new array.

    Raises
    ------
    ValueError
        If a dimension exceeds the signed 32-bit limit.
    """
    n_post, n_pre = weights.shape
    if n_post > C_INT_MAX or n_pre > C_INT_MAX:
        raise ValueError("weight shape exceeds the signed-32-bit limit of the Mojo lane")
    out: npt.NDArray[np.float64] = np.empty_like(weights)
    status = _CSDP.require()(
        n_post,
        n_pre,
        lr,
        decay,
        1 if positive else 0,
        weights.ctypes.data,
        pre.ctypes.data,
        post.ctypes.data,
        out.ctypes.data,
    )
    _check(status, "CSDP")
    return out


def goodness(values: npt.NDArray[np.float64]) -> float:
    """Return the sum of squared validated activations.

    An :class:`ImportError` names the command that builds the library where this host has no library of these sources. A
    :class:`RuntimeError` says that the kernel refused an input that the caller did not validate.

    Parameters
    ----------
    values : npt.NDArray[np.float64]
        Activations of any shape, C-contiguous and finite.

    Returns
    -------
    float
        ``sum(values**2)``.
    """
    result = np.zeros(1, dtype=np.float64)
    status = _GOODNESS.require()(values.size, values.ctypes.data, result.ctypes.data)
    _check(status, "goodness")
    return float(result[0])
