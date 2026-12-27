# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Mojo batch of the sampled sigma-delta neuron

"""Call the Mojo library of the sampled sigma-delta neuron."""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from sc_neurocore.accel.finite_vector import finite_vector
from sc_neurocore.accel.mojo.isa_baseline import MOJO_TARGET_CPU
from sc_neurocore.accel.mojo.native_library import load_mojo_library
from sc_neurocore.accel.native_kernel import open_native_kernel

_KERNEL = open_native_kernel(
    Path(__file__).resolve().parent / "libsigma_delta.so",
    "sigma_delta_simulate_c",
    [ctypes.c_int64, *([ctypes.c_double] * 5), *([ctypes.c_void_p] * 6)],
    build=(
        f"mojo build --emit shared-lib --target-cpu {MOJO_TARGET_CPU} "
        "-o libsigma_delta.so sigma_delta.mojo"
    ),
    load=load_mojo_library,
)
_HAS_MOJO_SIGMA_DELTA = _KERNEL.available


def simulate_sigma_delta(*args: Any) -> dict[str, object]:
    """Run one complete batch in Mojo.

    An :class:`ImportError` says why the library is absent and how to build it, a
    :class:`ValueError` that ``currents`` is not one row of finite numbers. A
    :class:`FloatingPointError` says that the kernel refused its configuration or a computed state.

    Parameters
    ----------
    *args : Any
        The arguments by position, in this order:

        - ``sigma``: initial integral of the input.
        - ``reconstruction``: initial value of the feedback signal.
        - ``delta``: quantum that one event adds to the feedback signal.
        - ``tau_reconstruction``: time constant of the feedback signal.
        - ``dt``: time step.
        - ``currents``: input current, one value per step.

    Returns
    -------
    dict[str, object]
        The ``sigma``, ``reconstruction`` and ``events`` traces and the final states.
    """
    return _simulate_sigma_delta(*args)


def _simulate_sigma_delta(
    sigma: float,
    reconstruction: float,
    delta: float,
    tau_reconstruction: float,
    dt: float,
    currents: npt.ArrayLike,
) -> dict[str, object]:
    """Check the arguments of :func:`simulate_sigma_delta` and run the kernel."""
    drive = finite_vector(currents, "currents")
    kernel = _KERNEL.require()
    traces: list[npt.NDArray[np.float64]] = [
        np.empty(drive.size, dtype=np.float64) for _ in range(2)
    ]
    events: npt.NDArray[np.int64] = np.empty(drive.size, dtype=np.int64)
    finals: list[npt.NDArray[np.float64]] = [np.empty(1, dtype=np.float64) for _ in range(2)]
    configuration = (
        sigma,
        reconstruction,
        delta,
        tau_reconstruction,
        dt,
    )
    status = kernel(
        drive.size,
        *(float(value) for value in configuration),
        drive.ctypes.data,
        *(trace.ctypes.data for trace in traces),
        events.ctypes.data,
        *(final.ctypes.data for final in finals),
    )
    if status != 0:
        raise FloatingPointError(f"Mojo SigmaDelta batch failed with status {status}")
    return {
        "sigma": traces[0],
        "reconstruction": traces[1],
        "events": events,
        "sigma_final": float(finals[0][0]),
        "reconstruction_final": float(finals[1][0]),
    }


__all__ = ["_HAS_MOJO_SIGMA_DELTA", "simulate_sigma_delta"]
