# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Mojo batch of the SC sigma-delta accumulator neuron

"""Call the Mojo library of the SC sigma-delta accumulator neuron."""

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
    Path(__file__).resolve().parent / "libsc_sigma_delta_accumulator.so",
    "sc_sigma_delta_accumulator_simulate_c",
    [ctypes.c_int64, *([ctypes.c_double] * 2), *([ctypes.c_void_p] * 4)],
    build=(
        f"mojo build --emit shared-lib --target-cpu {MOJO_TARGET_CPU} "
        "-o libsc_sigma_delta_accumulator.so sc_sigma_delta_accumulator.mojo"
    ),
    load=load_mojo_library,
)
_HAS_MOJO_SC_SIGMA_DELTA_ACCUMULATOR = _KERNEL.available


def simulate_sc_sigma_delta_accumulator(*args: Any) -> dict[str, object]:
    """Run one complete batch in Mojo.

    An :class:`ImportError` says why the library is absent and how to build it, a
    :class:`ValueError` that ``currents`` is not one row of finite numbers. A
    :class:`FloatingPointError` says that the kernel refused its configuration or a computed state.

    Parameters
    ----------
    *args : Any
        The arguments by position, in this order:

        - ``sigma``: initial value of the accumulator.
        - ``v_threshold``: threshold and quantum of one event.
        - ``currents``: input current, one value per step.

    Returns
    -------
    dict[str, object]
        The ``sigma`` and ``events`` traces and the final state.
    """
    return _simulate_sc_sigma_delta_accumulator(*args)


def _simulate_sc_sigma_delta_accumulator(
    sigma: float,
    v_threshold: float,
    currents: npt.ArrayLike,
) -> dict[str, object]:
    """Check the arguments of :func:`simulate_sc_sigma_delta_accumulator` and run the kernel."""
    drive = finite_vector(currents, "currents")
    kernel = _KERNEL.require()
    trace: npt.NDArray[np.float64] = np.empty(drive.size, dtype=np.float64)
    events: npt.NDArray[np.int64] = np.empty(drive.size, dtype=np.int64)
    final: npt.NDArray[np.float64] = np.empty(1, dtype=np.float64)
    status = kernel(
        drive.size,
        float(sigma),
        float(v_threshold),
        drive.ctypes.data,
        trace.ctypes.data,
        events.ctypes.data,
        final.ctypes.data,
    )
    if status != 0:
        raise FloatingPointError(f"Mojo SC SigmaDelta batch failed with status {status}")
    return {"sigma": trace, "events": events, "sigma_final": float(final[0])}


__all__ = ["_HAS_MOJO_SC_SIGMA_DELTA_ACCUMULATOR", "simulate_sc_sigma_delta_accumulator"]
