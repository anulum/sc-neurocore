# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Mojo-backed batch of the SC stochastic rate adaptation

"""Typed ctypes facade for the Mojo kernel of the SC stochastic rate adaptation."""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np
import numpy.typing as npt

from sc_neurocore.accel.batch_status import check_batch_status
from sc_neurocore.accel.finite_vector import finite_vector
from sc_neurocore.accel.mojo.isa_baseline import MOJO_TARGET_CPU
from sc_neurocore.accel.mojo.native_library import load_mojo_library
from sc_neurocore.accel.native_kernel import open_native_kernel
from sc_neurocore.accel.state_refusals import value_refusals

_KERNEL = open_native_kernel(
    Path(__file__).resolve().parent / "libsc_stochastic_rate_adaptation.so",
    "sc_sra_simulate_c",
    [ctypes.c_int64, *([ctypes.c_double] * 7), *([ctypes.c_void_p] * 5)],
    build=(
        f"mojo build --emit shared-lib --target-cpu {MOJO_TARGET_CPU} "
        "-o libsc_stochastic_rate_adaptation.so sc_stochastic_rate_adaptation_abi.mojo"
    ),
    load=load_mojo_library,
)
_HAS_MOJO_SC_STOCHASTIC_RATE_ADAPTATION = _KERNEL.available


def simulate_sc_stochastic_rate_adaptation(
    a: float,
    f_max: float,
    beta: float,
    i_half: float,
    tau_a: float,
    delta_a: float,
    dt: float,
    currents: npt.ArrayLike,
    uniforms: npt.ArrayLike,
) -> dict[str, object]:
    """Run the Mojo implementation of the SC stochastic rate adaptation.

    An :class:`ImportError` names the command that builds the library where this host does not have it.

    Parameters
    ----------
    a : float
        Initial adaptation.
    f_max : float
        Largest rate, in hertz.
    beta : float
        Slope of the logistic onset curve.
    i_half : float
        Effective current at half of the largest rate.
    tau_a : float
        Time constant of the adaptation, in milliseconds.
    delta_a : float
        Adaptation gained for one hertz and millisecond.
    dt : float
        Time step, in milliseconds.
    currents : npt.ArrayLike
        Input current, one value per step.
    uniforms : npt.ArrayLike
        Random number of each step, from 0 to below 1.

    Returns
    -------
    dict[str, object]
        ``adaptation`` and ``events`` after each step and ``a_final``.

    Raises
    ------
    ValueError
        If a trace is no finite row, the traces differ in length, or the kernel refuses the configuration, a uniform
        or a state that it computes.
    """
    drive = finite_vector(currents, "currents")
    randoms = finite_vector(uniforms, "uniforms")
    if randoms.size != drive.size:
        raise ValueError(f"currents and uniforms length mismatch: {drive.size} vs {randoms.size}")
    kernel = _KERNEL.require()
    adaptation: npt.NDArray[np.float64] = np.empty(drive.size, dtype=np.float64)
    events: npt.NDArray[np.int64] = np.empty(drive.size, dtype=np.int64)
    a_final: npt.NDArray[np.float64] = np.empty(1, dtype=np.float64)
    status = kernel(
        drive.size,
        a,
        f_max,
        beta,
        i_half,
        tau_a,
        delta_a,
        dt,
        drive.ctypes.data,
        randoms.ctypes.data,
        adaptation.ctypes.data,
        events.ctypes.data,
        a_final.ctypes.data,
    )
    with value_refusals():
        check_batch_status("sc_sra_simulate_c", status, candidate="RK4 candidate")
    return {"adaptation": adaptation, "events": events, "a_final": float(a_final[0])}


__all__ = [
    "_HAS_MOJO_SC_STOCHASTIC_RATE_ADAPTATION",
    "simulate_sc_stochastic_rate_adaptation",
]
