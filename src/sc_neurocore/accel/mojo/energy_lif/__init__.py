# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Mojo wrapper of the Fardet-Levina eLIF batch

"""Typed ctypes facade for the Mojo EnergyLIF shared library."""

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
    Path(__file__).resolve().parent / "libenergy_lif.so",
    "energy_lif_simulate_c",
    [ctypes.c_int64, *([ctypes.c_double] * 16), *([ctypes.c_void_p] * 6)],
    build=(
        "mojo build -I ../kernels --emit shared-lib "
        f"--target-cpu {MOJO_TARGET_CPU} -o libenergy_lif.so energy_lif_abi.mojo"
    ),
    load=load_mojo_library,
)
_HAS_MOJO_ENERGY_LIF = _KERNEL.available


def simulate_energy_lif(*args: Any) -> dict[str, object]:
    """Run the Fardet-Levina eLIF batch through the Mojo library.

    A :class:`ValueError` says that the current is not one row of finite values, an
    :class:`ImportError` that the Mojo library is missing or does not fit this host. A
    :class:`FloatingPointError` says that the kernel refused the configuration or reached a state
    out of its range; it has one status for both.

    Parameters
    ----------
    *args : Any
        The arguments by position, in this order:

        - ``v``: initial membrane potential in mV.
        - ``epsilon``: initial available energy, normalised.
        - ``capacitance``: membrane capacitance in pF.
        - ``g_leak``: leak conductance in nS.
        - ``e_0``: leak reversal potential in mV at the energy ``epsilon_0``.
        - ``e_u``: leak reversal potential in mV without any energy.
        - ``e_d``: potential in mV at which the voltage-dependent energy cost is one.
        - ``e_f``: potential in mV at which the voltage-dependent energy cost is zero.
        - ``v_threshold``: potential in mV above which the neuron spikes.
        - ``v_reset``: potential in mV after a spike.
        - ``alpha``: energetic health.
        - ``epsilon_0``: energy scale of the leak reversal potential and of the production.
        - ``epsilon_c``: energy above which the neuron can spike.
        - ``delta``: energy cost of a spike.
        - ``tau_e``: time constant of the energy in ms.
        - ``dt``: time step in ms.
        - ``currents``: input current in pA, one value per step.

    Returns
    -------
    dict[str, object]
        ``voltages``, ``epsilon`` and ``events`` after each step, ``v_final`` and ``epsilon_final``.
    """
    return _simulate_energy_lif(*args)


def _simulate_energy_lif(
    v: float,
    epsilon: float,
    capacitance: float,
    g_leak: float,
    e_0: float,
    e_u: float,
    e_d: float,
    e_f: float,
    v_threshold: float,
    v_reset: float,
    alpha: float,
    epsilon_0: float,
    epsilon_c: float,
    delta: float,
    tau_e: float,
    dt: float,
    currents: npt.ArrayLike,
) -> dict[str, object]:
    """Check the arguments of :func:`simulate_energy_lif` and run the kernel."""
    drive = finite_vector(currents, "currents")
    kernel = _KERNEL.require()
    voltages = np.empty(drive.size, dtype=np.float64)
    energies = np.empty(drive.size, dtype=np.float64)
    events = np.empty(drive.size, dtype=np.int64)
    v_final, epsilon_final = ctypes.c_double(), ctypes.c_double()
    status = kernel(
        drive.size,
        v,
        epsilon,
        capacitance,
        g_leak,
        e_0,
        e_u,
        e_d,
        e_f,
        v_threshold,
        v_reset,
        alpha,
        epsilon_0,
        epsilon_c,
        delta,
        tau_e,
        dt,
        drive.ctypes.data,
        voltages.ctypes.data,
        energies.ctypes.data,
        events.ctypes.data,
        ctypes.addressof(v_final),
        ctypes.addressof(epsilon_final),
    )
    if status != 0:
        raise FloatingPointError(f"Mojo EnergyLIF batch failed with status {status}")
    return {
        "voltages": voltages,
        "epsilon": energies,
        "events": events,
        "v_final": v_final.value,
        "epsilon_final": epsilon_final.value,
    }


__all__ = ["_HAS_MOJO_ENERGY_LIF", "simulate_energy_lif"]
