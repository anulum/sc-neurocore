# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Julia facade of the RK4 neurons

"""Python entry point of the Julia RK4 neuron simulators."""

from __future__ import annotations

import math
from typing import Any, cast

import numpy as np
import numpy.typing as npt

from sc_neurocore.accel.julia.kernel import JuliaKernel
from sc_neurocore.accel.julia.neurons._runtime import KERNEL_DIR

_KERNEL = JuliaKernel(KERNEL_DIR / "rk4_neurons.jl", "Rk4NeuronsAccel")
_ensure_rk4_neurons_loaded = _KERNEL.require


def _normalise_model_name(model_name: str) -> str:
    return "".join(ch.lower() for ch in model_name if ch.isalnum())


def simulate_rk4_neuron(
    model_name: str,
    current_trace: npt.ArrayLike,
    dt: float | None = None,
) -> dict[str, Any]:
    """Julia-backed RK4 batch simulator for the first priority neuron models.

    The returned schema mirrors ``sc_neurocore_engine.py_rk4_neuron_simulate``:
    state trajectories, zero-based spike indices, and ``n_steps``. An
    :class:`ImportError` says that the host has no working Julia, a
    :class:`FileNotFoundError` that the source of the kernel is missing.

    Parameters
    ----------
    model_name : str
        Name of the model: Izhikevich, Hodgkin-Huxley or AdEx, in any spelling of the case.
    current_trace : npt.ArrayLike
        Input current, one finite value per sample.
    dt : float | None, default=None
        Time step; without it the default of the model.

    Returns
    -------
    dict[str, Any]
        The state traces, the indices of the samples with a spike and the number of samples.

    Raises
    ------
    ValueError
        If the model is unknown or the trace is not a non-empty row of finite numbers.
    """
    currents = cast(npt.NDArray[np.float64], np.asarray(current_trace, dtype=np.float64))
    if currents.ndim != 1:
        raise ValueError(f"current_trace must be 1-D, got {currents.ndim}-D")
    if currents.size == 0:
        raise ValueError("current_trace must be non-empty")
    if not np.isfinite(currents).all():
        raise ValueError("current_trace must contain only finite values")
    n = currents.size
    spikes: npt.NDArray[np.uint64] = np.empty(n, dtype=np.uint64)
    model = _normalise_model_name(model_name)
    mod = _KERNEL.require()

    if model in {"izhikevich", "scizhikevichneuron", "izhikevichneuron"}:
        izh_v: npt.NDArray[np.float64] = np.empty(n, dtype=np.float64)
        u: npt.NDArray[np.float64] = np.empty(n, dtype=np.float64)
        n_spikes = int(
            mod.simulate_izhikevich_rk4_b(currents, _dt_or_default(dt, 1.0), izh_v, u, spikes)
        )
        return {
            "v": izh_v,
            "u": u,
            "spikes": spikes[:n_spikes].copy(),
            "n_steps": n,
        }

    if model in {"hodgkinhuxley", "hodgkinhuxleyneuron"}:
        hh_v: npt.NDArray[np.float64] = np.empty(n, dtype=np.float64)
        m: npt.NDArray[np.float64] = np.empty(n, dtype=np.float64)
        h: npt.NDArray[np.float64] = np.empty(n, dtype=np.float64)
        gate_n: npt.NDArray[np.float64] = np.empty(n, dtype=np.float64)
        n_spikes = int(
            mod.simulate_hodgkin_huxley_rk4_b(
                currents,
                _dt_or_default(dt, 0.01),
                hh_v,
                m,
                h,
                gate_n,
                spikes,
            )
        )
        return {
            "v": hh_v,
            "m": m,
            "h": h,
            "n": gate_n,
            "spikes": spikes[:n_spikes].copy(),
            "n_steps": n,
        }

    if model in {"adex", "adexneuron"}:
        adex_v: npt.NDArray[np.float64] = np.empty(n, dtype=np.float64)
        w: npt.NDArray[np.float64] = np.empty(n, dtype=np.float64)
        n_spikes = int(
            mod.simulate_adex_rk4_b(currents, _dt_or_default(dt, 0.1), adex_v, w, spikes)
        )
        return {
            "v": adex_v,
            "w": w,
            "spikes": spikes[:n_spikes].copy(),
            "n_steps": n,
        }

    raise ValueError(f"unsupported RK4 neuron model {model_name!r}")


def _dt_or_default(dt: float | None, default: float) -> float:
    value = default if dt is None else dt
    if not isinstance(value, int | float) or not math.isfinite(float(value)) or float(value) <= 0.0:
        raise ValueError("dt must be a positive finite scalar")
    return float(value)


__all__ = ["simulate_rk4_neuron"]
