# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li

"""Explicit five-runtime dispatch for source-faithful Fardet-Levina eLIF."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import Any, Protocol, cast

import numpy as np
import numpy.typing as npt

from sc_neurocore.accel.backend_order import with_floor
from sc_neurocore.accel.backend_selection import select_backend_order
from sc_neurocore.accel.state_refusals import state_refusals

KERNEL = "energy_lif_rk4_batch"
PARITY_ATOL = {"python": 0.0, "rust": 2e-12, "julia": 2e-12, "go": 2e-12, "mojo": 2e-12}
_AUTO_BACKENDS = with_floor("python")
_NAMES = (
    "v",
    "epsilon",
    "capacitance",
    "g_leak",
    "e_0",
    "e_u",
    "e_d",
    "e_f",
    "v_threshold",
    "v_reset",
    "alpha",
    "epsilon_0",
    "epsilon_c",
    "delta",
    "tau_e",
    "dt",
)


class _Runner(Protocol):
    """Batch function of the engine and of the Go and Mojo wrappers."""

    def __call__(self, *args: object) -> Mapping[str, object]: ...


def _rust_module() -> Any | None:
    try:
        return importlib.import_module("sc_neurocore_engine.sc_neurocore_engine")
    except ImportError:
        return None


def _native_module(backend: str) -> Any:
    return importlib.import_module(f"sc_neurocore.accel.{backend}.energy_lif")


def backend_available(backend: str) -> bool:
    """Return whether one named EnergyLIF lane is ready on this host.

    Parameters
    ----------
    backend : str
        One of ``python``, ``rust``, ``julia``, ``go``, or ``mojo``.

    Returns
    -------
    bool
        ``True`` when the runtime and the compiled artefact of the lane are there.
    """
    if backend == "python":
        return True
    if backend == "rust":
        module = _rust_module()
        return module is not None and hasattr(module, "py_energy_lif_simulate")
    if backend == "julia":
        try:
            importlib.import_module("sc_neurocore.accel.julia.neurons")._ensure_energy_lif_loaded()
        except (ImportError, FileNotFoundError):
            return False
        return True
    if backend in {"go", "mojo"}:
        try:
            module = _native_module(backend)
        except ImportError:
            return False
        return bool(getattr(module, f"_HAS_{backend.upper()}_ENERGY_LIF", False))
    return False


def auto_backend() -> str:
    """Return the first available lane in measured latency order, with Python as floor.

    Returns
    -------
    str
        Name of the lane.
    """
    return next(
        (b for b in select_backend_order(KERNEL, static=_AUTO_BACKENDS) if backend_available(b)),
        "python",
    )


def _python(config: tuple[float, ...], currents: npt.NDArray[np.float64]) -> Mapping[str, object]:
    from sc_neurocore.neurons.models.energy_lif import EnergyLIFNeuron

    n = EnergyLIFNeuron(*config)
    voltages = np.empty(currents.size)
    energies = np.empty(currents.size)
    events = np.empty(currents.size, dtype=np.int64)
    for i, current in enumerate(currents):
        events[i] = n.step(float(current))
        voltages[i] = n.v
        energies[i] = n.epsilon
    return {
        "voltages": voltages,
        "epsilon": energies,
        "events": events,
        "v_final": n.v,
        "epsilon_final": n.epsilon,
    }


def _normalise(
    result: Mapping[str, object], steps: int, initial: tuple[float, float]
) -> dict[str, object]:
    out: dict[str, object] = {}
    for key in ("voltages", "epsilon"):
        values = np.ascontiguousarray(result[key], dtype=np.float64)
        if values.shape != (steps,) or not np.isfinite(values).all():
            raise FloatingPointError(f"EnergyLIF backend returned malformed {key}")
        out[key] = values
    events = np.ascontiguousarray(result["events"], dtype=np.int64)
    if events.shape != (steps,) or not np.isin(events, (0, 1)).all():
        raise FloatingPointError("EnergyLIF backend returned malformed events")
    out["events"] = events
    for i, (trace_key, final_key) in enumerate(
        (("voltages", "v_final"), ("epsilon", "epsilon_final"))
    ):
        value = float(cast(float, result[final_key]))
        trace = cast(npt.NDArray[np.float64], out[trace_key])
        expected = initial[i] if steps == 0 else float(trace[-1])
        if not np.isfinite(value) or value != expected:
            raise FloatingPointError(f"EnergyLIF {final_key} disagrees with trace")
        out[final_key] = value
    return out


def _run(
    backend: str, config: tuple[float, ...], drive: npt.NDArray[np.float64]
) -> Mapping[str, object]:
    """Run the batch on one lane, or refuse a lane that this host does not have.

    The caller has checked the configuration and the drive. What Python and the engine refuse here
    is therefore a computed state, as it is for the other lanes.
    """
    if backend == "python":
        with state_refusals():
            return _python(config, drive)
    if backend == "rust":
        module = _rust_module()
        if module is not None and hasattr(module, "py_energy_lif_simulate"):
            with state_refusals():
                return cast(_Runner, module.py_energy_lif_simulate)(*config, drive)
    elif backend_available(backend):
        if backend == "julia":
            julia = importlib.import_module("sc_neurocore.accel.julia.neurons")
            named = dict(zip(_NAMES, config, strict=True))
            return cast(Mapping[str, object], julia.simulate_energy_lif(drive, **named))
        return cast(_Runner, _native_module(backend).simulate_energy_lif)(*config, drive)
    raise RuntimeError(f"{backend} EnergyLIF backend is unavailable")


def simulate_energy_lif(
    currents: npt.ArrayLike,
    *,
    v: float = -61.0,
    epsilon: float = 0.32,
    capacitance: float = 100.0,
    g_leak: float = 9.0,
    e_0: float = -62.5,
    e_u: float = -58.5,
    e_d: float = -40.0,
    e_f: float = -62.0,
    v_threshold: float = -59.0,
    v_reset: float = -62.0,
    alpha: float = 1.0,
    epsilon_0: float = 0.5,
    epsilon_c: float = 0.18,
    delta: float = 0.01,
    tau_e: float = 200.0,
    dt: float = 0.1,
    backend: str = "auto",
) -> dict[str, object]:
    """Run the Fardet-Levina eLIF batch on one execution lane.

    A :class:`FloatingPointError` says, on every lane alike, that a computed state left its range
    or that a lane returned traces that contradict each other.

    Parameters
    ----------
    currents : npt.ArrayLike
        Input current in pA, one value per step.
    v : float, default=-61.0
        Initial membrane potential in mV.
    epsilon : float, default=0.32
        Initial available energy, normalised.
    capacitance : float, default=100.0
        Membrane capacitance in pF.
    g_leak : float, default=9.0
        Leak conductance in nS.
    e_0 : float, default=-62.5
        Leak reversal potential in mV at the energy ``epsilon_0``.
    e_u : float, default=-58.5
        Leak reversal potential in mV without any energy.
    e_d : float, default=-40.0
        Potential in mV at which the voltage-dependent energy cost is one.
    e_f : float, default=-62.0
        Potential in mV at which the voltage-dependent energy cost is zero.
    v_threshold : float, default=-59.0
        Potential in mV above which the neuron spikes.
    v_reset : float, default=-62.0
        Potential in mV after a spike.
    alpha : float, default=1.0
        Energetic health.
    epsilon_0 : float, default=0.5
        Energy scale of the leak reversal potential and of the production.
    epsilon_c : float, default=0.18
        Energy above which the neuron can spike.
    delta : float, default=0.01
        Energy cost of a spike.
    tau_e : float, default=200.0
        Time constant of the energy in ms.
    dt : float, default=0.1
        Time step in ms.
    backend : str, default="auto"
        Name of the lane, or ``"auto"`` for the fastest measured one that this host has.

    Returns
    -------
    dict[str, object]
        ``voltages``, ``epsilon`` and ``events`` after each step, ``v_final`` and ``epsilon_final``.

    Raises
    ------
    ValueError
        If the current, the initial state or a parameter is refused, or the lane is unknown.
    """
    config = tuple(
        float(x)
        for x in (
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
        )
    )
    drive = np.ascontiguousarray(currents, dtype=np.float64)
    if drive.ndim != 1 or not np.isfinite(drive).all():
        raise ValueError("EnergyLIF current must be finite and one-dimensional")
    _python(config, drive[:0])
    selected = auto_backend() if backend == "auto" else backend
    if selected not in PARITY_ATOL:
        raise ValueError(f"unknown EnergyLIF backend: {selected}")
    result = _run(selected, config, drive)
    return _normalise(result, drive.size, (config[0], config[1]))


__all__ = ["KERNEL", "PARITY_ATOL", "auto_backend", "backend_available", "simulate_energy_lif"]
