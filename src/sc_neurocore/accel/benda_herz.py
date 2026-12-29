# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Compiled runtimes of the Benda-Herz model

"""Explicit five-runtime dispatch for source-faithful Benda-Herz dynamics."""

from __future__ import annotations
import importlib
from collections.abc import Mapping
from typing import Any, Protocol, cast
import numpy as np
import numpy.typing as npt
from sc_neurocore.accel.backend_order import with_floor
from sc_neurocore.accel.backend_selection import select_backend_order

KERNEL = "benda_herz_rk4_batch"
PARITY_ATOL = {"python": 0.0, "rust": 2e-12, "julia": 2e-12, "go": 2e-12, "mojo": 2e-12}
_AUTO_BACKENDS = with_floor("python")
_NAMES = ("a", "phase", "onset_gain", "rheobase", "adaptation_slope", "tau_a", "dt")


class _Runner(Protocol):
    def __call__(self, *args: object) -> Mapping[str, object]: ...


def _rust_batch() -> _Runner | None:
    """Return the batch of the installed engine, or ``None`` where this host has none."""
    try:
        engine = importlib.import_module("sc_neurocore_engine.sc_neurocore_engine")
    except ImportError:
        return None
    return cast("_Runner | None", getattr(engine, "py_benda_herz_simulate", None))


def _native_module(backend: str) -> Any:
    return importlib.import_module(f"sc_neurocore.accel.{backend}.benda_herz")


def backend_available(backend: str) -> bool:
    """Say whether a backend can run here.

    Parameters
    ----------
    backend : str
        ``"python"``, ``"rust"``, ``"julia"``, ``"go"`` or ``"mojo"``.

    Returns
    -------
    bool
        Whether its engine, library or Julia source loads. An unknown name is not available.
    """
    if backend == "python":
        return True
    if backend == "rust":
        return _rust_batch() is not None
    if backend == "julia":
        try:
            importlib.import_module("sc_neurocore.accel.julia.neurons")._ensure_benda_herz_loaded()
        except (ImportError, FileNotFoundError):
            return False
        return True
    if backend in {"go", "mojo"}:
        try:
            module = _native_module(backend)
        except ImportError:
            return False
        return bool(getattr(module, f"_HAS_{backend.upper()}_BENDA_HERZ", False))
    return False


def auto_backend() -> str:
    """Return the backend that ``"auto"`` stands for on this host.

    Returns
    -------
    str
        The first available one of the measured order, or ``"python"``.
    """
    return next(
        (b for b in select_backend_order(KERNEL, static=_AUTO_BACKENDS) if backend_available(b)),
        "python",
    )


def _python(config: tuple[float, ...], currents: npt.NDArray[np.float64]) -> Mapping[str, object]:
    from sc_neurocore.neurons.models.benda_herz import BendaHerzNeuron

    n = BendaHerzNeuron(*config)
    adaptation = np.empty(currents.size)
    phases = np.empty(currents.size)
    events = np.empty(currents.size, dtype=np.int64)
    for index, current in enumerate(currents):
        events[index] = n.step(float(current))
        adaptation[index] = n.a
        phases[index] = n.phase
    return {
        "adaptation": adaptation,
        "phases": phases,
        "events": events,
        "a_final": n.a,
        "phase_final": n.phase,
    }


def simulate_benda_herz(
    currents: npt.ArrayLike,
    *,
    a: float = 0.0,
    phase: float = 0.0,
    onset_gain: float = 60.0,
    rheobase: float = 0.0,
    adaptation_slope: float = 0.1,
    tau_a: float = 100.0,
    dt: float = 0.1,
    backend: str = "auto",
) -> dict[str, object]:
    """Run a complete trace of the Benda–Herz neuron on one backend.

    Parameters
    ----------
    currents : npt.ArrayLike
        Input current, one value per step.
    a : float, default=0.0
        Initial adaptation.
    phase : float, default=0.0
        Initial phase of the spike generator, from 0 to below 1.
    onset_gain : float, default=60.0
        Gain of the square-root onset curve, in hertz.
    rheobase : float, default=0.0
        Current at which the onset curve starts.
    adaptation_slope : float, default=0.1
        Steady-state adaptation for one hertz.
    tau_a : float, default=100.0
        Time constant of the adaptation, in milliseconds.
    dt : float, default=0.1
        Time step, in milliseconds.
    backend : str, default="auto"
        ``"auto"`` or one of the names that :func:`backend_available` knows.

    Returns
    -------
    dict[str, object]
        ``adaptation``, ``phases`` and ``events`` after each step, ``a_final`` and ``phase_final``.

    Raises
    ------
    ValueError
        If an argument is refused, the backend is unknown or the state leaves the range of the model.
    RuntimeError
        If the backend that was asked for by name is not available here.
    FloatingPointError
        If a backend returns a malformed result or one that contradicts itself.
    """
    config = tuple(float(x) for x in (a, phase, onset_gain, rheobase, adaptation_slope, tau_a, dt))
    drive = np.ascontiguousarray(currents, dtype=np.float64)
    if drive.ndim != 1 or not np.isfinite(drive).all():
        raise ValueError("Benda-Herz current must be finite and one-dimensional")
    _python(config, drive[:0])
    selected = auto_backend() if backend == "auto" else backend
    if selected not in PARITY_ATOL:
        raise ValueError(f"unknown Benda-Herz backend: {selected}")
    rust = _rust_batch() if selected == "rust" else None
    if rust is None and not backend_available(selected):
        raise RuntimeError(f"{selected} Benda-Herz backend is unavailable")
    if selected == "python":
        result = _python(config, drive)
    elif rust is not None:
        result = rust(*config, drive)
    elif selected == "julia":
        result = importlib.import_module("sc_neurocore.accel.julia.neurons").simulate_benda_herz(
            drive, **dict(zip(_NAMES, config, strict=True))
        )
    else:
        result = cast(_Runner, _native_module(selected).simulate_benda_herz)(*config, drive)
    out: dict[str, object] = {}
    for key in ("adaptation", "phases"):
        values = np.ascontiguousarray(result[key], dtype=np.float64)
        if values.shape != (drive.size,) or not np.isfinite(values).all():
            raise FloatingPointError(f"Benda-Herz malformed {key}")
        out[key] = values
    events = np.ascontiguousarray(result["events"], dtype=np.int64)
    if events.shape != (drive.size,) or not np.isin(events, (0, 1)).all():
        raise FloatingPointError("Benda-Herz malformed events")
    out["events"] = events
    for trace_key, final_key, initial in (
        ("adaptation", "a_final", config[0]),
        ("phases", "phase_final", config[1]),
    ):
        value = float(cast(float, result[final_key]))
        trace = cast(npt.NDArray[np.float64], out[trace_key])
        expected = initial if not drive.size else float(trace[-1])
        if value != expected:
            raise FloatingPointError(f"Benda-Herz {final_key} disagrees with trace")
        out[final_key] = value
    return out


__all__ = ["KERNEL", "PARITY_ATOL", "auto_backend", "backend_available", "simulate_benda_herz"]
