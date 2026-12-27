# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Poisson acceleration backend loading and execution

"""Load full-contract seeded Rust, Julia, Go, and Mojo Poisson backends."""

from __future__ import annotations

import ctypes
import importlib
from collections.abc import Callable
from pathlib import Path
from typing import Protocol, cast

import numpy as np
import numpy.typing as npt

from sc_neurocore.accel.julia.kernel import JuliaKernel
from sc_neurocore.accel.mojo.isa_baseline import MOJO_TARGET_CPU
from sc_neurocore.accel.mojo.native_library import load_mojo_library
from sc_neurocore.accel.native_kernel import open_native_kernel
from sc_neurocore.accel.optional_lane import OptionalLane

PoissonResult = tuple[npt.NDArray[np.uint8], int]


class _EngineRunner(Protocol):
    """Typed PyO3 batch boundary."""

    def __call__(
        self,
        rate_hz: float,
        dt_ms: float,
        rng_state: int,
        n_steps: int,
        rate_override: float,
    ) -> tuple[npt.NDArray[np.uint8], int]: ...


def _load_engine_poisson() -> _EngineRunner:
    """Return the installed Rust engine's complete seeded batch function."""
    engine = importlib.import_module("sc_neurocore_engine")
    return cast(_EngineRunner, engine.py_poisson_simulate)


try:
    _engine_simulate: _EngineRunner | None = _load_engine_poisson()
    _HAS_RUST = True
except (ImportError, AttributeError):
    _engine_simulate = None
    _HAS_RUST = False

_ACCEL_ROOT = Path(__file__).resolve().parent


def _open_go() -> Callable[..., int]:
    """Open the C function of the Go library, which takes 16 bits of the RNG state."""
    return open_native_kernel(
        _ACCEL_ROOT / "go" / "neurons" / "poisson" / "libpoisson.so",
        "poisson_simulate_c",
        [
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_uint16,
            ctypes.c_int64,
            ctypes.c_double,
            ctypes.c_void_p,
        ],
        build="go build -buildmode=c-shared -o libpoisson.so .",
    ).require()


def _open_mojo() -> Callable[..., int]:
    """Open the C function of the Mojo library, whose integers have 64 bits."""
    return open_native_kernel(
        _ACCEL_ROOT / "mojo" / "kernels" / "libpoisson.so",
        "poisson_simulate_c",
        [
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_double,
            ctypes.c_void_p,
        ],
        build=(
            f"mojo build --emit shared-lib --target-cpu {MOJO_TARGET_CPU} "
            "-o libpoisson.so poisson.mojo"
        ),
        load=load_mojo_library,
    ).require()


_JULIA = OptionalLane(
    "Julia Poisson module",
    JuliaKernel(_ACCEL_ROOT / "julia" / "neurons" / "poisson.jl", "PoissonAccel").require,
)
_GO = OptionalLane("Go Poisson library", _open_go)
_MOJO = OptionalLane("Mojo Poisson library", _open_mojo)


def ensure_julia_loaded() -> bool:
    """Start Julia and load the committed module unless that is done.

    Returns
    -------
    bool
        Whether the module can be called. It cannot where ``juliacall`` is not installed, where
        Julia does not start or does not take the source, and where the source is missing.
    """
    return _JULIA.load()


def ensure_go_loaded() -> bool:
    """Load the Go library unless that is done.

    Returns
    -------
    bool
        Whether the library can be called. It cannot when it is not built, is damaged or was built
        from other sources.
    """
    return _GO.load()


def ensure_mojo_loaded() -> bool:
    """Load the Mojo library unless that is done.

    Returns
    -------
    bool
        Whether the library can be called. It cannot when it is not built, is damaged, was built
        from other sources or needs a newer processor.
    """
    return _MOJO.load()


def _normalise_result(events: npt.ArrayLike, final_rng: int | float) -> PoissonResult:
    """Validate and normalise one native event/RNG result."""
    try:
        event_values = np.asarray(events, dtype=np.float64)
        final_rng_value = float(final_rng)
    except (TypeError, ValueError, OverflowError) as exc:
        raise FloatingPointError("Poisson backend returned non-numeric state.") from exc
    if event_values.ndim != 1:
        raise FloatingPointError("Poisson backend returned a malformed event trace.")
    if not np.isfinite(event_values).all() or not np.isin(event_values, (0.0, 1.0)).all():
        raise FloatingPointError("Poisson backend returned non-binary events.")
    if (
        isinstance(final_rng, bool)
        or not np.isfinite(final_rng_value)
        or not final_rng_value.is_integer()
        or not 1 <= final_rng_value <= 0xFFFF
    ):
        raise FloatingPointError("Poisson backend returned an invalid LFSR state.")
    return np.ascontiguousarray(event_values, dtype=np.uint8), int(final_rng_value)


def simulate_rust(
    rate_hz: float,
    dt_ms: float,
    rng_state: int,
    n_steps: int,
    rate_override: float,
) -> PoissonResult:
    """Run the complete contract through the production Rust engine.

    Parameters
    ----------
    rate_hz : float
        Configured homogeneous rate in hertz.
    dt_ms : float
        Bin width in milliseconds.
    rng_state : int
        Non-zero 16-bit LFSR state at batch entry.
    n_steps : int
        Number of binary time bins to generate.
    rate_override : float
        Batch rate in hertz, or a negative value to select ``rate_hz``.

    Returns
    -------
    PoissonResult
        The contiguous ``uint8`` event trace and the non-zero 16-bit LFSR state at batch exit.

    Raises
    ------
    RuntimeError
        If the Rust engine boundary is unavailable.

    Notes
    -----
    Malformed event or RNG data of the engine end in a ``FloatingPointError``.
    """
    simulate = _engine_simulate
    if simulate is None:
        raise RuntimeError("Rust Poisson engine is unavailable.")
    return _normalise_result(*simulate(rate_hz, dt_ms, rng_state, n_steps, rate_override))


def simulate_julia(
    rate_hz: float,
    dt_ms: float,
    rng_state: int,
    n_steps: int,
    rate_override: float,
) -> PoissonResult:
    """Run the committed Julia recurrence with the complete contract.

    Parameters
    ----------
    rate_hz : float
        Configured homogeneous rate in hertz.
    dt_ms : float
        Bin width in milliseconds.
    rng_state : int
        Non-zero 16-bit LFSR state at batch entry.
    n_steps : int
        Number of binary time bins to generate.
    rate_override : float
        Batch rate in hertz, or a negative value to select ``rate_hz``.

    Returns
    -------
    PoissonResult
        The contiguous ``uint8`` event trace and the non-zero 16-bit LFSR state at batch exit.

    Notes
    -----
    A host that cannot run the Julia module gets a ``RuntimeError`` that names the reason.
    Malformed event or RNG data of the module end in a ``FloatingPointError``.
    """
    result = _JULIA.require().simulate_trace(rate_hz, dt_ms, rng_state, n_steps, rate_override)
    return _normalise_result(result.events, result.rng_state_f)


def _simulate_c(
    kernel: Callable[..., int],
    lane: str,
    rate_hz: float,
    dt_ms: float,
    rng_state: int,
    n_steps: int,
    rate_override: float,
) -> PoissonResult:
    """Run the C function of one library and compare its count with its trace."""
    output = np.empty(n_steps + 1, dtype=np.float64)
    spikes = -1
    # The Go kernel would take a wider state by its low 16 bits.
    if 1 <= rng_state <= 0xFFFF:
        spikes = kernel(rate_hz, dt_ms, rng_state, n_steps, rate_override, output.ctypes.data)
    if spikes < 0:
        raise FloatingPointError(f"{lane} Poisson kernel rejected the contract.")
    result = _normalise_result(output[:n_steps], output[n_steps])
    if spikes != int(np.sum(result[0], dtype=np.int64)):
        raise FloatingPointError("Poisson C ABI spike count disagrees with its event trace.")
    return result


def simulate_go(
    rate_hz: float,
    dt_ms: float,
    rng_state: int,
    n_steps: int,
    rate_override: float,
) -> PoissonResult:
    """Run the Go recurrence through its generated C ABI.

    Parameters
    ----------
    rate_hz : float
        Configured homogeneous rate in hertz.
    dt_ms : float
        Bin width in milliseconds.
    rng_state : int
        Non-zero 16-bit LFSR state at batch entry.
    n_steps : int
        Number of binary time bins to generate.
    rate_override : float
        Batch rate in hertz, or a negative value to select ``rate_hz``.

    Returns
    -------
    PoissonResult
        The contiguous ``uint8`` event trace and the non-zero 16-bit LFSR state at batch exit.

    Notes
    -----
    A ``RuntimeError`` names the reason why the Go library is unavailable and the command that
    builds it. A contract that the kernel rejects and inconsistent data end in a
    ``FloatingPointError``.
    """
    return _simulate_c(_GO.require(), "Go", rate_hz, dt_ms, rng_state, n_steps, rate_override)


def simulate_mojo(
    rate_hz: float,
    dt_ms: float,
    rng_state: int,
    n_steps: int,
    rate_override: float,
) -> PoissonResult:
    """Run the Mojo recurrence through its shared-library ABI.

    Parameters
    ----------
    rate_hz : float
        Configured homogeneous rate in hertz.
    dt_ms : float
        Bin width in milliseconds.
    rng_state : int
        Non-zero 16-bit LFSR state at batch entry.
    n_steps : int
        Number of binary time bins to generate.
    rate_override : float
        Batch rate in hertz, or a negative value to select ``rate_hz``.

    Returns
    -------
    PoissonResult
        The contiguous ``uint8`` event trace and the non-zero 16-bit LFSR state at batch exit.

    Notes
    -----
    A ``RuntimeError`` names the reason why the Mojo library is unavailable and the command that
    builds it. A contract that the kernel rejects and inconsistent data end in a
    ``FloatingPointError``.
    """
    return _simulate_c(_MOJO.require(), "Mojo", rate_hz, dt_ms, rng_state, n_steps, rate_override)
