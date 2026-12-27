# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — IQIF acceleration backend loading and exact result validation

"""Load full-contract Rust, Julia, Go and Mojo IQIF batch backends."""

from __future__ import annotations

import ctypes
import importlib
from collections.abc import Callable
from pathlib import Path
from typing import Protocol, SupportsFloat, cast

import numpy as np
import numpy.typing as npt

from sc_neurocore.accel.backend_order import with_floor
from sc_neurocore.accel.backend_selection import select_backend_order
from sc_neurocore.accel.julia.kernel import JuliaKernel
from sc_neurocore.accel.mojo.isa_baseline import MOJO_TARGET_CPU
from sc_neurocore.accel.mojo.native_library import load_mojo_library
from sc_neurocore.accel.native_kernel import open_native_kernel
from sc_neurocore.accel.optional_lane import OptionalLane

IQIFResult = tuple[npt.NDArray[np.int64], int, int]
KERNEL = "iqif_integer_q03_batch"
_AUTO_BACKENDS = with_floor("python")


class _EngineRunner(Protocol):
    """Typed PyO3 IQIF batch boundary."""

    def __call__(
        self,
        v: int,
        v_rest: int,
        v_threshold: int,
        v_reset: int,
        a: int,
        b: int,
        v_max: int,
        v_min: int,
        n_steps: int,
        current: int,
    ) -> tuple[npt.NDArray[np.int64], int, int]: ...


def _load_engine_iqif() -> _EngineRunner:
    """Return the installed Rust engine's exact IQIF batch function."""
    engine = importlib.import_module("sc_neurocore_engine")
    return cast(_EngineRunner, engine.py_iqif_simulate)


try:
    _engine_simulate: _EngineRunner | None = _load_engine_iqif()
    _HAS_RUST = True
except (ImportError, AttributeError):
    _engine_simulate = None
    _HAS_RUST = False

_ACCEL_ROOT = Path(__file__).resolve().parent
_C_ARGUMENTS = [*[ctypes.c_int64] * 10, ctypes.c_void_p]


def _open_go() -> Callable[..., int]:
    """Open the C function of the Go library."""
    return open_native_kernel(
        _ACCEL_ROOT / "go" / "neurons" / "iqif" / "libiqif.so",
        "iqif_simulate_c",
        _C_ARGUMENTS,
        build="go build -buildmode=c-shared -o libiqif.so .",
    ).require()


def _open_mojo() -> Callable[..., int]:
    """Open the C function of the Mojo library."""
    return open_native_kernel(
        _ACCEL_ROOT / "mojo" / "kernels" / "libiqif.so",
        "iqif_simulate_c",
        _C_ARGUMENTS,
        build=(
            f"mojo build --emit shared-lib --target-cpu {MOJO_TARGET_CPU} -o libiqif.so iqif.mojo"
        ),
        load=load_mojo_library,
    ).require()


_JULIA = OptionalLane(
    "Julia IQIF module",
    JuliaKernel(_ACCEL_ROOT / "julia" / "neurons" / "iqif.jl", "IQIFAccel").require,
)
_GO = OptionalLane("Go IQIF library", _open_go)
_MOJO = OptionalLane("Mojo IQIF library", _open_mojo)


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


def backend_available(backend: str) -> bool:
    """Return whether one public execution lane is ready."""
    if backend == "rust":
        return _HAS_RUST and _engine_simulate is not None
    if backend == "julia":
        return ensure_julia_loaded()
    if backend == "go":
        return ensure_go_loaded()
    if backend == "mojo":
        return ensure_mojo_loaded()
    return backend == "python"


def auto_backend() -> str:
    """Choose the first available lane from committed measured evidence."""
    ordered = select_backend_order(KERNEL, static=_AUTO_BACKENDS)
    return next((backend for backend in ordered if backend_available(backend)), "python")


def normalise_result(
    trace: npt.ArrayLike,
    spikes: object,
    final_v: object,
    *,
    n_steps: int,
    v_min: int,
    v_max: int,
) -> IQIFResult:
    """Reject malformed or lossy backend output before narrowing to int64."""
    try:
        values = np.asarray(trace, dtype=np.float64)
        final_float = float(cast(SupportsFloat, final_v))
    except (TypeError, ValueError, OverflowError) as exc:
        raise FloatingPointError("IQIF backend returned non-numeric state.") from exc
    if values.ndim != 1 or values.shape != (n_steps,):
        raise FloatingPointError("IQIF backend returned a malformed voltage trace.")
    if (
        not np.isfinite(values).all()
        or not np.equal(values, np.trunc(values)).all()
        or not np.logical_and(values >= v_min, values <= v_max).all()
    ):
        raise FloatingPointError("IQIF backend returned non-integral or out-of-range voltage.")
    if (
        isinstance(final_v, bool)
        or not np.isfinite(final_float)
        or not final_float.is_integer()
        or not v_min <= final_float <= v_max
    ):
        raise FloatingPointError("IQIF backend returned an invalid final voltage.")
    if isinstance(spikes, bool):
        raise FloatingPointError("IQIF backend returned an invalid spike count.")
    try:
        spike_float = float(cast(SupportsFloat, spikes))
    except (TypeError, ValueError, OverflowError) as exc:
        raise FloatingPointError("IQIF backend returned an invalid spike count.") from exc
    if not np.isfinite(spike_float) or not spike_float.is_integer():
        raise FloatingPointError("IQIF backend returned an invalid spike count.")
    spike_count = int(spike_float)
    if not 0 <= spike_count <= n_steps:
        raise FloatingPointError("IQIF backend returned an invalid spike count.")
    final_int = int(final_float)
    if n_steps and int(values[-1]) != final_int:
        raise FloatingPointError("IQIF backend final voltage disagrees with its trace.")
    return np.ascontiguousarray(values, dtype=np.int64), spike_count, final_int


def simulate_rust(
    v: int,
    v_rest: int,
    v_threshold: int,
    v_reset: int,
    a: int,
    b: int,
    v_max: int,
    v_min: int,
    n_steps: int,
    current: int,
) -> IQIFResult:
    """Run the complete contract through the production Rust engine."""
    if _engine_simulate is None:
        raise RuntimeError("Rust IQIF engine is unavailable.")
    return normalise_result(
        *_engine_simulate(
            v,
            v_rest,
            v_threshold,
            v_reset,
            a,
            b,
            v_max,
            v_min,
            n_steps,
            current,
        ),
        n_steps=n_steps,
        v_min=v_min,
        v_max=v_max,
    )


def simulate_julia(
    v: int,
    v_rest: int,
    v_threshold: int,
    v_reset: int,
    a: int,
    b: int,
    v_max: int,
    v_min: int,
    n_steps: int,
    current: int,
) -> IQIFResult:
    """Run the complete contract through the committed Julia module."""
    result = _JULIA.require().simulate_trace(
        v,
        v_rest,
        v_threshold,
        v_reset,
        a,
        b,
        v_max,
        v_min,
        n_steps,
        current,
    )
    return normalise_result(
        result.trace,
        result.spikes,
        result.vf,
        n_steps=n_steps,
        v_min=v_min,
        v_max=v_max,
    )


def _simulate_c(
    kernel: Callable[..., int],
    lane: str,
    v: int,
    v_rest: int,
    v_threshold: int,
    v_reset: int,
    a: int,
    b: int,
    v_max: int,
    v_min: int,
    n_steps: int,
    current: int,
) -> IQIFResult:
    """Run the C function of one library, which returns its integers as Float64 values."""
    contract = (v, v_rest, v_threshold, v_reset, a, b, v_max, v_min, n_steps, current)
    output = np.empty(n_steps + 1, dtype=np.float64)
    spikes = -1
    # ctypes would pass the low 64 bits of a wider integer.
    if all(-(1 << 63) <= value < 1 << 63 for value in contract):
        spikes = kernel(*contract, output.ctypes.data)
    if spikes < 0:
        raise FloatingPointError(f"{lane} IQIF kernel rejected the contract.")
    return normalise_result(
        output[:n_steps],
        spikes,
        output[n_steps],
        n_steps=n_steps,
        v_min=v_min,
        v_max=v_max,
    )


def simulate_go(
    v: int,
    v_rest: int,
    v_threshold: int,
    v_reset: int,
    a: int,
    b: int,
    v_max: int,
    v_min: int,
    n_steps: int,
    current: int,
) -> IQIFResult:
    """Run the Go recurrence through its generated C ABI."""
    return _simulate_c(
        _GO.require(),
        "Go",
        v,
        v_rest,
        v_threshold,
        v_reset,
        a,
        b,
        v_max,
        v_min,
        n_steps,
        current,
    )


def simulate_mojo(
    v: int,
    v_rest: int,
    v_threshold: int,
    v_reset: int,
    a: int,
    b: int,
    v_max: int,
    v_min: int,
    n_steps: int,
    current: int,
) -> IQIFResult:
    """Run the Mojo recurrence through its shared-library ABI."""
    return _simulate_c(
        _MOJO.require(),
        "Mojo",
        v,
        v_rest,
        v_threshold,
        v_reset,
        a,
        b,
        v_max,
        v_min,
        n_steps,
        current,
    )
