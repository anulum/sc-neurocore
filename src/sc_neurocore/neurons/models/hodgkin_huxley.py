# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Hodgkin-Huxley 1952 — 4-ODE ion channel model

"""Hodgkin-Huxley 1952 four-equation ion-channel neuron.

The module holds its Python reference step and its native simulation paths.
"""

from __future__ import annotations

import importlib as _importlib
import math
import os as _os
from dataclasses import dataclass
from typing import Any, Literal, Optional, cast

import numpy as np
import numpy.typing as npt

from sc_neurocore.solvers import RK4Solver, RosenbrockEuler

try:
    _EngineCls: Optional[type[Any]] = _importlib.import_module(
        "sc_neurocore_engine"
    ).HodgkinHuxleyNeuron
    _HAS_RUST = True
except (ImportError, AttributeError):
    _EngineCls = None
    _HAS_RUST = False

_mojo_lib: Optional[Any] = None
_HAS_MOJO = False
_ACCEL_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..", "accel"))


def _ensure_mojo_loaded() -> bool:
    """Load the compiled Hodgkin-Huxley Mojo kernel when available."""
    from sc_neurocore.accel.mojo.native_library import load_mojo_library

    global _mojo_lib, _HAS_MOJO
    if _mojo_lib is not None:
        return True
    import ctypes

    library_path = _os.path.join(_ACCEL_ROOT, "mojo", "kernels", "libhodgkin_huxley.so")
    if not _os.path.isfile(library_path):
        return False
    try:
        library = load_mojo_library(library_path)
    except OSError:
        return False
    simulate = getattr(library, "hodgkin_huxley_simulate_c", None)
    if simulate is None:
        return False
    simulate.argtypes = [ctypes.c_double] * 13 + [
        ctypes.c_int64,
        ctypes.c_double,
        ctypes.c_int64,
    ]
    simulate.restype = ctypes.c_int64
    _mojo_lib = library
    _HAS_MOJO = True
    return True


_RUST_ENGINE_DEFAULTS: dict[str, float] = {
    "v": -65.0,
    "m": 0.05,
    "h": 0.6,
    "n": 0.32,
    "c_m": 1.0,
    "g_na": 120.0,
    "g_k": 36.0,
    "g_l": 0.3,
    "e_na": 50.0,
    "e_k": -77.0,
    "e_l": -54.4,
    "dt": 0.01,
    "v_threshold": 0.0,
}


@dataclass
class HodgkinHuxleyNeuron:
    """Hodgkin-Huxley 1952 — 4-ODE ion channel model.

    C_m dv/dt = -g_Na m³h(v-E_Na) - g_K n⁴(v-E_K) - g_L(v-E_L) + I
    dm/dt = α_m(1-m) - β_m·m
    dh/dt = α_h(1-h) - β_h·h
    dn/dt = α_n(1-n) - β_n·n

    Reference: Hodgkin, A.L. & Huxley, A.F. (1952). J. Physiol. 117:500–544.

    The source rest-relative voltage is shifted to the maintained modern
    absolute-voltage coordinate. The default production recurrence is the
    historical gate-first explicit-Euler profile; paired schemas separately
    represent simultaneous RK4. Public steps validate and commit atomically.

    Integrator options:
    - ``baseline_euler`` preserves the historical explicit-Euler sub-step path
    - ``rk4`` is an explicit higher-order alternative path over the same
      sub-step schedule
    - ``rosenbrock`` is a linearly implicit stiff-system path over the same
      Hodgkin-Huxley ODEs
    """

    v: float = -65.0
    m: float = 0.05
    h: float = 0.6
    n: float = 0.32
    c_m: float = 1.0
    g_na: float = 120.0
    g_k: float = 36.0
    g_l: float = 0.3
    e_na: float = 50.0
    e_k: float = -77.0
    e_l: float = -54.4
    dt: float = 0.01
    v_threshold: float = 0.0
    integrator: Literal["baseline_euler", "rk4", "rosenbrock"] = "baseline_euler"

    def __post_init__(self) -> None:
        """Refuse an unsupported integrator, then validate the runtime state."""
        if self.integrator not in {"baseline_euler", "rk4", "rosenbrock"}:
            raise ValueError(f"Unsupported integrator for HodgkinHuxleyNeuron: {self.integrator}")
        self._validate_runtime_state()

    @staticmethod
    def _finite_float(name: str, value: float) -> float:
        if isinstance(value, bool):
            raise TypeError(f"{name} must be a finite float")
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
        return value

    def _validate_runtime_state(self) -> None:
        for name in ("v", "m", "h", "n", "e_na", "e_k", "e_l", "v_threshold"):
            setattr(self, name, self._finite_float(name, getattr(self, name)))
        for name in ("c_m", "dt"):
            value = self._finite_float(name, getattr(self, name))
            if value <= 0.0:
                raise ValueError(f"{name} must be positive")
            setattr(self, name, value)
        for name in ("g_na", "g_k", "g_l"):
            value = self._finite_float(name, getattr(self, name))
            if value < 0.0:
                raise ValueError(f"{name} must be non-negative")
            setattr(self, name, value)
        if not self._candidate_valid((self.v, self.m, self.h, self.n)):
            raise ValueError("Hodgkin-Huxley initial state is outside finite physical bounds")

    @staticmethod
    def _candidate_valid(state: tuple[float, float, float, float]) -> bool:
        v, m, h, n = state
        return (
            all(math.isfinite(value) for value in state)
            and -250.0 <= v <= 250.0
            and -0.05 <= m <= 1.05
            and -0.05 <= h <= 1.05
            and -0.05 <= n <= 1.05
        )

    def _alpha_m(self, v: float) -> float:
        d = v + 40.0
        if abs(d) < 1e-7:
            return 1.0
        return float(0.1 * d / (1.0 - np.exp(-d / 10.0)))

    def _beta_m(self, v: float) -> float:
        return float(4.0 * np.exp(-(v + 65.0) / 18.0))

    def _alpha_h(self, v: float) -> float:
        return float(0.07 * np.exp(-(v + 65.0) / 20.0))

    def _beta_h(self, v: float) -> float:
        return float(1.0 / (1.0 + np.exp(-(v + 35.0) / 10.0)))

    def _alpha_n(self, v: float) -> float:
        d = v + 55.0
        if abs(d) < 1e-7:
            return 0.1
        return float(0.01 * d / (1.0 - np.exp(-d / 10.0)))

    def _beta_n(self, v: float) -> float:
        return float(0.125 * np.exp(-(v + 65.0) / 80.0))

    def step(self, current: float) -> int:
        """Advance one macro step and commit only a finite physical candidate."""
        current = self._finite_float("current", current)
        self._validate_runtime_state()
        v_prev = self.v
        previous = (self.v, self.m, self.h, self.n)
        try:
            if self.integrator == "baseline_euler":
                self._step_baseline_euler(current)
            elif self.integrator == "rk4":
                self._step_rk4(current)
            else:
                self._step_rosenbrock(current)
            if not self._candidate_valid((self.v, self.m, self.h, self.n)):
                raise FloatingPointError("Hodgkin-Huxley candidate left finite physical bounds")
        except OverflowError as error:
            self.v, self.m, self.h, self.n = previous
            message = "Hodgkin-Huxley candidate left finite physical bounds"
            raise FloatingPointError(message) from error
        except Exception:
            self.v, self.m, self.h, self.n = previous
            raise
        return 1 if (self.v >= self.v_threshold and v_prev < self.v_threshold) else 0

    def _matches_rust_engine_contract(self) -> bool:
        """Return whether the instance matches the Rust engine default contract."""
        if self.integrator != "baseline_euler":
            return False
        for name, expected in _RUST_ENGINE_DEFAULTS.items():
            if float(getattr(self, name)) != expected:
                return False
        return True

    def simulate(
        self, n_steps: int, current: float = 0.0, backend: str = "auto"
    ) -> tuple[npt.NDArray[np.float64], int]:
        """Advance ``n_steps`` updates, returning ``(v_trace, spikes)``.

        Rust requires the factory-default ``baseline_euler`` contract. The
        explicit Mojo path accepts the full maintained numeric state and
        parameter surface for ``baseline_euler`` through its compiled C ABI.
        Both transcendental paths use bounded-trace, event-exact parity.
        """
        if n_steps < 0:
            raise ValueError("n_steps must be non-negative")
        if backend not in ("auto", "python", "rust", "mojo"):
            raise ValueError(f"backend must be auto/python/rust/mojo, got {backend!r}")
        if not math.isfinite(current):
            raise ValueError("current must be finite")
        prefer_rust = backend == "rust" or (
            backend == "auto" and _HAS_RUST and self._matches_rust_engine_contract()
        )
        if backend == "mojo":
            if self.integrator != "baseline_euler":
                raise RuntimeError(
                    "Mojo HodgkinHuxley backend requires the baseline_euler integrator."
                )
            if not _ensure_mojo_loaded():
                raise RuntimeError(
                    "Mojo HodgkinHuxley backend requested but libhodgkin_huxley.so is not built; "
                    "run mojo build --emit shared-lib -o libhodgkin_huxley.so "
                    "hodgkin_huxley.mojo in accel/mojo/kernels."
                )
            trace, spikes, state = self._simulate_mojo(n_steps, current)
        elif prefer_rust:
            if not _HAS_RUST or _EngineCls is None:
                raise RuntimeError(
                    "Rust HodgkinHuxley backend requested but sc_neurocore_engine is unavailable."
                )
            if not self._matches_rust_engine_contract():
                raise RuntimeError(
                    "Rust HodgkinHuxley backend requires factory-default "
                    "baseline_euler parameters and initial state."
                )
            trace, spikes, state = self._simulate_rust(n_steps, current)
        else:
            # Named invariant (owner ruling 2026-12-31): a request for Rust enters the branch above, which
            # refuses it when the engine is absent.
            if backend == "rust":  # pragma: no cover - named invariant
                raise RuntimeError(
                    "Rust HodgkinHuxley backend requested but sc_neurocore_engine is unavailable."
                )
            trace, spikes, state = self._simulate_python(n_steps, current)
        self.v, self.m, self.h, self.n = state
        return trace, spikes

    def _simulate_python(
        self, n_steps: int, current: float
    ) -> tuple[npt.NDArray[np.float64], int, tuple[float, float, float, float]]:
        before = (self.v, self.m, self.h, self.n)
        trace = np.empty(n_steps, dtype=np.float64)
        spikes = 0
        try:
            for t in range(n_steps):
                spikes += self.step(current)
                trace[t] = self.v
        except Exception:
            self.v, self.m, self.h, self.n = before
            raise
        return trace, spikes, (self.v, self.m, self.h, self.n)

    def _simulate_rust(
        self, n_steps: int, current: float
    ) -> tuple[npt.NDArray[np.float64], int, tuple[float, float, float, float]]:
        assert _EngineCls is not None
        neuron = _EngineCls()
        trace = np.empty(n_steps, dtype=np.float64)
        spikes = 0
        for t in range(n_steps):
            spikes += int(neuron.step(float(current)))
            st = neuron.get_state()
            trace[t] = float(st["v"])
        st = neuron.get_state()
        return (
            trace,
            spikes,
            (float(st["v"]), float(st["m"]), float(st["h"]), float(st["n"])),
        )

    def _simulate_mojo(
        self, n_steps: int, current: float
    ) -> tuple[npt.NDArray[np.float64], int, tuple[float, float, float, float]]:
        assert _mojo_lib is not None
        output = np.empty(n_steps + 4, dtype=np.float64)
        result = int(
            _mojo_lib.hodgkin_huxley_simulate_c(
                self.v,
                self.m,
                self.h,
                self.n,
                self.c_m,
                self.g_na,
                self.g_k,
                self.g_l,
                self.e_na,
                self.e_k,
                self.e_l,
                self.dt,
                self.v_threshold,
                n_steps,
                current,
                output.ctypes.data,
            )
        )
        if result < 0:
            raise FloatingPointError("Mojo Hodgkin-Huxley kernel rejected the simulation")
        final = output[n_steps : n_steps + 4]
        state = cast(tuple[float, float, float, float], tuple(float(value) for value in final))
        return output[:n_steps].copy(), result, state

    def _rhs(self, _t: float, state: np.ndarray[Any, Any], current: float) -> np.ndarray[Any, Any]:
        v, m, h, n = (float(value) for value in state)
        am, bm = self._alpha_m(v), self._beta_m(v)
        ah, bh = self._alpha_h(v), self._beta_h(v)
        an, bn = self._alpha_n(v), self._beta_n(v)

        dm = am * (1.0 - m) - bm * m
        dh = ah * (1.0 - h) - bh * h
        dn = an * (1.0 - n) - bn * n

        i_na = self.g_na * m**3 * h * (v - self.e_na)
        i_k = self.g_k * n**4 * (v - self.e_k)
        i_l = self.g_l * (v - self.e_l)
        dv = (-i_na - i_k - i_l + current) / self.c_m
        return np.array([dv, dm, dh, dn], dtype=np.float64)

    def _step_baseline_euler(self, current: float) -> None:
        for _ in range(round(1.0 / self.dt)):
            am, bm = self._alpha_m(self.v), self._beta_m(self.v)
            ah, bh = self._alpha_h(self.v), self._beta_h(self.v)
            an, bn = self._alpha_n(self.v), self._beta_n(self.v)

            self.m += (am * (1 - self.m) - bm * self.m) * self.dt
            self.h += (ah * (1 - self.h) - bh * self.h) * self.dt
            self.n += (an * (1 - self.n) - bn * self.n) * self.dt

            i_na = self.g_na * self.m**3 * self.h * (self.v - self.e_na)
            i_k = self.g_k * self.n**4 * (self.v - self.e_k)
            i_l = self.g_l * (self.v - self.e_l)

            self.v += (-i_na - i_k - i_l + current) / self.c_m * self.dt

    def _step_rk4(self, current: float) -> None:
        solver = RK4Solver()
        state = np.array([self.v, self.m, self.h, self.n], dtype=np.float64)
        t = 0.0
        for _ in range(round(1.0 / self.dt)):
            state, dt_used = solver.step(
                lambda time, y: self._rhs(time, y, current),
                state,
                t,
                self.dt,
            )
            t += dt_used
        self.v, self.m, self.h, self.n = (float(value) for value in state)

    def _step_rosenbrock(self, current: float) -> None:
        solver = RosenbrockEuler()
        state = np.array([self.v, self.m, self.h, self.n], dtype=np.float64)
        t = 0.0
        for _ in range(round(1.0 / self.dt)):
            state, dt_used = solver.step(
                lambda time, y: self._rhs(time, y, current),
                state,
                t,
                self.dt,
            )
            t += dt_used
        self.v, self.m, self.h, self.n = (float(value) for value in state)

    def reset(self) -> None:
        """Restore the default state: v = -65.0 and (m, h, n) = (0.05, 0.6, 0.32)."""
        self.v = -65.0
        self.m = 0.05
        self.h = 0.6
        self.n = 0.32
