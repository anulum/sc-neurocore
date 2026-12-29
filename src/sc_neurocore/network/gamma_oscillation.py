# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Gamma oscillation circuit (PING, conductance-based)

"""Pyramidal-Interneuron Network Gamma (PING) oscillation circuit.

Leaky integrate-and-fire cells with AMPA and GABA conductances. The mechanism is that of
Whittington et al. 1995 (Nature 373:612-615) and Börgers & Kopell 2003 (Neural Comp. 15:509-538):
excitatory cells drive inhibitory cells, whose volley silences the excitatory cells until its
conductance has decayed. The cells, the weights and the drive are not those of either paper; the
weights were chosen so that the default circuit runs near 40 Hz.

Each cell follows:

    C_m dV/dt = -g_L (V - E_L)
                - g_AMPA (V - E_AMPA)        # E inputs onto E and I
                - g_GABA (V - E_GABA)        # I inputs onto E and I
                + I_drive
                + sigma * sqrt(dt) * xi(t)

It spikes when V reaches ``v_threshold`` and stays at ``v_reset`` for ``t_refrac``. Each spike of a
population adds a step to one conductance of every cell, which decays exponentially:

    dg_AMPA/dt = -g_AMPA / tau_AMPA + w_AMPA * Σ delta(t - t_spike^pre_E)
    dg_GABA/dt = -g_GABA / tau_GABA + w_GABA * Σ delta(t - t_spike^pre_I)

The frequency follows the drive of the excitatory cells as well as ``tau_gaba``: with the other
defaults it is 12 Hz at a drive of 1.4 µA/cm², 40 Hz at 2.0 and 83 Hz at 3.0.

Usage:

    ping = PINGCircuit(n_excitatory=80, n_inhibitory=20)
    spikes_e_log = []
    spikes_i_log = []
    for _ in range(2000):                       # 200 ms at dt=0.1
        e, i = ping.step(dt=0.1)
        spikes_e_log.append(e)
        spikes_i_log.append(i)
    freq_hz = ping.dominant_frequency(spikes_e_log, dt=0.1)
    assert 30.0 <= freq_hz <= 80.0              # gamma band
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

# The Rust kernel `py_ping_step` of the compiled engine. The compiled submodule is asked first,
# because a source checkout can put the Python wrapper of the engine, which does not name every
# kernel, before the installed package. `importlib` keeps the binding a plain assignment.
import importlib as _importlib

_rust_ping_step: Callable[..., Any] | None = None
_HAS_RUST_PING_STEP = False
try:
    _rust_ping_step = _importlib.import_module(
        "sc_neurocore_engine.sc_neurocore_engine"
    ).py_ping_step
    _HAS_RUST_PING_STEP = True
except (ImportError, AttributeError):
    try:
        _rust_ping_step = _importlib.import_module("sc_neurocore_engine").py_ping_step
        _HAS_RUST_PING_STEP = True
    except (ImportError, AttributeError):
        pass

import ctypes
import logging
import os
from sc_neurocore.accel.batch_status import check_batch_status
from sc_neurocore.accel.mojo.native_library import load_mojo_library
from sc_neurocore.utils.steps import steps_within

_logger = logging.getLogger(__name__)

# Importing juliacall resolves and, on a machine without one, installs a Julia
# environment. Doing that here meant `import sc_neurocore.network` provisioned
# Julia for a caller who had only imported a package, so the Julia kernel is
# loaded on first use of a circuit instead.
_julia_ping_step: Callable[..., Any] | None = None
_HAS_JULIA_PING_STEP = False
_JULIA_PING_LOADED = False


def _ensure_julia_ping_step() -> None:
    """Load the Julia PING kernel once, on first use.

    The load runs at most once, so a handle that a caller has replaced since keeps its value.
    """
    global _julia_ping_step, _HAS_JULIA_PING_STEP, _JULIA_PING_LOADED
    if _JULIA_PING_LOADED:
        return
    _JULIA_PING_LOADED = True
    try:
        from juliacall import Main as jl

        kernel = os.path.abspath(
            os.path.join(
                os.path.dirname(__file__), "..", "accel", "julia", "network", "gamma_oscillation.jl"
            )
        )
        if os.path.exists(kernel):
            jl.seval(f'include("{kernel}")')
            _julia_ping_step = jl.GammaOscillationAccel.py_ping_step
            _HAS_JULIA_PING_STEP = True
    except Exception as error:
        _logger.debug("Julia PING accel unavailable: %r", error)


_go_ping_step: Any = None  # ctypes function pointer; precise type varies
_HAS_GO_PING_STEP = False
try:
    _go_ping_lib = os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            "..",
            "accel",
            "go",
            "gamma_oscillation",
            "libgamma_oscillation.so",
        )
    )
    if os.path.exists(_go_ping_lib):
        _go_lib = ctypes.CDLL(_go_ping_lib)
        _go_ping_step = _go_lib.py_ping_step_c
        _go_ping_step.restype = ctypes.c_int
        _HAS_GO_PING_STEP = True
except Exception as _go_err:
    _logger.debug("Go PING accel unavailable: %r", _go_err)

_mojo_ping_step: Any = None  # ctypes function pointer; precise type varies
_HAS_MOJO_PING_STEP = False
try:
    _mojo_ping_lib = os.path.abspath(
        os.path.join(
            os.path.dirname(__file__), "..", "accel", "mojo", "kernels", "libgamma_oscillation.so"
        )
    )
    if os.path.exists(_mojo_ping_lib):
        _mojo_lib = load_mojo_library(_mojo_ping_lib)
        _mojo_ping_step = _mojo_lib.py_ping_step
        _mojo_ping_step.restype = ctypes.c_longlong
        _HAS_MOJO_PING_STEP = True
except Exception as _mojo_err:
    _logger.debug("Mojo PING accel unavailable: %r", _mojo_err)

_DEFAULT_C_M = 1.0  # µF/cm²
_DEFAULT_G_L = 0.1  # mS/cm²
_DEFAULT_E_L = -67.0  # mV
_DEFAULT_E_AMPA = 0.0  # mV
_DEFAULT_E_GABA = -80.0  # mV
_DEFAULT_V_THRESH = -52.0  # mV
_DEFAULT_V_RESET = -67.0  # mV
_DEFAULT_T_REFRAC = 2.0  # ms
_DEFAULT_TAU_AMPA = 3.0  # ms
_DEFAULT_TAU_GABA = 9.0  # ms


# A line of the spectrum counts as a line of the same rhythm from this part of the strongest one on.
# Over 294 circuits with a regular rhythm every value from 0.4 to 0.8 gave the frequency of the volleys.
_COMPARABLE_LINE = 0.6


@dataclass
class PINGCircuit:
    """Circuit of excitatory and inhibitory cells that oscillates in the gamma band.

    Attributes
    ----------
    n_excitatory : int, default=80
        Number of excitatory cells.
    n_inhibitory : int, default=20
        Number of inhibitory cells.
    c_m : float, default=_DEFAULT_C_M
        Membrane capacitance in µF/cm².
    g_l : float, default=_DEFAULT_G_L
        Leak conductance in mS/cm².
    e_l : float, default=_DEFAULT_E_L
        Leak reversal potential in mV.
    e_ampa : float, default=_DEFAULT_E_AMPA
        Reversal potential of the excitatory conductance in mV.
    e_gaba : float, default=_DEFAULT_E_GABA
        Reversal potential of the inhibitory conductance in mV.
    v_threshold : float, default=_DEFAULT_V_THRESH
        Spike threshold in mV.
    v_reset : float, default=_DEFAULT_V_RESET
        Voltage after a spike in mV.
    t_refrac : float, default=_DEFAULT_T_REFRAC
        Absolute refractory period in ms.
    tau_ampa : float, default=_DEFAULT_TAU_AMPA
        Decay time of the excitatory conductance in ms.
    tau_gaba : float, default=_DEFAULT_TAU_GABA
        Decay time of the inhibitory conductance in ms.
    w_ee : float, default=0.0006
        Conductance step per spike, excitatory to excitatory, for 80 excitatory cells.
    w_ei : float, default=0.003
        Conductance step per spike, excitatory to inhibitory, for 80 excitatory cells.
    w_ie : float, default=0.005
        Conductance step per spike, inhibitory to excitatory, for 20 inhibitory cells.
    w_ii : float, default=0.01
        Conductance step per spike, inhibitory to inhibitory, for 20 inhibitory cells.
    i_drive_e_mean : float, default=2.0
        Mean drive of the excitatory cells in µA/cm². It sets the frequency.
    i_drive_e_sigma : float, default=0.05
        Spread of that drive between the cells.
    i_drive_i_mean : float, default=0.0
        Mean drive of the inhibitory cells; at zero they fire only when excitatory cells drive them.
    i_drive_i_sigma : float, default=0.05
        Spread of that drive between the cells.
    sigma_e : float, default=0.10
        Membrane noise of the excitatory cells.
    sigma_i : float, default=0.05
        Membrane noise of the inhibitory cells.
    seed : int, default=42
        Seed of the circuit's own generator.
    backend : str, default="auto"
        ``"auto"`` takes the Rust kernel when it is built and Python otherwise; ``"python"``,
        ``"rust"``, ``"julia"``, ``"go"`` and ``"mojo"`` name one kernel. Julia is loaded only for
        ``"julia"``.
    v_e : np.ndarray[Any, Any], default=field(default_factory=lambda: np.zeros(0), repr=False)
        Voltages of the excitatory cells.
    v_i : np.ndarray[Any, Any], default=field(default_factory=lambda: np.zeros(0), repr=False)
        Voltages of the inhibitory cells.
    g_ampa_e : np.ndarray[Any, Any], default=field(default_factory=lambda: np.zeros(0), repr=False)
        Excitatory conductance of the excitatory cells.
    g_ampa_i : np.ndarray[Any, Any], default=field(default_factory=lambda: np.zeros(0), repr=False)
        Excitatory conductance of the inhibitory cells.
    g_gaba_e : np.ndarray[Any, Any], default=field(default_factory=lambda: np.zeros(0), repr=False)
        Inhibitory conductance of the excitatory cells.
    g_gaba_i : np.ndarray[Any, Any], default=field(default_factory=lambda: np.zeros(0), repr=False)
        Inhibitory conductance of the inhibitory cells.
    refrac_e : np.ndarray[Any, Any], default=field(default_factory=lambda: np.zeros(0), repr=False)
        Remaining refractory time of the excitatory cells in ms.
    refrac_i : np.ndarray[Any, Any], default=field(default_factory=lambda: np.zeros(0), repr=False)
        Remaining refractory time of the inhibitory cells in ms.
    i_drive_e : np.ndarray[Any, Any], default=field(default_factory=lambda: np.zeros(0), repr=False)
        Drive of each excitatory cell, constant during a run.
    i_drive_i : np.ndarray[Any, Any], default=field(default_factory=lambda: np.zeros(0), repr=False)
        Drive of each inhibitory cell, constant during a run.
    """

    n_excitatory: int = 80
    n_inhibitory: int = 20

    # Membrane.
    c_m: float = _DEFAULT_C_M
    g_l: float = _DEFAULT_G_L
    e_l: float = _DEFAULT_E_L
    e_ampa: float = _DEFAULT_E_AMPA
    e_gaba: float = _DEFAULT_E_GABA
    v_threshold: float = _DEFAULT_V_THRESH
    v_reset: float = _DEFAULT_V_RESET
    t_refrac: float = _DEFAULT_T_REFRAC

    # Synaptic time constants.
    tau_ampa: float = _DEFAULT_TAU_AMPA
    tau_gaba: float = _DEFAULT_TAU_GABA

    # Conductance step per spike, applied to every cell of the target population. The values give
    # about 40 Hz at the default sizes and drive.
    w_ee: float = 0.0006  # E → E (recurrent excitation)
    w_ei: float = 0.003  # E → I (gain loop forward)
    w_ie: float = 0.005  # I → E (gain loop feedback)
    w_ii: float = 0.01  # I → I (lateral inhibition)

    # Drive in µA/cm², drawn once per cell around the mean.
    i_drive_e_mean: float = 2.0
    i_drive_e_sigma: float = 0.05
    i_drive_i_mean: float = 0.0
    i_drive_i_sigma: float = 0.05

    # Membrane noise (µA/cm²·ms^½). Wraps a √dt term inside `step`.
    sigma_e: float = 0.10
    sigma_i: float = 0.05

    seed: int = 42

    backend: str = "auto"

    # State (sized and populated by __post_init__; the empty-array
    # defaults exist only so mypy sees the fields as plain ndarray
    # instead of ndarray | None, which would force a narrowing
    # assertion at every usage site).
    v_e: np.ndarray[Any, Any] = field(default_factory=lambda: np.zeros(0), repr=False)
    v_i: np.ndarray[Any, Any] = field(default_factory=lambda: np.zeros(0), repr=False)
    g_ampa_e: np.ndarray[Any, Any] = field(default_factory=lambda: np.zeros(0), repr=False)
    g_ampa_i: np.ndarray[Any, Any] = field(default_factory=lambda: np.zeros(0), repr=False)
    g_gaba_e: np.ndarray[Any, Any] = field(default_factory=lambda: np.zeros(0), repr=False)
    g_gaba_i: np.ndarray[Any, Any] = field(default_factory=lambda: np.zeros(0), repr=False)
    refrac_e: np.ndarray[Any, Any] = field(default_factory=lambda: np.zeros(0), repr=False)
    refrac_i: np.ndarray[Any, Any] = field(default_factory=lambda: np.zeros(0), repr=False)
    i_drive_e: np.ndarray[Any, Any] = field(default_factory=lambda: np.zeros(0), repr=False)
    i_drive_i: np.ndarray[Any, Any] = field(default_factory=lambda: np.zeros(0), repr=False)

    def __post_init__(self) -> None:
        """Validate the population sizes and initialise oscillator state."""
        if self.n_excitatory <= 0 or self.n_inhibitory <= 0:
            raise ValueError("PINGCircuit needs at least 1 E and 1 I neuron")
        self._rng = np.random.default_rng(self.seed)
        # The weights hold for 80 and 20 cells. Scaled by the sizes, a volley of a whole population
        # adds the same conductance in a circuit of any size.
        self._w_ee_eff = self.w_ee * (80.0 / self.n_excitatory)
        self._w_ei_eff = self.w_ei * (80.0 / self.n_excitatory)
        self._w_ie_eff = self.w_ie * (20.0 / self.n_inhibitory)
        self._w_ii_eff = self.w_ii * (20.0 / self.n_inhibitory)

        # A named kernel that is missing raises; it is never replaced by another one.
        if self.backend not in {"auto", "rust", "python", "julia", "go", "mojo"}:
            raise ValueError(
                f"backend must be one of 'auto'|'rust'|'python'|'julia'|'go'|'mojo', got {self.backend!r}"
            )
        if self.backend == "julia":
            _ensure_julia_ping_step()
        if self.backend == "rust" and not _HAS_RUST_PING_STEP:
            raise RuntimeError(
                "backend='rust' requested but `sc_neurocore_engine.py_ping_step` is not available"
            )
        if self.backend == "julia" and not _HAS_JULIA_PING_STEP:
            raise RuntimeError("backend='julia' requested but julia kernel is not available")
        if self.backend == "go" and not _HAS_GO_PING_STEP:
            raise RuntimeError("backend='go' requested but go kernel is not available")
        if self.backend == "mojo" and not _HAS_MOJO_PING_STEP:
            raise RuntimeError("backend='mojo' requested but mojo kernel is not available")

        self._use_rust = self.backend == "rust" or (self.backend == "auto" and _HAS_RUST_PING_STEP)
        self._use_julia = self.backend == "julia"
        self._use_go = self.backend == "go"
        self._use_mojo = self.backend == "mojo"
        # Initial V drawn near E_L with small jitter, so spike onset
        # is asynchronous.
        self.v_e = self.e_l + self._rng.uniform(-2.0, 2.0, self.n_excitatory)
        self.v_i = self.e_l + self._rng.uniform(-2.0, 2.0, self.n_inhibitory)
        self.g_ampa_e = np.zeros(self.n_excitatory, dtype=np.float64)
        self.g_ampa_i = np.zeros(self.n_inhibitory, dtype=np.float64)
        self.g_gaba_e = np.zeros(self.n_excitatory, dtype=np.float64)
        self.g_gaba_i = np.zeros(self.n_inhibitory, dtype=np.float64)
        self.refrac_e = np.zeros(self.n_excitatory, dtype=np.float64)
        self.refrac_i = np.zeros(self.n_inhibitory, dtype=np.float64)
        # Per-neuron heterogeneous drive (constant for the run).
        self.i_drive_e = self._rng.normal(
            self.i_drive_e_mean,
            self.i_drive_e_sigma,
            self.n_excitatory,
        )
        self.i_drive_i = self._rng.normal(
            self.i_drive_i_mean,
            self.i_drive_i_sigma,
            self.n_inhibitory,
        )

    # ── Single timestep ──────────────────────────────────────────

    def step(self, dt: float = 0.1) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        """Advance the circuit by one time step.

        Parameters
        ----------
        dt : float, default=0.1
            Length of the step in ms.

        Returns
        -------
        tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]
            Which excitatory and which inhibitory cells spiked, as boolean arrays.
        """
        if self._use_rust:
            return self._step_rust(dt)
        if self._use_julia:
            return self._step_julia(dt)
        if self._use_go:
            return self._step_go(dt)
        if self._use_mojo:
            return self._step_mojo(dt)
        return self._step_python(dt)

    def _step_rust(self, dt: float) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        """Run the Rust kernel for one step.

        The noise is drawn in Python in the same order as on the Python path, so both give the same
        spikes for a seed; the voltages differ by rounding only. The conductances of the target
        cells are updated in Python.
        """
        assert _rust_ping_step is not None  # gated by self._use_rust
        assert (
            self.v_e is not None
            and self.v_i is not None
            and self.g_ampa_e is not None
            and self.g_ampa_i is not None
            and self.g_gaba_e is not None
            and self.g_gaba_i is not None
            and self.refrac_e is not None
            and self.refrac_i is not None
            and self.i_drive_e is not None
            and self.i_drive_i is not None
        )
        xi_e = self._rng.standard_normal(self.n_excitatory)
        xi_i = self._rng.standard_normal(self.n_inhibitory)
        spikes_e_u8 = np.zeros(self.n_excitatory, dtype=np.uint8)
        spikes_i_u8 = np.zeros(self.n_inhibitory, dtype=np.uint8)
        n_e_spikes, n_i_spikes = _rust_ping_step(
            self.v_e,
            self.g_ampa_e,
            self.g_gaba_e,
            self.refrac_e,
            self.i_drive_e,
            xi_e,
            spikes_e_u8,
            self.v_i,
            self.g_ampa_i,
            self.g_gaba_i,
            self.refrac_i,
            self.i_drive_i,
            xi_i,
            spikes_i_u8,
            self.e_l,
            self.e_ampa,
            self.e_gaba,
            self.g_l,
            self.c_m,
            self.v_threshold,
            self.v_reset,
            self.t_refrac,
            self.tau_ampa,
            self.tau_gaba,
            self.sigma_e,
            self.sigma_i,
            dt,
        )
        # Cross-population conductance propagation (same as Python path).
        if n_e_spikes > 0:
            self.g_ampa_e += self._w_ee_eff * n_e_spikes
            self.g_ampa_i += self._w_ei_eff * n_e_spikes
        if n_i_spikes > 0:
            self.g_gaba_e += self._w_ie_eff * n_i_spikes
            self.g_gaba_i += self._w_ii_eff * n_i_spikes
        return spikes_e_u8.astype(bool), spikes_i_u8.astype(bool)

    def _step_julia(self, dt: float) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        assert _julia_ping_step is not None, "backend='julia' but _julia_ping_step is not loaded"
        xi_e = self._rng.standard_normal(self.n_excitatory)
        xi_i = self._rng.standard_normal(self.n_inhibitory)
        spikes_e_u8 = np.zeros(self.n_excitatory, dtype=np.uint8)
        spikes_i_u8 = np.zeros(self.n_inhibitory, dtype=np.uint8)
        n_e_spikes, n_i_spikes = _julia_ping_step(
            self.v_e,
            self.g_ampa_e,
            self.g_gaba_e,
            self.refrac_e,
            self.i_drive_e,
            xi_e,
            spikes_e_u8,
            self.v_i,
            self.g_ampa_i,
            self.g_gaba_i,
            self.refrac_i,
            self.i_drive_i,
            xi_i,
            spikes_i_u8,
            float(self.e_l),
            float(self.e_ampa),
            float(self.e_gaba),
            float(self.g_l),
            float(self.c_m),
            float(self.v_threshold),
            float(self.v_reset),
            float(self.t_refrac),
            float(self.tau_ampa),
            float(self.tau_gaba),
            float(self.sigma_e),
            float(self.sigma_i),
            float(dt),
        )
        if n_e_spikes > 0:
            self.g_ampa_e += self._w_ee_eff * n_e_spikes
            self.g_ampa_i += self._w_ei_eff * n_e_spikes
        if n_i_spikes > 0:
            self.g_gaba_e += self._w_ie_eff * n_i_spikes
            self.g_gaba_i += self._w_ii_eff * n_i_spikes
        return spikes_e_u8.astype(bool), spikes_i_u8.astype(bool)

    def _step_go(self, dt: float) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        assert _go_ping_step is not None, "backend='go' but _go_ping_step is not loaded"
        xi_e = self._rng.standard_normal(self.n_excitatory)
        xi_i = self._rng.standard_normal(self.n_inhibitory)
        spikes_e_u8 = np.zeros(self.n_excitatory, dtype=np.uint8)
        spikes_i_u8 = np.zeros(self.n_inhibitory, dtype=np.uint8)
        out_n_e = ctypes.c_uint32(0)
        out_n_i = ctypes.c_uint32(0)

        _go_ping_step.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
            np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
            np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
            np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
            np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
            np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
            np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS"),
            np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
            np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
            np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
            np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
            np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
            np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
            np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS"),
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
        ]

        check_batch_status(
            "py_ping_step_c",
            _go_ping_step(
                self.n_excitatory,
                self.n_inhibitory,
                self.v_e,
                self.g_ampa_e,
                self.g_gaba_e,
                self.refrac_e,
                self.i_drive_e,
                xi_e,
                spikes_e_u8,
                self.v_i,
                self.g_ampa_i,
                self.g_gaba_i,
                self.refrac_i,
                self.i_drive_i,
                xi_i,
                spikes_i_u8,
                self.e_l,
                self.e_ampa,
                self.e_gaba,
                self.g_l,
                self.c_m,
                self.v_threshold,
                self.v_reset,
                self.t_refrac,
                self.tau_ampa,
                self.tau_gaba,
                self.sigma_e,
                self.sigma_i,
                dt,
                ctypes.byref(out_n_e),
                ctypes.byref(out_n_i),
            ),
        )
        n_e_spikes = out_n_e.value
        n_i_spikes = out_n_i.value

        if n_e_spikes > 0:
            self.g_ampa_e += self._w_ee_eff * n_e_spikes
            self.g_ampa_i += self._w_ei_eff * n_e_spikes
        if n_i_spikes > 0:
            self.g_gaba_e += self._w_ie_eff * n_i_spikes
            self.g_gaba_i += self._w_ii_eff * n_i_spikes
        return spikes_e_u8.astype(bool), spikes_i_u8.astype(bool)

    def _step_mojo(self, dt: float) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        assert _mojo_ping_step is not None, "backend='mojo' but _mojo_ping_step is not loaded"
        xi_e = self._rng.standard_normal(self.n_excitatory)
        xi_i = self._rng.standard_normal(self.n_inhibitory)
        spikes_e_u8 = np.zeros(self.n_excitatory, dtype=np.uint8)
        spikes_i_u8 = np.zeros(self.n_inhibitory, dtype=np.uint8)
        out_n_e = np.zeros(1, dtype=np.uint32)
        out_n_i = np.zeros(1, dtype=np.uint32)

        _mojo_ping_step.argtypes = [
            ctypes.c_longlong,
            ctypes.c_longlong,
            ctypes.c_longlong,
            ctypes.c_longlong,
            ctypes.c_longlong,
            ctypes.c_longlong,
            ctypes.c_longlong,
            ctypes.c_longlong,
            ctypes.c_longlong,
            ctypes.c_longlong,
            ctypes.c_longlong,
            ctypes.c_longlong,
            ctypes.c_longlong,
            ctypes.c_longlong,
            ctypes.c_longlong,
            ctypes.c_longlong,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_longlong,
            ctypes.c_longlong,
        ]

        check_batch_status(
            "py_ping_step",
            _mojo_ping_step(
                ctypes.c_longlong(self.n_excitatory),
                ctypes.c_longlong(self.n_inhibitory),
                ctypes.c_longlong(self.v_e.ctypes.data),
                ctypes.c_longlong(self.g_ampa_e.ctypes.data),
                ctypes.c_longlong(self.g_gaba_e.ctypes.data),
                ctypes.c_longlong(self.refrac_e.ctypes.data),
                ctypes.c_longlong(self.i_drive_e.ctypes.data),
                ctypes.c_longlong(xi_e.ctypes.data),
                ctypes.c_longlong(spikes_e_u8.ctypes.data),
                ctypes.c_longlong(self.v_i.ctypes.data),
                ctypes.c_longlong(self.g_ampa_i.ctypes.data),
                ctypes.c_longlong(self.g_gaba_i.ctypes.data),
                ctypes.c_longlong(self.refrac_i.ctypes.data),
                ctypes.c_longlong(self.i_drive_i.ctypes.data),
                ctypes.c_longlong(xi_i.ctypes.data),
                ctypes.c_longlong(spikes_i_u8.ctypes.data),
                ctypes.c_double(self.e_l),
                ctypes.c_double(self.e_ampa),
                ctypes.c_double(self.e_gaba),
                ctypes.c_double(self.g_l),
                ctypes.c_double(self.c_m),
                ctypes.c_double(self.v_threshold),
                ctypes.c_double(self.v_reset),
                ctypes.c_double(self.t_refrac),
                ctypes.c_double(self.tau_ampa),
                ctypes.c_double(self.tau_gaba),
                ctypes.c_double(self.sigma_e),
                ctypes.c_double(self.sigma_i),
                ctypes.c_double(dt),
                ctypes.c_longlong(out_n_e.ctypes.data),
                ctypes.c_longlong(out_n_i.ctypes.data),
            ),
        )

        n_e_spikes = int(out_n_e[0])
        n_i_spikes = int(out_n_i[0])
        if n_e_spikes > 0:
            self.g_ampa_e += self._w_ee_eff * n_e_spikes
            self.g_ampa_i += self._w_ei_eff * n_e_spikes
        if n_i_spikes > 0:
            self.g_gaba_e += self._w_ie_eff * n_i_spikes
            self.g_gaba_i += self._w_ii_eff * n_i_spikes
        return spikes_e_u8.astype(bool), spikes_i_u8.astype(bool)

    def _step_python(self, dt: float) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        """Run the reference kernel in NumPy for one step."""
        assert (
            self.v_e is not None
            and self.v_i is not None
            and self.g_ampa_e is not None
            and self.g_ampa_i is not None
            and self.g_gaba_e is not None
            and self.g_gaba_i is not None
            and self.refrac_e is not None
            and self.refrac_i is not None
            and self.i_drive_e is not None
            and self.i_drive_i is not None
        )
        # The noise is drawn first, in the order of the compiled kernels.
        noise_e = (
            self.sigma_e
            * np.sqrt(dt)
            * self._rng.standard_normal(
                self.n_excitatory,
            )
        )
        noise_i = (
            self.sigma_i
            * np.sqrt(dt)
            * self._rng.standard_normal(
                self.n_inhibitory,
            )
        )

        # Decay synaptic conductances (closed-form exponential).
        decay_ampa = np.exp(-dt / self.tau_ampa)
        decay_gaba = np.exp(-dt / self.tau_gaba)
        self.g_ampa_e *= decay_ampa
        self.g_ampa_i *= decay_ampa
        self.g_gaba_e *= decay_gaba
        self.g_gaba_i *= decay_gaba

        # Membrane currents (sign convention: outward positive).
        # E cells:  -g_L (V-E_L) - g_AMPA (V-E_AMPA) - g_GABA (V-E_GABA) + I_drive
        i_e = (
            -self.g_l * (self.v_e - self.e_l)
            - self.g_ampa_e * (self.v_e - self.e_ampa)
            - self.g_gaba_e * (self.v_e - self.e_gaba)
            + self.i_drive_e
        )
        i_i = (
            -self.g_l * (self.v_i - self.e_l)
            - self.g_ampa_i * (self.v_i - self.e_ampa)
            - self.g_gaba_i * (self.v_i - self.e_gaba)
            + self.i_drive_i
        )

        # Update voltages — only for non-refractory neurons.
        not_refrac_e = self.refrac_e <= 0.0
        not_refrac_i = self.refrac_i <= 0.0
        self.v_e[not_refrac_e] += (i_e[not_refrac_e] / self.c_m) * dt + noise_e[not_refrac_e]
        self.v_i[not_refrac_i] += (i_i[not_refrac_i] / self.c_m) * dt + noise_i[not_refrac_i]

        # Decrement refractory countdown.
        self.refrac_e = np.maximum(self.refrac_e - dt, 0.0)
        self.refrac_i = np.maximum(self.refrac_i - dt, 0.0)

        # Detect spikes (only neurons currently OUT of refractory).
        spikes_e = (self.v_e >= self.v_threshold) & not_refrac_e
        spikes_i = (self.v_i >= self.v_threshold) & not_refrac_i

        # Apply spike: clamp to reset, start refractory countdown.
        self.v_e[spikes_e] = self.v_reset
        self.v_i[spikes_i] = self.v_reset
        self.refrac_e[spikes_e] = self.t_refrac
        self.refrac_i[spikes_i] = self.t_refrac

        # Propagate spikes through synapses. E spikes raise AMPA on
        # both E (recurrent) and I (gain loop); I spikes raise GABA
        # on both E (inhibition) and I (self-inhibition).
        # `count_nonzero` also works when a coverage run has loaded NumPy a second time.
        n_e_spikes = int(np.count_nonzero(spikes_e))
        n_i_spikes = int(np.count_nonzero(spikes_i))
        if n_e_spikes > 0:
            self.g_ampa_e += self._w_ee_eff * n_e_spikes
            self.g_ampa_i += self._w_ei_eff * n_e_spikes
        if n_i_spikes > 0:
            self.g_gaba_e += self._w_ie_eff * n_i_spikes
            self.g_gaba_i += self._w_ii_eff * n_i_spikes

        return spikes_e.copy(), spikes_i.copy()

    # ── Reset (re-randomise initial state from the per-instance RNG) ──

    def reset_state(self) -> None:
        """Re-initialise voltages, conductances and refractory state.

        Note: this advances the RNG, so calling `reset_state()` does
        NOT return the network to its t=0 configuration. To
        reproduce a run from scratch, build a fresh `PINGCircuit`
        with the same seed.
        """
        assert self.v_e is not None and self.v_i is not None
        self.v_e[:] = self.e_l + self._rng.uniform(-2.0, 2.0, self.n_excitatory)
        self.v_i[:] = self.e_l + self._rng.uniform(-2.0, 2.0, self.n_inhibitory)
        assert self.g_ampa_e is not None and self.g_ampa_i is not None
        assert self.g_gaba_e is not None and self.g_gaba_i is not None
        assert self.refrac_e is not None and self.refrac_i is not None
        self.g_ampa_e[:] = 0.0
        self.g_ampa_i[:] = 0.0
        self.g_gaba_e[:] = 0.0
        self.g_gaba_i[:] = 0.0
        self.refrac_e[:] = 0.0
        self.refrac_i[:] = 0.0

    # ── Spectral analysis helpers ────────────────────────────────

    @staticmethod
    def population_rate(
        spike_log: list[np.ndarray[Any, Any]],
        dt: float,
        bin_ms: float = 1.0,
    ) -> np.ndarray[Any, Any]:
        """Bin per-step spike booleans into a population rate (Hz).

        `spike_log[t]` is a length-N boolean array of spikes at
        timestep t. The whole steps in `bin_ms` make a bin, at least
        one, and the rate divides by the time that they cover: 0.25 ms
        at steps of 0.1 ms make bins of 0.2 ms. Steps after the last
        whole bin are left out.
        """
        if not spike_log:
            return np.array([], dtype=np.float64)
        steps_per_bin = max(1, steps_within(bin_ms, dt))
        n_bins = len(spike_log) // steps_per_bin
        n_neurons = len(spike_log[0])
        rate = np.zeros(n_bins, dtype=np.float64)
        for b in range(n_bins):
            lo = b * steps_per_bin
            hi = lo + steps_per_bin
            spikes_in_bin = sum(int(np.count_nonzero(s)) for s in spike_log[lo:hi])
            # Convert to firing rate (Hz): spikes per neuron per second.
            rate[b] = spikes_in_bin / (n_neurons * (steps_per_bin * dt / 1000.0))
        return rate

    def dominant_frequency(
        self,
        spike_log: list[np.ndarray[Any, Any]],
        dt: float,
        bin_ms: float = 1.0,
        f_min: float = 5.0,
        f_max: float = 200.0,
    ) -> float:
        """Return the frequency of the rhythm in the population rate, in Hz.

        The cells fire in short volleys, so each multiple of the rhythm has a
        line in the spectrum that is about as strong as the line of the rhythm
        itself. The method therefore takes the strongest line of the band and
        then goes down to the lowest line at a whole fraction of its frequency
        that is comparably strong. It reads the spectrum at eight points for
        every 1 / T, where T is the duration of the log: a line between two
        points of the plain transform loses up to a third of its height. The
        rhythm has to lie in the band; of a slower one the method finds only a
        multiple.

        Parameters
        ----------
        spike_log : list[np.ndarray[Any, Any]]
            The spikes of one population, one array for each step.
        dt : float
            Duration of a step in ms.
        bin_ms : float, default=1.0
            Width of a bin of the population rate in ms.
        f_min : float, default=5.0
            Lower end of the band in Hz.
        f_max : float, default=200.0
            Upper end of the band in Hz.

        Returns
        -------
        float
            The frequency, or 0.0 if the log has fewer than 16 bins, the rate
            never changes or the band holds no point of the spectrum.
        """
        rate = self.population_rate(spike_log, dt=dt, bin_ms=bin_ms)
        if rate.size < 16 or np.ptp(rate) == 0.0:
            return 0.0
        points = 8 * rate.size
        spectrum = np.abs(np.fft.rfft(rate - np.mean(rate), points))
        width_ms = max(1, steps_within(bin_ms, dt)) * dt
        freqs = np.fft.rfftfreq(points, d=width_ms / 1000.0)
        band = (freqs >= f_min) & (freqs <= f_max)
        if not np.any(band):
            return 0.0
        spectrum, freqs = spectrum[band], freqs[band]
        strongest = int(np.argmax(spectrum))
        peak = rhythm = float(freqs[strongest])
        resolution = 1000.0 / (rate.size * width_ms)
        for part in range(2, int(peak / max(f_min, resolution)) + 1):
            near = np.abs(freqs - peak / part) <= resolution / 2
            if np.max(spectrum[near]) >= _COMPARABLE_LINE * spectrum[strongest]:
                rhythm = float(freqs[near][np.argmax(spectrum[near])])
        return rhythm
