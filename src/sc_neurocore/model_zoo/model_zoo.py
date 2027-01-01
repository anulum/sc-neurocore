# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Community Model Zoo & Plugin System

"""Community model zoo with plugin-based neuron models and Verilog generation.

Provides an abstract ``NeuronPlugin`` base class that downstream
contributors extend to define custom neuron dynamics.  Built-in plugins
cover the canonical spiking neuron models (LIF, Izhikevich, AdEx,
Hodgkin–Huxley).  A plugin that states its equations can be compiled into
a synthesisable circuit by the ``VerilogGenerator``; the ``DocGenerator``
emits markdown documentation from plugin metadata.
"""

from __future__ import annotations

import math
import re
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from numbers import Real
from typing import Any, Dict, List, Optional, Tuple, cast

import numpy as np

from sc_neurocore.compiler.equation_compiler import compile_to_verilog

from .neuron_equations import NeuronEquations


def _validate_simulation_timestep(dt: float) -> float:
    """Return a finite positive simulation timestep."""
    if (
        not isinstance(dt, Real)
        or isinstance(dt, bool)
        or not math.isfinite(float(dt))
        or dt <= 0.0
    ):
        raise ValueError("dt must be finite and positive")
    return float(dt)


def _validate_current_trace(current_trace: object) -> np.ndarray[Any, Any]:
    """Return a finite one-dimensional numeric current trace."""
    if not isinstance(current_trace, np.ndarray):
        raise ValueError("current_trace must be a numpy array")
    if current_trace.ndim != 1:
        raise ValueError("current_trace must be one-dimensional")
    if not np.issubdtype(current_trace.dtype, np.number):
        raise ValueError("current_trace must be numeric")
    normalized = np.asarray(current_trace, dtype=np.float64)
    if not np.all(np.isfinite(normalized)):
        raise ValueError("current_trace must contain finite values")
    return normalized


def _validate_simulation_params(params: object) -> Dict[str, float]:
    """Return finite real-valued simulation parameters keyed by strings."""
    if not isinstance(params, Mapping):
        raise ValueError("params must be a mapping")
    params_mapping = cast(Mapping[object, object], params)
    normalized: Dict[str, float] = {}
    for key, value in params_mapping.items():
        if not isinstance(key, str):
            raise ValueError("params keys must be strings")
        if (
            not isinstance(value, Real)
            or isinstance(value, bool)
            or not math.isfinite(float(value))
        ):
            raise ValueError("params must contain finite real values")
        normalized[key] = float(value)
    return normalized


@dataclass
class NeuronState:
    """Generic state container for neuron models."""

    variables: Dict[str, float] = field(default_factory=dict)

    def __getitem__(self, key: str) -> float:
        """Return a state variable by name."""
        return self.variables[key]

    def __setitem__(self, key: str, value: float) -> None:
        """Assign a state variable by name."""
        self.variables[key] = value

    def copy(self) -> NeuronState:
        """Return an independent copy of this neuron state."""
        return NeuronState(variables=dict(self.variables))

    def as_dict(self) -> Dict[str, float]:
        """Return state variables as a plain dictionary."""
        return dict(self.variables)


@dataclass
class PluginMeta:
    """Metadata carried by every neuron plugin."""

    name: str
    version: str
    author: str
    description: str
    references: List[str] = field(default_factory=list)
    parameters: Dict[str, str] = field(default_factory=dict)
    state_variables: List[str] = field(default_factory=list)


class NeuronPlugin(ABC):
    """Abstract base class for pluggable neuron models."""

    @abstractmethod
    def meta(self) -> PluginMeta:
        """Return metadata describing this neuron plugin."""
        ...

    @abstractmethod
    def default_state(self) -> NeuronState:
        """Return the default state for a new neuron instance."""
        ...

    @abstractmethod
    def default_params(self) -> Dict[str, float]:
        """Return default parameters for the neuron dynamics."""
        ...

    @abstractmethod
    def ode_dynamics(
        self,
        state: NeuronState,
        current: float,
        params: Dict[str, float],
        dt: float,
    ) -> NeuronState:
        """Advance the neuron state by one timestep *dt*."""
        ...

    @abstractmethod
    def threshold_check(self, state: NeuronState, params: Dict[str, float]) -> bool:
        """Return True if the neuron has fired."""
        ...

    @abstractmethod
    def reset(self, state: NeuronState, params: Dict[str, float]) -> NeuronState:
        """Reset state after a spike."""
        ...

    def equations(self) -> NeuronEquations | None:
        """Return the dynamics as equations that can be compiled into a circuit.

        Returns
        -------
        NeuronEquations | None
            The same dynamics as :meth:`ode_dynamics`, :meth:`threshold_check`
            and :meth:`reset` with the default parameters. The base class returns
            None: :class:`VerilogGenerator` refuses such a plugin.
        """
        return None

    def simulate(
        self,
        current_trace: np.ndarray[Any, Any],
        dt: float = 0.001,
        params: Optional[Dict[str, float]] = None,
    ) -> Tuple[np.ndarray[Any, Any], List[int]]:
        """Simulate the neuron response to a current trace.

        Parameters
        ----------
        current_trace : np.ndarray[Any, Any]
            One-dimensional numeric current samples. Values must be finite.
        dt : float, default=0.001
            Positive integration timestep in seconds.
        params : Optional[Dict[str, float]], default=None
            Optional finite real-valued parameter mapping. Defaults to the
            plugin's canonical parameters.

        Returns
        -------
        Tuple[np.ndarray[Any, Any], List[int]]
            Membrane-voltage trace and spike indices.

        Raises
        ------
        ValueError
            If the current trace, timestep, or parameter mapping is malformed.
        """
        step = _validate_simulation_timestep(dt)
        trace = _validate_current_trace(current_trace)
        p = _validate_simulation_params(params if params is not None else self.default_params())
        state = self.default_state()
        voltages = np.zeros(len(trace), dtype=np.float64)
        spikes: List[int] = []
        for i, I_ext in enumerate(trace):
            state = self.ode_dynamics(state, float(I_ext), p, step)
            if self.threshold_check(state, p):
                spikes.append(i)
                state = self.reset(state, p)
            voltages[i] = state["V"]
        return voltages, spikes


# ── Built-in Plugins ─────────────────────────────────────────────────


class LIFPlugin(NeuronPlugin):
    """Leaky Integrate-and-Fire neuron model."""

    def meta(self) -> PluginMeta:
        """Return LIF plugin metadata and parameter documentation."""
        return PluginMeta(
            name="LIF",
            version="1.0.0",
            author="Miroslav Šotek",
            description="Leaky Integrate-and-Fire with exponential decay.",
            references=["Lapicque, J. Physiol. Pathol. Gén. 9, 1907."],
            parameters={
                "tau_m": "Membrane time constant (s)",
                "V_rest": "Resting potential (V)",
                "V_thresh": "Spike threshold (V)",
                "V_reset": "Reset potential (V)",
                "R_m": "Membrane resistance (Ω)",
            },
            state_variables=["V"],
        )

    def default_state(self) -> NeuronState:
        """Return the resting LIF membrane state."""
        return NeuronState({"V": -0.070})

    def default_params(self) -> Dict[str, float]:
        """Return default SI-valued LIF parameters."""
        return {
            "tau_m": 0.020,
            "V_rest": -0.070,
            "V_thresh": -0.055,
            "V_reset": -0.075,
            "R_m": 1e7,
        }

    def ode_dynamics(
        self, state: NeuronState, current: float, params: Dict[str, float], dt: float
    ) -> NeuronState:
        """Advance LIF membrane voltage by one Euler step."""
        s = state.copy()
        tau = params["tau_m"]
        V = s["V"]
        dV = (-(V - params["V_rest"]) + params["R_m"] * current) / tau
        s["V"] = V + dV * dt
        return s

    def threshold_check(self, state: NeuronState, params: Dict[str, float]) -> bool:
        """Return whether the LIF voltage crosses threshold."""
        return state["V"] >= params["V_thresh"]

    def reset(self, state: NeuronState, params: Dict[str, float]) -> NeuronState:
        """Reset LIF membrane voltage after a spike."""
        s = state.copy()
        s["V"] = params["V_reset"]
        return s

    def equations(self) -> NeuronEquations:
        """Return the LIF equation in millivolts, nanoamperes and megaohms."""
        p = self.default_params()
        return NeuronEquations(
            derivatives={"V": "(V_rest - V + R_m * I) / tau_m"},
            threshold="V >= V_thresh",
            reset={"V": "V_reset"},
            parameters={
                "tau_m": p["tau_m"] * 1e3,
                "V_rest": p["V_rest"] * 1e3,
                "V_thresh": p["V_thresh"] * 1e3,
                "V_reset": p["V_reset"] * 1e3,
                "R_m": p["R_m"] * 1e-6,
            },
            initial={"V": self.default_state()["V"] * 1e3},
            integer_bits=8,
            dt=1e-3,
            units={"I": "nA", "V": "mV"},
            scales={"I": 1e9, "V": 1e3},
        )


class IzhikevichPlugin(NeuronPlugin):
    """Izhikevich (2003) simple model of spiking neurons."""

    def meta(self) -> PluginMeta:
        """Return Izhikevich plugin metadata and parameter documentation."""
        return PluginMeta(
            name="Izhikevich",
            version="1.0.0",
            author="Miroslav Šotek",
            description="Izhikevich 2-variable model (regular spiking default).",
            references=["Izhikevich, IEEE Trans. NN 14(6), 2003."],
            parameters={
                "a": "Recovery time scale",
                "b": "Sensitivity of u to V",
                "c": "After-spike reset of V (mV)",
                "d": "After-spike increment of u",
                "V_thresh": "Spike cutoff (mV)",
            },
            state_variables=["V", "u"],
        )

    def default_state(self) -> NeuronState:
        """Return regular-spiking Izhikevich default state."""
        return NeuronState({"V": -65.0, "u": -14.0})

    def default_params(self) -> Dict[str, float]:
        """Return regular-spiking Izhikevich default parameters."""
        return {"a": 0.02, "b": 0.2, "c": -65.0, "d": 8.0, "V_thresh": 30.0}

    def ode_dynamics(
        self, state: NeuronState, current: float, params: Dict[str, float], dt: float
    ) -> NeuronState:
        """Advance Izhikevich membrane and recovery variables."""
        s = state.copy()
        V, u = s["V"], s["u"]
        dt_ms = dt * 1000.0
        dV = 0.04 * V * V + 5.0 * V + 140.0 - u + current
        du = params["a"] * (params["b"] * V - u)
        s["V"] = V + dV * dt_ms
        s["u"] = u + du * dt_ms
        return s

    def threshold_check(self, state: NeuronState, params: Dict[str, float]) -> bool:
        """Return whether the Izhikevich spike cutoff is crossed."""
        return state["V"] >= params["V_thresh"]

    def reset(self, state: NeuronState, params: Dict[str, float]) -> NeuronState:
        """Apply Izhikevich post-spike reset to voltage and recovery."""
        s = state.copy()
        s["V"] = params["c"]
        s["u"] = s["u"] + params["d"]
        return s

    def equations(self) -> NeuronEquations:
        """Return the two equations of the 2003 paper with a step of half a millisecond."""
        return NeuronEquations(
            derivatives={"V": "0.04 * V * V + 5 * V + 140 - u + I", "u": "a * (b * V - u)"},
            threshold="V >= V_thresh",
            reset={"V": "c", "u": "u + d"},
            parameters=self.default_params(),
            initial=self.default_state().as_dict(),
            integer_bits=10,
            dt=5e-4,
            units={"I": "mV/ms", "V": "mV", "u": "mV/ms"},
        )


class AdExPlugin(NeuronPlugin):
    """Adaptive Exponential Integrate-and-Fire (Brette & Gerstner 2005)."""

    def meta(self) -> PluginMeta:
        """Return AdEx plugin metadata and parameter documentation."""
        return PluginMeta(
            name="AdEx",
            version="1.0.0",
            author="Miroslav Šotek",
            description="Adaptive exponential I&F with sub-threshold resonance.",
            references=["Brette & Gerstner, J. Neurophysiology 94(5), 2005."],
            parameters={
                "C": "Capacitance (nF)",
                "gL": "Leak conductance (µS)",
                "EL": "Leak reversal (mV)",
                "VT": "Threshold (mV)",
                "DeltaT": "Slope factor (mV)",
                "tau_w": "Adaptation τ (ms)",
                "a": "Sub-threshold adaptation (µS)",
                "b": "Spike-triggered adaptation (nA)",
                "V_reset": "Reset voltage (mV)",
                "V_peak": "Spike cutoff (mV)",
            },
            state_variables=["V", "w"],
        )

    def default_state(self) -> NeuronState:
        """Return the default AdEx voltage and adaptation state."""
        return NeuronState({"V": -70.0, "w": 0.0})

    def default_params(self) -> Dict[str, float]:
        """Return Brette-Gerstner style AdEx default parameters."""
        return {
            "C": 0.281,
            "gL": 0.030,
            "EL": -70.6,
            "VT": -50.4,
            "DeltaT": 2.0,
            "tau_w": 144.0,
            "a": 0.004,
            "b": 0.0805,
            "V_reset": -70.6,
            "V_peak": 20.0,
        }

    def ode_dynamics(
        self, state: NeuronState, current: float, params: Dict[str, float], dt: float
    ) -> NeuronState:
        """Advance AdEx voltage and adaptation current by one Euler step."""
        s = state.copy()
        V, w = s["V"], s["w"]
        dt_ms = dt * 1000.0
        exp_term = params["DeltaT"] * math.exp(
            min((V - params["VT"]) / max(params["DeltaT"], 1e-6), 20.0)
        )
        dV = (-params["gL"] * (V - params["EL"]) + params["gL"] * exp_term - w + current) / params[
            "C"
        ]
        dw = (params["a"] * (V - params["EL"]) - w) / params["tau_w"]
        s["V"] = V + dV * dt_ms
        s["w"] = w + dw * dt_ms
        return s

    def threshold_check(self, state: NeuronState, params: Dict[str, float]) -> bool:
        """Return whether the AdEx spike cutoff is crossed."""
        return state["V"] >= params["V_peak"]

    def reset(self, state: NeuronState, params: Dict[str, float]) -> NeuronState:
        """Apply AdEx spike reset and adaptation increment."""
        s = state.copy()
        s["V"] = params["V_reset"]
        s["w"] = s["w"] + params["b"]
        return s

    def equations(self) -> NeuronEquations:
        """Return the two equations of the 2005 paper with the bounded exponent."""
        return NeuronEquations(
            derivatives={
                "V": "(gL * (EL - V) + gL * DeltaT * exp(min((V - VT) / DeltaT, 20)) - w + I) / C",
                "w": "(a * (V - EL) - w) / tau_w",
            },
            threshold="V >= V_peak",
            reset={"V": "V_reset", "w": "w + b"},
            parameters=self.default_params(),
            initial=self.default_state().as_dict(),
            integer_bits=12,
            dt=1.25e-4,
            units={"I": "nA", "V": "mV", "w": "nA"},
        )


class HodgkinHuxleyPlugin(NeuronPlugin):
    """Hodgkin–Huxley conductance-based model (1952)."""

    def meta(self) -> PluginMeta:
        """Return Hodgkin-Huxley plugin metadata and parameter documentation."""
        return PluginMeta(
            name="Hodgkin-Huxley",
            version="1.0.0",
            author="Miroslav Šotek",
            description="Full HH model with Na/K/leak conductances.",
            references=["Hodgkin & Huxley, J. Physiology 117(4), 1952."],
            parameters={
                "C_m": "Membrane capacitance (µF/cm²)",
                "g_Na": "Na max conductance",
                "g_K": "K max conductance",
                "g_L": "Leak conductance",
                "E_Na": "Na reversal",
                "E_K": "K reversal",
                "E_L": "Leak reversal",
                "V_thresh": "Spike detection threshold (mV)",
            },
            state_variables=["V", "m", "h", "n"],
        )

    def default_state(self) -> NeuronState:
        """Return resting Hodgkin-Huxley voltage and gating variables."""
        return NeuronState({"V": -65.0, "m": 0.05, "h": 0.6, "n": 0.32})

    def default_params(self) -> Dict[str, float]:
        """Return canonical Hodgkin-Huxley conductance parameters."""
        return {
            "C_m": 1.0,
            "g_Na": 120.0,
            "g_K": 36.0,
            "g_L": 0.3,
            "E_Na": 50.0,
            "E_K": -77.0,
            "E_L": -54.387,
            "V_thresh": 0.0,
        }

    def ode_dynamics(
        self, state: NeuronState, current: float, params: Dict[str, float], dt: float
    ) -> NeuronState:
        """Advance Hodgkin-Huxley voltage and gating variables."""
        s = state.copy()
        V, m, h, n = s["V"], s["m"], s["h"], s["n"]
        dt_ms = dt * 1000.0

        def _safe_exp(x: float) -> float:
            return math.exp(max(-500.0, min(500.0, x)))

        a_m = (
            0.1 * (V + 40.0) / (1.0 - _safe_exp(-(V + 40.0) / 10.0))
            if abs(V + 40.0) > 1e-6
            else 1.0
        )
        b_m = 4.0 * _safe_exp(-(V + 65.0) / 18.0)
        a_h = 0.07 * _safe_exp(-(V + 65.0) / 20.0)
        b_h = 1.0 / (1.0 + _safe_exp(-(V + 35.0) / 10.0))
        a_n = (
            0.01 * (V + 55.0) / (1.0 - _safe_exp(-(V + 55.0) / 10.0))
            if abs(V + 55.0) > 1e-6
            else 0.1
        )
        b_n = 0.125 * _safe_exp(-(V + 65.0) / 80.0)

        I_Na = params["g_Na"] * m**3 * h * (V - params["E_Na"])
        I_K = params["g_K"] * n**4 * (V - params["E_K"])
        I_L = params["g_L"] * (V - params["E_L"])

        dV = (current - I_Na - I_K - I_L) / params["C_m"]
        s["V"] = V + dV * dt_ms
        s["m"] = m + (a_m * (1 - m) - b_m * m) * dt_ms
        s["h"] = h + (a_h * (1 - h) - b_h * h) * dt_ms
        s["n"] = n + (a_n * (1 - n) - b_n * n) * dt_ms

        s["m"] = max(0.0, min(1.0, s["m"]))
        s["h"] = max(0.0, min(1.0, s["h"]))
        s["n"] = max(0.0, min(1.0, s["n"]))
        return s

    def threshold_check(self, state: NeuronState, params: Dict[str, float]) -> bool:
        """Return whether the Hodgkin-Huxley voltage threshold is crossed."""
        return state["V"] >= params["V_thresh"]

    def reset(self, state: NeuronState, params: Dict[str, float]) -> NeuronState:
        """Return an independent no-op reset copy for Hodgkin-Huxley."""
        return state.copy()

    def equations(self) -> NeuronEquations:
        """Return the four equations of the 1952 paper.

        The rates with a removable singularity use ``exprel``, which has the
        limit there. ``ode_dynamics`` also clamps the gates to [0, 1], which
        only a step above ``largest_dt`` needs.
        """
        return NeuronEquations(
            derivatives={
                "V": "(I - g_Na * m * m * m * h * (V - E_Na) - g_K * n * n * n * n * (V - E_K)"
                " - g_L * (V - E_L)) / C_m",
                "m": "(1 - m) / exprel(-(V + 40) / 10) - m * 4 * exp(-(V + 65) / 18)",
                "h": "(1 - h) * 0.07 * exp(-(V + 65) / 20) - h / (1 + exp(-(V + 35) / 10))",
                "n": "(1 - n) * 0.1 / exprel(-(V + 55) / 10) - n * 0.125 * exp(-(V + 65) / 80)",
            },
            threshold="V >= V_thresh",
            parameters=self.default_params(),
            initial=self.default_state().as_dict(),
            integer_bits=10,
            dt=1.5625e-5,
            largest_dt=1.5625e-5,
            units={"I": "uA/cm^2", "V": "mV", "m": "1", "h": "1", "n": "1"},
        )


# ── Plugin Registry ──────────────────────────────────────────────────


class PluginRegistry:
    """Discovers and manages neuron model plugins."""

    def __init__(self) -> None:
        """Create an empty plugin registry."""
        self._plugins: Dict[str, NeuronPlugin] = {}

    def register(self, plugin: NeuronPlugin) -> None:
        """Register a neuron plugin under its metadata name."""
        name = plugin.meta().name
        self._plugins[name] = plugin

    def get(self, name: str) -> Optional[NeuronPlugin]:
        """Return a registered plugin by name, if present."""
        return self._plugins.get(name)

    def list_plugins(self) -> List[str]:
        """Return registered plugin names in deterministic order."""
        return sorted(self._plugins.keys())

    def __len__(self) -> int:
        """Return the number of registered plugins."""
        return len(self._plugins)

    def __contains__(self, name: str) -> bool:
        """Return whether a plugin name is registered."""
        return name in self._plugins

    @classmethod
    def with_builtins(cls) -> PluginRegistry:
        """Create a registry pre-loaded with all built-in neuron models."""
        reg = cls()
        for plugin_cls in (LIFPlugin, IzhikevichPlugin, AdExPlugin, HodgkinHuxleyPlugin):
            reg.register(plugin_cls())
        return reg


# ── Verilog Generator ────────────────────────────────────────────────


class VerilogGenerator:
    """Compile the equations of a plugin into a synthesisable circuit.

    Parameters
    ----------
    bit_width : int, default=16
        Width of the current and of every state in bits.
    frac_bits : int, default=8
        Fraction bits among them. The rest, with the sign, are integer bits.
    """

    def __init__(self, bit_width: int = 16, frac_bits: int = 8) -> None:
        """Configure the fixed-point format of the generated circuits."""
        self.bit_width = bit_width
        self.frac_bits = frac_bits

    def generate(
        self,
        plugin: NeuronPlugin,
        *,
        module_name: str | None = None,
        dt: float | None = None,
    ) -> str:
        """Return a Verilog module that computes one step of the neuron per clock.

        Its ports are those of every compiled neuron: ``clk``, the active-low
        reset ``rst_n``, the input ``I_t``, ``spike_out`` and ``<state>_out``.

        Parameters
        ----------
        plugin : NeuronPlugin
            A plugin whose ``equations`` returns its dynamics.
        module_name : str | None, default=None
            Name of the module; ``sc_neuron_<name of the plugin>`` by default.
        dt : float | None, default=None
            Time step in seconds that one clock computes; the step of the
            equations by default.

        Returns
        -------
        str
            Verilog source of the module.

        Raises
        ------
        ValueError
            If the plugin states no equations, if they need more integer bits
            than the format has, or if they do not hold for ``dt``.
        """
        meta = plugin.meta()
        equations = plugin.equations()
        if equations is None:
            raise ValueError(
                f"plugin {meta.name!r} states no equations, so there is no circuit to generate"
            )
        integer_bits = self.bit_width - self.frac_bits
        if integer_bits < equations.integer_bits:
            raise ValueError(
                f"{meta.name} needs at least {equations.integer_bits} integer bits and "
                f"Q{integer_bits}.{self.frac_bits} has {integer_bits}; use for instance "
                "VerilogGenerator(bit_width=32, frac_bits=16)"
            )
        neuron = equations.neuron(dt)
        name = module_name or "sc_neuron_" + re.sub(r"\W+", "_", meta.name.lower())
        circuit = compile_to_verilog(
            neuron, name, self.bit_width, self.frac_bits, function_lowering="v2"
        )
        units = ", ".join(f"{port} in {unit}" for port, unit in equations.units.items())
        about = [
            f"{meta.name} {meta.version}: {meta.description}",
            f"One clock computes {neuron.dt:g} ms; {units}",
        ]
        # A line break in the words of a plugin must not end the comment.
        comments = "".join(f"// {' '.join(line.split())}\n" for line in about)
        licence, directive, module = circuit.partition("`timescale")
        return licence + comments + directive + module


# ── Documentation Generator ──────────────────────────────────────────


class DocGenerator:
    """Generates markdown documentation from plugin metadata."""

    def generate(self, plugin: NeuronPlugin) -> str:
        """Generate Markdown documentation for one plugin."""
        meta = plugin.meta()
        lines = [
            f"# {meta.name}",
            "",
            f"**Version**: {meta.version}  ",
            f"**Author**: {meta.author}  ",
            f"**Description**: {meta.description}",
            "",
        ]
        if meta.references:
            lines.append("## References")
            lines.append("")
            for ref in meta.references:
                lines.append(f"- {ref}")
            lines.append("")

        if meta.parameters:
            lines.append("## Parameters")
            lines.append("")
            lines.append("| Name | Description |")
            lines.append("|------|-------------|")
            for pname, pdesc in meta.parameters.items():
                lines.append(f"| `{pname}` | {pdesc} |")
            lines.append("")

        default_params = plugin.default_params()
        if default_params:
            lines.append("## Default Values")
            lines.append("")
            lines.append("| Parameter | Value |")
            lines.append("|-----------|-------|")
            for pname, pval in default_params.items():
                lines.append(f"| `{pname}` | {pval} |")
            lines.append("")

        if meta.state_variables:
            lines.append("## State Variables")
            lines.append("")
            for sv in meta.state_variables:
                lines.append(f"- `{sv}`")
            lines.append("")

        return "\n".join(lines)

    def generate_index(self, registry: PluginRegistry) -> str:
        """Generate a summary index for all registered plugins."""
        lines = [
            "# SC-NeuroCore Model Zoo",
            "",
            "| Model | Version | Description |",
            "|-------|---------|-------------|",
        ]
        for name in registry.list_plugins():
            plugin = registry.get(name)
            if plugin:
                m = plugin.meta()
                lines.append(f"| {m.name} | {m.version} | {m.description} |")
        lines.append("")
        return "\n".join(lines)
