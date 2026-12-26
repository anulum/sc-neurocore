# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Contract of the RK4 neuron backends

"""What the Go, Mojo and Julia backends of the RK4 neuron simulators accept and refuse, and the call of their kernels.

A kernel integrates one neuron over a current trace. It ends at the first sample whose integrated state is not finite
or, for Hodgkin-Huxley, lies outside the physical bounds of
:class:`~sc_neurocore.neurons.models.hodgkin_huxley.HodgkinHuxleyNeuron`, and :func:`simulate_rk4_trace` turns that
into an error: a trace with such a state would hide it behind the reset after a spike.
:class:`~sc_neurocore.neurons.sc_izhikevich.SCIzhikevichNeuron` does not look at its own state; where it goes on with
NaN or an infinite potential, the run of a kernel ends.
"""

from __future__ import annotations

import ctypes
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

#: A kernel of one model: step, currents, one output array for each state, output array of the spike indices.
Rk4Kernel = Callable[
    [
        float,
        npt.NDArray[np.float64],
        Sequence[npt.NDArray[np.float64]],
        npt.NDArray[np.uint64],
    ],
    int,
]


@dataclass(frozen=True)
class Rk4Model:
    """One neuron model of the RK4 kernels.

    Attributes
    ----------
    label : str
        Name of the model in messages.
    symbol : str
        Exported function of the Go and Mojo libraries.
    default_dt : float
        Step in milliseconds when the caller gives none.
    states : tuple[str, ...]
        State variables, in the order of the output arrays of the function.
    aliases : frozenset[str]
        Accepted names, reduced to lower-case letters and digits.
    sub_stepped : bool, default=False
        Whether one sample covers one millisecond in ``round(1 / dt)`` steps instead of one step of ``dt``.
    """

    label: str
    symbol: str
    default_dt: float
    states: tuple[str, ...]
    aliases: frozenset[str]
    sub_stepped: bool = False

    @property
    def argtypes(self) -> tuple[Any, ...]:
        """C signature: samples, ``dt``, the currents, one array for each state and the spike indices."""
        return (ctypes.c_int64, ctypes.c_double, *[ctypes.c_void_p] * (len(self.states) + 2))


#: The models that every RK4 backend integrates.
RK4_MODELS: tuple[Rk4Model, ...] = (
    Rk4Model(
        "Izhikevich",
        "simulate_izhikevich_rk4_c",
        1.0,
        ("v", "u"),
        frozenset({"izhikevich", "scizhikevichneuron", "izhikevichneuron"}),
    ),
    Rk4Model(
        "Hodgkin-Huxley",
        "simulate_hodgkin_huxley_rk4_c",
        0.01,
        ("v", "m", "h", "n"),
        frozenset({"hodgkinhuxley", "hodgkinhuxleyneuron"}),
        sub_stepped=True,
    ),
    Rk4Model(
        "AdEx",
        "simulate_adex_rk4_c",
        0.1,
        ("v", "w"),
        frozenset({"adex", "adexneuron"}),
    ),
)


def rk4_model(model_name: str) -> Rk4Model:
    """Find a model by its name.

    Parameters
    ----------
    model_name : str
        Name of the model or of its Python class; case and punctuation do not matter.

    Returns
    -------
    Rk4Model
        The model.

    Raises
    ------
    ValueError
        If the backends have no such model.
    """
    alias = "".join(ch.lower() for ch in model_name if ch.isalnum())
    for model in RK4_MODELS:
        if alias in model.aliases:
            return model
    raise ValueError(f"unsupported RK4 neuron model {model_name!r}")


def _current_trace(current_trace: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Return the trace as one contiguous row of finite numbers."""
    currents = np.asarray(current_trace, dtype=np.float64, order="C")
    if currents.ndim != 1:
        raise ValueError(f"current_trace must be 1-D, got {currents.ndim}-D")
    if currents.size == 0:
        raise ValueError("current_trace must be non-empty")
    if not np.isfinite(currents).all():
        raise ValueError("current_trace must contain only finite values")
    return currents


def _step(model: Rk4Model, dt: float | None) -> float:
    """Return the step of a run, which must also give a countable number of sub-steps."""
    value = model.default_dt if dt is None else dt
    if not isinstance(value, int | float) or not math.isfinite(value) or value <= 0.0:
        raise ValueError("dt must be a positive finite scalar")
    if model.sub_stepped and 1.0 / value >= 2.0**63:
        raise ValueError(f"dt {value} gives more sub-steps for one sample than 64 bits can count")
    return float(value)


def library_kernel(function: Callable[..., int]) -> Rk4Kernel:
    """Give a function of a library the arrays that :func:`simulate_rk4_trace` prepares.

    Parameters
    ----------
    function : Callable[..., int]
        Exported function with the signature :attr:`Rk4Model.argtypes`.

    Returns
    -------
    Rk4Kernel
        The kernel, which passes the addresses of the arrays.
    """

    def run(
        step: float,
        currents: npt.NDArray[np.float64],
        traces: Sequence[npt.NDArray[np.float64]],
        spikes: npt.NDArray[np.uint64],
    ) -> int:
        outputs = [trace.ctypes.data for trace in traces]
        return function(currents.size, step, currents.ctypes.data, *outputs, spikes.ctypes.data)

    return run


def simulate_rk4_trace(
    kernel: Rk4Kernel, model: Rk4Model, current_trace: npt.ArrayLike, dt: float | None
) -> dict[str, Any]:
    """Integrate one neuron over a current trace with the kernel of a backend.

    A :class:`ValueError` says when the trace or the step is out of the contract.

    Parameters
    ----------
    kernel : Rk4Kernel
        The kernel of ``model``. It fills one array for each state and the spike indices from the step and the
        currents, and returns the number of spikes or, when it stops at sample ``k``, ``-k - 1``.
    model : Rk4Model
        The model of the kernel.
    current_trace : npt.ArrayLike
        One finite input current for each sample.
    dt : float | None
        Step in milliseconds; ``None`` takes the default of the model.

    Returns
    -------
    dict[str, Any]
        One array for each state after each sample, ``spikes`` with the zero-based indices of the samples that fired,
        and ``n_steps``.

    Raises
    ------
    FloatingPointError
        If the state stops being finite or leaves its physical bounds.
    """
    currents = _current_trace(current_trace)
    step = _step(model, dt)
    traces: dict[str, npt.NDArray[np.float64]] = {
        name: np.empty(currents.size, dtype=np.float64) for name in model.states
    }
    spikes: npt.NDArray[np.uint64] = np.empty(currents.size, dtype=np.uint64)
    found = kernel(step, currents, tuple(traces.values()), spikes)
    if found < 0:
        raise FloatingPointError(
            f"the {model.label} state left its finite bounds at sample {-found - 1} with dt {step}"
        )
    return {**traces, "spikes": spikes[:found].copy(), "n_steps": currents.size}


__all__ = [
    "RK4_MODELS",
    "Rk4Kernel",
    "Rk4Model",
    "library_kernel",
    "rk4_model",
    "simulate_rk4_trace",
]
