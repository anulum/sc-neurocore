# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Julia facade of the RK4 neurons

"""Python entry point of the Julia RK4 neuron simulators."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from sc_neurocore.accel.julia.kernel import JuliaKernel
from sc_neurocore.accel.julia.neurons._runtime import KERNEL_DIR
from sc_neurocore.accel.rk4_neurons_contract import rk4_model, simulate_rk4_trace

_KERNEL = JuliaKernel(KERNEL_DIR / "rk4_neurons.jl", "Rk4NeuronsAccel")
_ensure_rk4_neurons_loaded = _KERNEL.require


def simulate_rk4_neuron(
    model_name: str,
    current_trace: npt.ArrayLike,
    dt: float | None = None,
) -> dict[str, Any]:
    """Integrate one neuron over a current trace with the Julia kernel.

    An :class:`ImportError` says when the host has no working Julia, a :class:`FileNotFoundError` when the source of
    the kernel is missing, a :class:`ValueError` when the model, the trace or the step is out of the contract of
    :mod:`sc_neurocore.accel.rk4_neurons_contract`, and a :class:`FloatingPointError` when the state stops being
    finite or leaves its physical bounds.

    Parameters
    ----------
    model_name : str
        ``"izhikevich"``, ``"hodgkin_huxley"``, ``"adex"`` or the name of the Python class.
    current_trace : npt.ArrayLike
        One finite input current for each sample.
    dt : float | None, default=None
        Step in milliseconds; ``None`` takes 1.0, 0.01 or 0.1 in the order of the models above. One sample of
        Hodgkin-Huxley covers one millisecond in ``round(1 / dt)`` steps.

    Returns
    -------
    dict[str, Any]
        One array for each state after each sample, ``spikes`` with the zero-based indices of the samples that fired,
        and ``n_steps``.
    """
    model = rk4_model(model_name)

    def kernel(
        step: float,
        currents: npt.NDArray[np.float64],
        traces: Sequence[npt.NDArray[np.float64]],
        spikes: npt.NDArray[np.uint64],
    ) -> int:
        function = getattr(_KERNEL.require(), f"{model.symbol.removesuffix('_c')}_b")
        return int(function(currents, step, *traces, spikes))

    return simulate_rk4_trace(kernel, model, current_trace, dt)


__all__ = ["simulate_rk4_neuron"]
