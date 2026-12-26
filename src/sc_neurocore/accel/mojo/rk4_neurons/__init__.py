# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Mojo-backed RK4 neuron integrators (ctypes dispatch)

r"""Python entry point for the Mojo-compiled RK4 neuron simulators.

Build::

    cd src/sc_neurocore/accel/mojo/rk4_neurons
    mojo build --emit shared-lib --target-cpu x86-64-v3 -o librk4_neurons.so rk4_neurons.mojo

The shared object is platform-specific and gitignored; the Mojo source is
tracked. The returned schema mirrors the other RK4 backends.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy.typing as npt

from sc_neurocore.accel.mojo.isa_baseline import MOJO_TARGET_CPU
from sc_neurocore.accel.mojo.native_library import load_mojo_library
from sc_neurocore.accel.native_kernel import open_native_kernel
from sc_neurocore.accel.rk4_neurons_contract import (
    RK4_MODELS,
    library_kernel,
    rk4_model,
    simulate_rk4_trace,
)

_KERNELS = {
    model.symbol: open_native_kernel(
        Path(__file__).resolve().parent / "librk4_neurons.so",
        model.symbol,
        model.argtypes,
        build=(
            f"mojo build --emit shared-lib --target-cpu {MOJO_TARGET_CPU} "
            "-o librk4_neurons.so rk4_neurons.mojo"
        ),
        load=load_mojo_library,
    )
    for model in RK4_MODELS
}
_HAS_MOJO_RK4_NEURONS = all(kernel.available for kernel in _KERNELS.values())


def simulate_rk4_neuron(
    model_name: str,
    current_trace: npt.ArrayLike,
    dt: float | None = None,
) -> dict[str, Any]:
    """Integrate one neuron over a current trace with the Mojo kernel.

    An :class:`ImportError` says when the library is not there, a :class:`ValueError` when the model, the trace or the
    step is out of the contract of :mod:`sc_neurocore.accel.rk4_neurons_contract`, and a :class:`FloatingPointError`
    when the state stops being finite or leaves its physical bounds.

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
    kernel = library_kernel(_KERNELS[model.symbol].require())
    return simulate_rk4_trace(kernel, model, current_trace, dt)


__all__ = ["simulate_rk4_neuron"]
