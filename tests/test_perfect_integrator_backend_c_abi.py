# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Perfect Integrator C ABI rejection contracts

"""The C ABI of the perfect integrator kernels refuses a contract and writes nothing."""

from __future__ import annotations

import ctypes
import math

import numpy as np
import pytest

from sc_neurocore.accel import perfect_integrator as backends
from sc_neurocore.neurons.models.perfect_integrator import PerfectIntegratorNeuron
from tests.dispatcher_lanes import library_function
from tests.perfect_integrator_backends_support import c_arguments


@pytest.mark.parametrize("backend", ("go", "mojo"))
@pytest.mark.parametrize("current", (math.nan, 1.0e308))
def test_c_abi_rejects_invalid_run_without_writing_output(
    backend: str,
    current: float,
) -> None:
    """Reject invalid work before emitting any caller-visible row."""
    neuron = PerfectIntegratorNeuron(
        v=0.25,
        v_threshold=1.0e308,
        c_m=1.0e-308 if math.isfinite(current) else 1.0,
    )
    output = np.full(2, -999.0, dtype=np.float64)
    events = np.full(1, 255, dtype=np.uint8)
    if not getattr(backends, f"ensure_{backend}_loaded")():
        pytest.skip(f"{backend} Perfect Integrator backend is not built in this environment")
    simulate = library_function(
        "perfect_integrator",
        backend,
        "perfect_integrator_simulate_complete_c",
        [
            *[ctypes.c_double] * 5,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_double,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ],
    )
    status = simulate(*c_arguments(neuron), 1, 1, current, output.ctypes.data, events.ctypes.data)
    assert status == -1
    np.testing.assert_array_equal(output, np.full(2, -999.0, dtype=np.float64))
    np.testing.assert_array_equal(events, np.full(1, 255, dtype=np.uint8))


@pytest.mark.parametrize("backend", ("go", "mojo"))
def test_c_abi_rejection_does_not_commit_instance_state(backend: str) -> None:
    """Translate a native non-finite candidate into mutation-free failure."""
    neuron = PerfectIntegratorNeuron(v=0.25, v_threshold=1.0e308, c_m=1.0e-308)
    with pytest.raises(FloatingPointError, match="kernel rejected"):
        neuron.simulate(1, 1.0e308, backend=backend)
    assert neuron.v == 0.25
