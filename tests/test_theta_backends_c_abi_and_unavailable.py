# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Focused free-test suite (c_abi_and_unavailable) from former test_theta_backends.py

"""The C ABI of the theta neuron kernels."""

from __future__ import annotations

import ctypes
import math
import numpy as np
import pytest
from sc_neurocore.neurons.models.theta import (
    ThetaNeuron,
)
from tests.dispatcher_lanes import library_function


@pytest.mark.parametrize("backend", ("go", "mojo"))
def test_c_abi_rejects_invalid_run_without_writing_output(backend: str) -> None:
    """Reject invalid work before emitting any caller-visible phase."""
    simulate = library_function(
        "theta",
        backend,
        "theta_simulate_c",
        [*[ctypes.c_double] * 2, ctypes.c_int64, ctypes.c_double, ctypes.c_void_p],
    )
    output = np.full(2, -999.0, dtype=np.float64)
    status = simulate(0.25, 0.01, 1, math.nan, output.ctypes.data)
    assert status == -1
    np.testing.assert_array_equal(output, np.full(2, -999.0, dtype=np.float64))


@pytest.mark.parametrize("backend", ("go", "mojo"))
def test_complete_c_abi_rejects_without_writing_either_buffer(backend: str) -> None:
    """Keep both caller-owned buffers untouched on complete-packet rejection."""
    simulate = library_function(
        "theta",
        backend,
        "theta_simulate_complete_c",
        [
            *[ctypes.c_double] * 2,
            ctypes.c_int64,
            ctypes.c_double,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ],
    )
    phase = np.full(2, -999.0, dtype=np.float64)
    events = np.full(1, 255, dtype=np.uint8)
    status = simulate(0.25, 0.01, 1, math.nan, phase.ctypes.data, events.ctypes.data)
    assert status == -1
    np.testing.assert_array_equal(phase, np.full(2, -999.0, dtype=np.float64))
    np.testing.assert_array_equal(events, np.full(1, 255, dtype=np.uint8))


@pytest.mark.parametrize("backend", ("go", "mojo"))
def test_c_abi_rejection_does_not_commit_instance_state(backend: str) -> None:
    """Translate a native non-finite candidate into mutation-free failure."""
    neuron = ThetaNeuron(theta=0.25, dt=1.0e308)
    before = neuron.theta
    with pytest.raises(FloatingPointError, match="kernel rejected"):
        neuron.simulate(1, -1.0e308, backend=backend)
    assert neuron.theta == before
