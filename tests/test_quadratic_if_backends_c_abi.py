# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Focused free-test suite (c_abi) from former test_quadratic_if_backends.py

"""The C ABI of the quadratic integrate-and-fire kernels."""

from __future__ import annotations

import ctypes
import math
import numpy as np
import pytest
from sc_neurocore.neurons.models.quadratic_if import (
    QuadraticIFNeuron,
)
from tests.dispatcher_lanes import library_function
from tests.quadratic_if_backends_support import (
    _c_arguments,
    _require_qif_backend,
)


@pytest.mark.parametrize("backend", ("go", "mojo"))
def test_c_abi_rejects_invalid_run_without_writing_output(backend: str) -> None:
    """Reject invalid work before emitting any caller-visible row."""
    _require_qif_backend(backend)
    simulate = library_function(
        "quadratic_if",
        backend,
        "quadratic_if_simulate_c",
        [*[ctypes.c_double] * 4, ctypes.c_int64, ctypes.c_double, ctypes.c_void_p],
    )
    neuron = QuadraticIFNeuron(v=-0.25)
    output = np.full(2, -999.0, dtype=np.float64)
    status = simulate(*_c_arguments(neuron), 1, math.nan, output.ctypes.data)
    assert status == -1
    np.testing.assert_array_equal(output, np.full(2, -999.0, dtype=np.float64))


@pytest.mark.parametrize("backend", ("go", "mojo"))
def test_c_abi_rejection_does_not_commit_instance_state(backend: str) -> None:
    """Translate a native non-finite candidate into mutation-free failure."""
    neuron = QuadraticIFNeuron(v=-0.25)
    with pytest.raises(FloatingPointError, match="kernel rejected"):
        neuron.simulate(1, -1.0e308, backend=backend)
    assert neuron.v == -0.25
