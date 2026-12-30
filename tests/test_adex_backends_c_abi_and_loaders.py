# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Focused free-test suite (c_abi_and_loaders) from former test_adex_backends.py

"""Tests of the AdEx C ABI on the built libraries."""

from __future__ import annotations

import ctypes
import math
import numpy as np
import pytest
import sc_neurocore.neurons.models.adex as adex
from sc_neurocore.neurons.models.adex import (
    AdExNeuron,
)
from tests.adex_backends_support import (
    _c_arguments,
    _require_adex_backend,
)


@pytest.mark.parametrize("backend", ("go", "mojo"))
def test_c_abi_rejects_non_finite_input_without_writing_output(backend: str) -> None:
    """Prove invalid input is rejected inside each C boundary, not only in Python."""
    _require_adex_backend(backend)
    neuron = AdExNeuron()
    output = np.full(3, -999.0, dtype=np.float64)
    if backend == "go":
        assert adex._go_lib is not None
        result = adex._go_lib.adex_simulate_c(
            *_c_arguments(neuron),
            1,
            math.nan,
            output.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
    else:
        assert adex._mojo_lib is not None
        result = adex._mojo_lib.adex_simulate_c(
            *_c_arguments(neuron), 1, math.nan, int(output.ctypes.data)
        )
    assert result == -1
    np.testing.assert_array_equal(output, np.full(3, -999.0, dtype=np.float64))


@pytest.mark.parametrize("backend", ("go", "mojo"))
def test_c_abi_rejection_does_not_commit_instance_state(backend: str) -> None:
    """Translate a native non-finite candidate into a mutation-free failure."""
    neuron = AdExNeuron(dt=1.0e308)
    before = (neuron.v, neuron.w)
    with pytest.raises(FloatingPointError, match="kernel rejected"):
        neuron.simulate(1, 1.0e308, backend=backend)
    assert (neuron.v, neuron.w) == before
