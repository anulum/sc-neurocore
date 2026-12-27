# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Focused free-test suite (rejects_and_hints) from former test_dpi_neuron_backends.py

"""Tests of the DPI backend rejections."""

from __future__ import annotations

import ctypes
import math
import numpy as np
import pytest
import subprocess
import sys
from pathlib import (
    Path,
)
from sc_neurocore.accel import (
    dpi_neuron as backends,
)
from sc_neurocore.neurons.models.dpi_neuron import (
    DPINeuron,
)
from tests.dpi_neuron_backends_support import (
    _assert_state_parity,
    _COMPILED_BACKENDS,
    _factory_values,
    _REPOSITORY,
    _run,
)
from tests.dispatcher_lanes import library_function
from tools.host_limits import time_limit

#: The state and the settings, the number of steps and the current of the C functions.
_C_INPUTS = [*[ctypes.c_double] * 18, ctypes.c_int64, ctypes.c_double]


@pytest.mark.parametrize("backend", ("go", "mojo"))
def test_c_abi_rejects_invalid_run_without_writing_output(backend: str) -> None:
    """Reject invalid work before emitting any caller-visible state."""
    simulate = library_function(
        "dpi_neuron", backend, "dpi_neuron_simulate_c", [*_C_INPUTS, ctypes.c_void_p]
    )
    output = np.full(4, -999.0, dtype=np.float64)
    status = simulate(*_factory_values(), 1, math.nan, output.ctypes.data)
    assert status == -1
    np.testing.assert_array_equal(output, np.full(4, -999.0, dtype=np.float64))


@pytest.mark.parametrize("backend", ("go", "mojo"))
def test_complete_c_abi_rejects_without_writing_any_buffer(backend: str) -> None:
    """Keep every state and event buffer untouched after complete-run rejection."""
    simulate = library_function(
        "dpi_neuron",
        backend,
        "dpi_neuron_simulate_complete_c",
        [*_C_INPUTS, *[ctypes.c_void_p] * 4],
    )
    state_outputs = [np.full(2, -999.0, dtype=np.float64) for _ in range(3)]
    event_output = np.full(1, 255, dtype=np.uint8)
    addresses = [*(output.ctypes.data for output in state_outputs), event_output.ctypes.data]
    status = simulate(*_factory_values(), 1, math.nan, *addresses)
    assert status == -1
    for output in state_outputs:
        np.testing.assert_array_equal(output, np.full(2, -999.0, dtype=np.float64))
    np.testing.assert_array_equal(event_output, np.full(1, 255, dtype=np.uint8))


@pytest.mark.parametrize("backend", ("go", "mojo"))
def test_native_overflow_rejection_does_not_commit_instance_state(backend: str) -> None:
    """Translate native pre-reset overflow into mutation-free public failure."""
    neuron = DPINeuron(tau=sys.float_info.min)
    before = (neuron.i_mem, neuron.i_ahp, neuron.refractory_time)
    with pytest.raises(FloatingPointError, match="kernel rejected"):
        neuron.simulate(1, sys.float_info.max, backend=backend)
    assert (neuron.i_mem, neuron.i_ahp, neuron.refractory_time) == before


def test_the_go_build_reproduces_the_committed_header(tmp_path: Path) -> None:
    """The command that the refusals name builds the library in package mode."""
    source = _REPOSITORY / "src" / "sc_neurocore" / "accel" / "go" / "neurons" / "dpi_neuron"
    output = tmp_path / "libdpi_neuron.so"
    subprocess.run(
        ["go", "build", "-buildmode=c-shared", "-o", str(output), "."],
        cwd=source,
        check=True,
        capture_output=True,
        text=True,
        timeout=time_limit(120),
    )
    generated_header = output.with_suffix(".h")
    assert generated_header.read_bytes() == (source / "libdpi_neuron.h").read_bytes()


@pytest.mark.parametrize("backend", _COMPILED_BACKENDS)
def test_legacy_dispatchers_preserve_their_compatibility_packets(backend: str) -> None:
    """The one-trace function of each lane gives the currents, events and states of Python."""
    settings = () if backend == "rust" else _factory_values()
    trace, spikes, state = getattr(backends, f"simulate_{backend}")(*settings, 100, 50.0)
    expected, expected_spikes, expected_state = _run("python", current=50.0, n_steps=100)
    assert spikes == expected_spikes > 0
    _assert_state_parity(trace, expected)
    _assert_state_parity(state, expected_state)
