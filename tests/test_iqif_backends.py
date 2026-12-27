# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Executable IQIF five-backend parity

"""Exact traces, full parameters, errors, and atomic state across every lane."""

from __future__ import annotations

import ctypes
from pathlib import Path
import subprocess
from typing import cast

import numpy as np
import numpy.typing as npt
import pytest

from sc_neurocore.accel import iqif as backends
from sc_neurocore.neurons.models.iqif import IntegerQIFNeuron
from tests.dispatcher_lanes import library_function
from tools.host_limits import time_limit

_REPOSITORY = Path(__file__).resolve().parents[1]
_COMPILED_BACKENDS = ("rust", "julia", "go", "mojo")


def _configured() -> IntegerQIFNeuron:
    return IntegerQIFNeuron(
        v=100,
        v_rest=96,
        v_threshold=180,
        v_reset=120,
        a=3,
        b=5,
        v_max=240,
        v_min=4,
    )


@pytest.mark.parametrize(
    ("trace", "spikes", "final_v", "message"),
    (
        ([[128.0]], 0, 128, "malformed voltage trace"),
        ([128.5], 0, 128, "non-integral or out-of-range"),
        ([float("nan")], 0, 128, "non-integral or out-of-range"),
        ([256.0], 0, 256, "non-integral or out-of-range"),
        ([128.0], 0, 129, "disagrees with its trace"),
        ([128.0], 1.5, 128, "invalid spike count"),
        ([128.0], True, 128, "invalid spike count"),
    ),
)
def test_normaliser_rejects_malformed_or_lossy_results(
    trace: object,
    spikes: object,
    final_v: object,
    message: str,
) -> None:
    """Raw native values are checked before int64 narrowing."""
    with pytest.raises(FloatingPointError, match=message):
        backends.normalise_result(
            cast(npt.ArrayLike, trace),
            spikes,
            final_v,
            n_steps=1,
            v_min=0,
            v_max=255,
        )


def test_every_acceleration_backend_is_executable() -> None:
    """Expose all four real compiled runtimes without skipped surrogates."""
    for backend in _COMPILED_BACKENDS:
        assert backends.backend_available(backend)


@pytest.mark.parametrize("backend", _COMPILED_BACKENDS)
def test_source_tutorial_is_bit_exact_on_every_backend(backend: str) -> None:
    """All compiled lanes preserve every source state, event and final value."""
    expected = IntegerQIFNeuron()
    expected_trace, expected_spikes = expected.simulate(400, 10, backend="python")
    actual = IntegerQIFNeuron()
    trace, spikes = actual.simulate(400, 10, backend=backend)
    np.testing.assert_array_equal(trace, expected_trace)
    assert spikes == expected_spikes == 26
    assert actual.v == expected.v == 198


@pytest.mark.parametrize("backend", _COMPILED_BACKENDS)
def test_complete_configured_contract_matches_python(backend: str) -> None:
    """Every native ABI transports all state, slopes, boundaries and input."""
    expected = _configured()
    expected_trace, expected_spikes = expected.simulate(128, 17, backend="python")
    actual = _configured()
    trace, spikes = actual.simulate(128, 17, backend=backend)
    np.testing.assert_array_equal(trace, expected_trace)
    assert spikes == expected_spikes
    assert actual.v == expected.v


@pytest.mark.parametrize("backend", ("python", *_COMPILED_BACKENDS))
def test_empty_batch_preserves_configured_state(backend: str) -> None:
    """A zero-step batch does not inject defaults or a phantom event."""
    neuron = _configured()
    trace, spikes = neuron.simulate(0, 17, backend=backend)
    assert trace.shape == (0,)
    assert spikes == 0
    assert neuron.v == 100


@pytest.mark.parametrize("backend", ("go", "mojo"))
def test_c_abi_invalid_contract_writes_nothing(backend: str) -> None:
    """Go staging and Mojo validation passes are caller-visible atomic."""
    simulate = library_function(
        "iqif", backend, "iqif_simulate_c", [*[ctypes.c_int64] * 10, ctypes.c_void_p]
    )
    output = np.full(2, -999.0, dtype=np.float64)
    status = simulate(128, 128, 200, 128, -1, 1, 255, 0, 1, 10, output.ctypes.data)
    assert status == -1
    np.testing.assert_array_equal(output, np.full(2, -999.0, dtype=np.float64))


def test_standalone_rust_safety_matches_public_trace(tmp_path: Path) -> None:
    """Compile the separate safety recurrence and compare all 400 rows."""
    source = _REPOSITORY / "src/sc_neurocore/accel/rust/safety/iqif.rs"
    program = tmp_path / "iqif_trace.rs"
    binary = tmp_path / "iqif_trace"
    program.write_text(
        f'''include!(r#"{source}"#);

fn main() {{
    let mut state = IntegerQIFNeuron::new();
    for _ in 0..400 {{
        let event = state.step(10).expect("valid IQIF step");
        println!("IQIF_TRACE {{}} {{}}", event, state.v);
    }}
}}
''',
        encoding="utf-8",
    )
    subprocess.run(
        ["rustc", "--edition", "2021", "-O", str(program), "-o", str(binary)],
        check=True,
        capture_output=True,
        text=True,
        timeout=time_limit(120),
    )
    completed = subprocess.run(
        [str(binary)], check=True, capture_output=True, text=True, timeout=time_limit(30)
    )
    rows = [line.split() for line in completed.stdout.splitlines()]
    events = np.asarray([int(row[1]) for row in rows], dtype=np.int64)
    trace = np.asarray([int(row[2]) for row in rows], dtype=np.int64)
    expected = IntegerQIFNeuron()
    expected_trace, expected_spikes = expected.simulate(400, 10, backend="python")
    np.testing.assert_array_equal(trace, expected_trace)
    assert int(events.sum()) == expected_spikes == 26
