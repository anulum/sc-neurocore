# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Executable McCulloch-Pitts five-backend parity

"""Exact truth rows, strict failures and atomic output across every lane."""

from __future__ import annotations

import ctypes
from pathlib import Path
import subprocess
from typing import Any

import numpy as np
import pytest

from sc_neurocore.accel import mcculloch_pitts as backends
from sc_neurocore.neurons.models.mcculloch_pitts import McCullochPittsNeuron
from tests.dispatcher_lanes import library_function
from tools.host_limits import time_limit

_REPOSITORY = Path(__file__).resolve().parents[1]
_COMPILED_BACKENDS = ("rust", "julia", "go", "mojo")
_COUNTS = np.asarray([0, 1, 2, 3, (1 << 31) - 1], dtype=np.int64)
_FLAGS = np.asarray([False, False, False, True, False], dtype=np.bool_)
_C_FUNCTION = (
    "mcculloch_pitts_evaluate_c",
    [ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p],
)


@pytest.mark.parametrize(
    ("result", "length", "message"),
    (
        (([[0]], 0), 1, "malformed event trace"),
        (([0, 2], 1), 2, "non-binary events"),
        (([0, float("nan")], 0), 2, "non-binary events"),
        (([0], 1.5), 1, "invalid event count"),
        (([0], True), 1, "invalid event count"),
        (([0, 1], 0), 2, "disagrees with its event trace"),
        (([0], 0, 0), 1, "malformed result"),
    ),
)
def test_normaliser_rejects_malformed_or_lossy_results(
    result: object,
    length: int,
    message: str,
) -> None:
    """Raw native results are checked before uint8 narrowing."""
    with pytest.raises(FloatingPointError, match=message):
        backends.normalise_result(result, expected_length=length)


@pytest.mark.parametrize("backend", ("python", "cuda"))
def test_a_name_without_a_native_lane_has_no_batch_function(backend: str) -> None:
    """Python computes in the model itself, and an unknown name is never replaced by another lane."""
    with pytest.raises(RuntimeError, match=f"{backend.title()} McCulloch-Pitts backend"):
        backends.evaluator(backend)


def test_every_acceleration_backend_is_executable() -> None:
    """Expose all four real compiled runtimes without skipped surrogates."""
    for backend in _COMPILED_BACKENDS:
        assert backends.backend_available(backend)


@pytest.mark.parametrize("backend", _COMPILED_BACKENDS)
def test_source_truth_rows_are_bit_exact_on_every_backend(backend: str) -> None:
    """All compiled lanes preserve OR, threshold equality and absolute veto."""
    expected = McCullochPittsNeuron(theta=2).simulate(
        _COUNTS,
        _FLAGS,
        backend="python",
    )
    actual = McCullochPittsNeuron(theta=2).simulate(_COUNTS, _FLAGS, backend=backend)
    np.testing.assert_array_equal(actual[0], expected[0])
    assert actual[1] == expected[1] == 2


@pytest.mark.parametrize("backend", ("python", *_COMPILED_BACKENDS))
def test_empty_batch_is_exact_and_stateless(backend: str) -> None:
    """A zero-row batch neither invents state nor emits a phantom event."""
    events, event_count = McCullochPittsNeuron(theta=7).simulate([], [], backend=backend)
    assert events.shape == (0,)
    assert events.dtype == np.uint8
    assert event_count == 0


@pytest.mark.parametrize("backend", ("go", "mojo"))
def test_c_lanes_read_the_values_of_a_column_and_not_its_memory(backend: str) -> None:
    """A view with a stride, a narrower integer type and Boolean flags mean what they show."""
    evaluate = {"go": backends.evaluate_go, "mojo": backends.evaluate_mojo}[backend]
    counts = np.asarray([0, 1, 2, 3, 7], dtype=np.int64)
    flags = np.asarray([0, 0, 0, 1, 0], dtype=np.uint8)
    table = np.stack([counts, np.full(5, 9)], axis=1)
    columns: list[tuple[Any, Any]] = [
        (table[:, 0], flags),
        (counts.astype(np.int32), flags),
        (counts, flags.astype(np.bool_)),
        (counts, np.stack([flags, 1 - flags], axis=1)[:, 0]),
    ]
    for rows, vetoes in columns:
        events, event_count = evaluate(2, rows, vetoes)
        assert events.tolist() == [0, 0, 1, 0, 1]
        assert event_count == 2


@pytest.mark.parametrize("backend", ("go", "mojo"))
def test_c_lanes_do_not_round_a_count(backend: str) -> None:
    """A column that is no column of whole numbers is refused before the library sees it."""
    evaluate = {"go": backends.evaluate_go, "mojo": backends.evaluate_mojo}[backend]
    counts: Any = np.asarray([1.5, 2.0])
    with pytest.raises(TypeError, match="float64"):
        evaluate(2, counts, np.zeros(2, dtype=np.uint8))


@pytest.mark.parametrize("backend", ("go", "mojo"))
def test_c_abi_invalid_contract_writes_nothing(backend: str) -> None:
    """Go staging and Mojo validation passes make rejected writes atomic."""
    evaluate = library_function("mcculloch_pitts", backend, *_C_FUNCTION)
    counts = np.asarray([-1, 2], dtype=np.int64)
    flags = np.asarray([0, 0], dtype=np.uint8)
    output = np.full(2, 77, dtype=np.uint8)
    status = evaluate(1, counts.ctypes.data, flags.ctypes.data, 2, output.ctypes.data)
    assert status == -1
    np.testing.assert_array_equal(output, np.full(2, 77, dtype=np.uint8))


@pytest.mark.parametrize("backend", ("go", "mojo"))
def test_c_abi_accepts_zero_rows_without_buffers(backend: str) -> None:
    """Both C contracts define an empty stateless batch without dummy memory."""
    evaluate = library_function("mcculloch_pitts", backend, *_C_FUNCTION)
    assert evaluate(1, None, None, 0, None) == 0


def test_standalone_rust_safety_matches_public_truth_rows(tmp_path: Path) -> None:
    """Compile the separate safety kernel and compare its complete batch."""
    source = _REPOSITORY / "src/sc_neurocore/accel/rust/safety/mcculloch_pitts.rs"
    program = tmp_path / "mcculloch_pitts_trace.rs"
    binary = tmp_path / "mcculloch_pitts_trace"
    program.write_text(
        f'''include!(r#"{source}"#);

fn main() {{
    let neuron = McCullochPittsNeuron::new(2).expect("valid threshold");
    let (events, count) = neuron
        .evaluate_batch(&[0, 1, 2, 3, 2147483647], &[0, 0, 0, 1, 0])
        .expect("valid source rows");
    println!("{{:?}} {{}}", events, count);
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
        [str(binary)],
        check=True,
        capture_output=True,
        text=True,
        timeout=time_limit(30),
    )
    expected_events, expected_count = McCullochPittsNeuron(theta=2).simulate(
        _COUNTS,
        _FLAGS,
        backend="python",
    )
    assert completed.stdout.strip() == f"{expected_events.tolist()} {expected_count}"
