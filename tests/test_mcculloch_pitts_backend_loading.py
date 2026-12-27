# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Real McCulloch-Pitts backend loading and build contracts

"""Build and resolve every maintained exact McCulloch--Pitts execution lane."""

from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path

import numpy as np
import pytest

from sc_neurocore.accel import mcculloch_pitts as backends
from sc_neurocore.accel.mojo.isa_baseline import pin_isa
from tools.host_limits import time_limit

_REPOSITORY = Path(__file__).resolve().parents[1]
_COUNTS = np.asarray([0, 1, 2, 2, (1 << 31) - 1], dtype=np.int64)
_FLAGS = np.asarray([0, 0, 0, 1, 0], dtype=np.uint8)


def test_rust_batch_binding_stays_out_of_crate_root() -> None:
    """Keep Model33 implementation in its claimed per-neuron binding module."""
    crate_root = (_REPOSITORY / "engine/src/lib.rs").read_text(encoding="utf-8")
    registry = (_REPOSITORY / "engine/src/pyo3_neurons.rs").read_text(encoding="utf-8")
    binding = (_REPOSITORY / "engine/src/bindings/mcculloch_pitts.rs").read_text(encoding="utf-8")

    assert "mcculloch_pitts" not in crate_root
    assert '#[path = "bindings/mcculloch_pitts.rs"]' in registry
    assert "mcculloch_pitts_binding::register(m)?;" in registry
    assert "fn py_mcculloch_pitts_evaluate_batch" in binding


def test_rust_engine_package_reexports_exact_batch() -> None:
    """Reach the full signed-count batch through the installed package."""
    import sc_neurocore_engine

    events, event_count = sc_neurocore_engine.py_mcculloch_pitts_evaluate_batch(
        2,
        _COUNTS,
        _FLAGS,
    )
    assert np.asarray(events).tolist() == [0, 0, 1, 0, 1]
    assert event_count == 2


def test_rust_same_name_class_exposes_source_truth_tables() -> None:
    """The PyO3 class implements OR, AND, absolute veto and strict counts."""
    import sc_neurocore_engine

    logical_or = sc_neurocore_engine.McCullochPittsNeuron()
    assert [logical_or.step(count) for count in (0, 1, 2)] == [0, 1, 1]
    assert logical_or.step((1 << 31) - 1, True) == 0
    assert logical_or.get_state() == {}
    logical_or.reset()

    logical_and = sc_neurocore_engine.McCullochPittsNeuron(theta=2)
    assert [logical_and.step(count) for count in (0, 1, 2)] == [0, 0, 1]
    with pytest.raises(ValueError, match="theta must be an integer"):
        sc_neurocore_engine.McCullochPittsNeuron(theta=1.5)
    with pytest.raises(ValueError, match="excitatory_count must be an integer"):
        logical_or.step(-1)


def test_julia_loader_executes_committed_module() -> None:
    """Load the Julia source and execute the exact varying-input rule."""
    assert backends.ensure_julia_loaded()
    events, event_count = backends.evaluate_julia(2, _COUNTS, _FLAGS)
    assert events.tolist() == [0, 0, 1, 0, 1]
    assert event_count == 2


def test_go_c_shared_build_reproduces_committed_header(tmp_path: Path) -> None:
    """Build the cgo package and pin its generated public ABI byte-for-byte."""
    source = _REPOSITORY / "src/sc_neurocore/accel/go/neurons/mcculloch_pitts"
    output = tmp_path / "libmcculloch_pitts.so"
    subprocess.run(
        ["go", "build", "-buildmode=c-shared", "-o", str(output), "."],
        cwd=source,
        check=True,
        capture_output=True,
        text=True,
        timeout=time_limit(120),
    )
    library = ctypes.CDLL(str(output))
    assert library.mcculloch_pitts_evaluate_c is not None
    assert output.with_suffix(".h").read_bytes() == (source / "libmcculloch_pitts.h").read_bytes()


def test_mojo_shared_build_exports_exact_batch(tmp_path: Path, mojo_cli: str) -> None:
    """Compile the maintained Mojo source and resolve its C ABI."""
    source = _REPOSITORY / "src/sc_neurocore/accel/mojo/kernels/mcculloch_pitts.mojo"
    output = tmp_path / "libmcculloch_pitts.so"
    subprocess.run(
        pin_isa([mojo_cli, "build", "--emit", "shared-lib", "-o", str(output), str(source)]),
        check=True,
        capture_output=True,
        text=True,
        timeout=time_limit(120),
    )
    assert ctypes.CDLL(str(output)).mcculloch_pitts_evaluate_c is not None


def test_staged_go_and_mojo_artifacts_reload_through_dispatcher() -> None:
    """Resolve both actual staged libraries through production loaders."""
    assert backends.ensure_go_loaded()
    assert backends.ensure_mojo_loaded()
    for evaluate in (backends.evaluate_go, backends.evaluate_mojo):
        events, event_count = evaluate(2, _COUNTS, _FLAGS)
        assert events.tolist() == [0, 0, 1, 0, 1]
        assert event_count == 2
