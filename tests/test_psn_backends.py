# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Executed sliding PSN backend and custody parity

"""Execute every declared sliding PSN backend against the paper-exact reference."""

from __future__ import annotations

import math
from pathlib import Path
import shutil
import subprocess
import sys

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - Python 3.10 compatibility path.
    import tomli as tomllib
from typing import Protocol, cast

import numpy as np
import numpy.typing as npt
import pytest

from sc_neurocore.neurons.models.psn import ParallelSpikingNeuron
from tests.engine_requirement import require_engine
from tests.julia_requirement import require_julia_executable
from tools.host_limits import time_limit

_ROOT = Path(__file__).resolve().parents[1]
_DRIVE = tuple(0.4 + 0.3 * math.sin(index * 0.17) for index in range(64))
_WEIGHTS = (0.1, -0.2, 0.35, 0.75)
_V_TH = 0.4


class _RustPSN(Protocol):
    def step(self, current: float) -> int: ...

    def set_weights(self, weights: list[float]) -> None: ...

    def get_state(self) -> dict[str, object]: ...


def _python_trace() -> npt.NDArray[np.float64]:
    neuron = ParallelSpikingNeuron(kernel_size=4, v_threshold=_V_TH, weights=_WEIGHTS)
    rows = []
    for current in _DRIVE:
        event = neuron.step(current)
        rows.append((neuron.hidden, event))
    return np.asarray(rows, dtype=np.float64)


def _parse_trace(stdout: str) -> npt.NDArray[np.float64]:
    return np.asarray(
        [[float(token) for token in line.split()] for line in stdout.splitlines()],
        dtype=np.float64,
    )


def test_production_rust_binding_matches_complete_python_state() -> None:
    """The engine binding follows the complete Python state step for step."""
    engine = require_engine()
    rust = cast(_RustPSN, engine.ParallelSpikingNeuron(kernel_size=4, v_threshold=_V_TH))
    rust.set_weights(list(_WEIGHTS))
    actual = []
    for current in _DRIVE:
        event = rust.step(current)
        state = rust.get_state()
        actual.append((cast(float, state["hidden"]), event))
    np.testing.assert_allclose(actual, _python_trace(), rtol=0.0, atol=0.0)

    before = rust.get_state()
    with pytest.raises(ValueError, match="current"):
        rust.step(math.nan)
    with pytest.raises(ValueError, match="current"):
        rust.step(math.inf)
    assert rust.get_state() == before
    with pytest.raises(ValueError, match="weights"):
        rust.set_weights([0.5])
    with pytest.raises(ValueError, match="weights"):
        rust.set_weights([0.5, math.nan, 0.5, 0.5])
    with pytest.raises(ValueError, match="kernel_size"):
        engine.ParallelSpikingNeuron(kernel_size=0)


def test_standalone_safety_rust_matches_complete_python_state(tmp_path: Path) -> None:
    """The standalone safety Rust source, compiled with rustc, follows the complete Python state."""
    rustc = shutil.which("rustc")
    if rustc is None:
        pytest.skip("rustc is not installed")
    source = _ROOT / "src/sc_neurocore/accel/rust/safety/psn.rs"
    literals = ", ".join(f"{current:.17e}_f64" for current in _DRIVE)
    weight_literals = ", ".join(f"{weight:.17e}_f64" for weight in _WEIGHTS)
    program = tmp_path / "psn_trace.rs"
    binary = tmp_path / "psn_trace"
    program.write_text(
        f'''#[path = r#"{source}"#]
mod psn;

use psn::ParallelSpikingNeuron;

fn main() {{
    let mut state = ParallelSpikingNeuron::with_kernel(4, {_V_TH});
    state.weights = vec![{weight_literals}];
    for current in [{literals}] {{
        let event = state.step(current).expect("finite configured drive");
        println!("{{:.17e}} {{}}", state.hidden, event);
    }}
}}
''',
        encoding="utf-8",
    )
    subprocess.run(
        [rustc, "--edition", "2021", "-O", str(program), "-o", str(binary)],
        check=True,
        capture_output=True,
        text=True,
        timeout=time_limit(1800),
    )
    completed = subprocess.run(
        [str(binary)], check=True, capture_output=True, text=True, timeout=time_limit(600)
    )
    np.testing.assert_allclose(_parse_trace(completed.stdout), _python_trace(), rtol=0.0, atol=0.0)


def test_go_backend_matches_complete_python_state(tmp_path: Path) -> None:
    """The Go source, built and run, follows the complete Python state."""
    go = shutil.which("go")
    if go is None:
        pytest.skip("Go is not installed")
    literals = ", ".join(f"{current:.17e}" for current in _DRIVE)
    weight_literals = ", ".join(f"{weight:.17e}" for weight in _WEIGHTS)
    program = tmp_path / "psn_trace.go"
    program.write_text(
        f"""package main

import (
    "fmt"
    services "github.com/anulum/sc-neurocore/accel/services"
)

func main() {{
    state := services.NewParallelSpikingNeuronWithKernel(4, {_V_TH})
    copy(state.Weights, []float64{{{weight_literals}}})
    for _, current := range []float64{{{literals}}} {{
        event, err := state.TryStep(current)
        if err != nil {{ panic(err) }}
        fmt.Printf("%.17e %d\\n", state.Hidden, event)
    }}
}}
""",
        encoding="utf-8",
    )
    completed = subprocess.run(
        [go, "run", str(program)],
        cwd=_ROOT / "src/sc_neurocore/accel/go",
        check=True,
        capture_output=True,
        text=True,
        timeout=time_limit(1800),
    )
    np.testing.assert_allclose(_parse_trace(completed.stdout), _python_trace(), rtol=0.0, atol=0.0)


def test_julia_backend_matches_complete_python_state() -> None:
    """The Julia source, run through the julia command, follows the complete Python state."""
    julia = require_julia_executable()
    source = _ROOT / "src/sc_neurocore/accel/julia/neurons/psn.jl"
    literals = ", ".join(f"{current:.17e}" for current in _DRIVE)
    weight_literals = ", ".join(f"{weight:.17e}" for weight in _WEIGHTS)
    program = f'''
include(raw"{source}")
using .PsnAccel
state = ParallelSpikingNeuronState(4, {_V_TH})
state.weights .= [{weight_literals}]
for current in [{literals}]
    event = step!(state, current)
    println(state.hidden, " ", event)
end
before = (copy(state.history), state.hidden)
for bad in (NaN, Inf, -Inf)
    try
        step!(state, bad)
        error("non-finite drive was accepted")
    catch error
        error isa ArgumentError || rethrow()
    end
end
(state.history, state.hidden) == before || error("invalid drive mutated state")
'''
    completed = subprocess.run(
        [julia, "--startup-file=no", "-e", program],
        check=True,
        capture_output=True,
        text=True,
        timeout=time_limit(1800),
    )
    np.testing.assert_allclose(_parse_trace(completed.stdout), _python_trace(), rtol=0.0, atol=0.0)


def test_descriptor_and_public_page_report_only_proven_backends() -> None:
    """The model descriptor and the public page list only the backends these tests prove."""
    descriptor = tomllib.loads(
        (_ROOT / "src/sc_neurocore/neurons/model_descriptors/ParallelSpikingNeuron.toml").read_text(
            encoding="utf-8"
        )
    )
    assert set(descriptor["backends"]) == {"python", "rust", "go", "julia"}
    assert all(config["status"] == "implemented" for config in descriptor["backends"].values())
    assert descriptor["provenance"]["doi"] == "10.48550/arXiv.2304.12760"

    page = (_ROOT / "docs/api/models/psn.md").read_text(encoding="utf-8")
    assert "Fang" in page
    assert "Mojo" in page and "not implemented" in page

    sc_page = (_ROOT / "docs/api/models/sc_resetting_psn.md").read_text(encoding="utf-8")
    assert "SCResettingParallelSpikingNeuron" in sc_page
    assert "count-neutral" in sc_page
