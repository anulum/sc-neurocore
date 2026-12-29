# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Executed TC-LIF backend and custody parity

"""Execute every declared TC-LIF backend against the paper-exact reference."""

from __future__ import annotations

import math
from pathlib import Path
import shutil
import subprocess

import tomllib
from typing import Protocol, cast

import numpy as np
import pytest

from sc_neurocore.neurons.models.tc_lif import TwoCompartmentLIFNeuron
from tests.engine_requirement import require_engine
from tests.julia_requirement import require_julia_executable
from tools.host_limits import time_limit

_ROOT = Path(__file__).resolve().parents[1]
_DRIVE = tuple(0.4 + 0.3 * math.sin(index * 0.17) for index in range(64))


class _RustTCLIF(Protocol):
    def step(self, i_ext: float) -> int: ...

    def get_state(self) -> dict[str, float]: ...


def _python_trace() -> np.ndarray:
    neuron = TwoCompartmentLIFNeuron()
    rows = []
    for current in _DRIVE:
        event = neuron.step(current)
        rows.append((neuron.u_d, neuron.u_s, neuron.s_prev, event))
    return np.asarray(rows, dtype=np.float64)


def _parse_trace(stdout: str) -> np.ndarray:
    return np.asarray(
        [[float(token) for token in line.split()] for line in stdout.splitlines()],
        dtype=np.float64,
    )


def test_production_rust_binding_matches_complete_python_state() -> None:
    """The engine binding follows the complete Python state step for step."""
    engine = require_engine()
    rust = cast(_RustTCLIF, engine.TwoCompartmentLIFNeuron())
    actual = []
    for current in _DRIVE:
        event = rust.step(current)
        state = rust.get_state()
        actual.append((state["u_d"], state["u_s"], state["s_prev"], event))
    np.testing.assert_allclose(actual, _python_trace(), rtol=0.0, atol=0.0)

    before = rust.get_state()
    with pytest.raises(ValueError, match="i_ext"):
        rust.step(math.nan)
    with pytest.raises(ValueError, match="i_ext"):
        rust.step(math.inf)
    assert rust.get_state() == before


def test_standalone_safety_rust_matches_complete_python_state(tmp_path: Path) -> None:
    """The standalone safety Rust source, compiled with rustc, follows the complete Python state."""
    rustc = shutil.which("rustc")
    if rustc is None:
        pytest.skip("rustc is not installed")
    source = _ROOT / "src/sc_neurocore/accel/rust/safety/tc_lif.rs"
    literals = ", ".join(f"{current:.17e}_f64" for current in _DRIVE)
    program = tmp_path / "tc_lif_trace.rs"
    binary = tmp_path / "tc_lif_trace"
    program.write_text(
        f'''#[path = r#"{source}"#]
mod tc_lif;

use tc_lif::TwoCompartmentLIFNeuron;

fn main() {{
    let mut state = TwoCompartmentLIFNeuron::new();
    for current in [{literals}] {{
        let event = state.step(current).expect("finite configured drive");
        println!("{{:.17e}} {{:.17e}} {{:.17e}} {{}}", state.u_d, state.u_s, state.s_prev, event);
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
    program = tmp_path / "tc_lif_trace.go"
    program.write_text(
        f"""package main

import (
    "fmt"
    services "github.com/anulum/sc-neurocore/accel/services"
)

func main() {{
    state := services.NewTwoCompartmentLIFNeuron()
    for _, current := range []float64{{{literals}}} {{
        event, err := state.TryStep(current)
        if err != nil {{ panic(err) }}
        fmt.Printf("%.17e %.17e %.17e %d\\n", state.UD, state.US, state.SPrev, event)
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
    source = _ROOT / "src/sc_neurocore/accel/julia/neurons/tc_lif.jl"
    literals = ", ".join(f"{current:.17e}" for current in _DRIVE)
    program = f'''
include(raw"{source}")
using .TcLifAccel
state = TwoCompartmentLIFNeuronState()
for current in [{literals}]
    event = step!(state, current)
    println(state.u_d, " ", state.u_s, " ", state.s_prev, " ", event)
end
before = (state.u_d, state.u_s, state.s_prev)
for bad in (NaN, Inf, -Inf)
    try
        step!(state, bad)
        error("non-finite drive was accepted")
    catch error
        error isa ArgumentError || rethrow()
    end
end
(state.u_d, state.u_s, state.s_prev) == before || error("invalid drive mutated state")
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
        (
            _ROOT / "src/sc_neurocore/neurons/model_descriptors/TwoCompartmentLIFNeuron.toml"
        ).read_text(encoding="utf-8")
    )
    assert set(descriptor["backends"]) == {"python", "rust", "go", "julia"}
    assert all(config["status"] == "implemented" for config in descriptor["backends"].values())
    assert descriptor["provenance"]["doi"] == "10.1609/aaai.v38i15.29625"

    page = (_ROOT / "docs/api/models/tc_lif.md").read_text(encoding="utf-8")
    assert "Zhang" in page
    assert "Mojo" in page and "not implemented" in page

    for sc_page_name, sc_marker in (
        ("sc_leaky_tc_lif.md", "SCLeakyTwoCompartmentLIFNeuron"),
        ("sc_exponential_tc_lif.md", "SCExponentialTwoCompartmentLIFNeuron"),
    ):
        sc_page = (_ROOT / "docs/api/models" / sc_page_name).read_text(encoding="utf-8")
        assert sc_marker in sc_page
        assert "count-neutral" in sc_page
