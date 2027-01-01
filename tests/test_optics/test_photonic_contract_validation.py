# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Photonic fail-closed validation contracts

"""Malformed-input, optional-backend, and simulator-boundary regression tests."""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
from pathlib import Path
from typing import Any, Callable, cast

import numpy as np
import pytest

from sc_neurocore.optics.photonic_emitter import (
    BitstreamToOptical,
    CompilationResult,
    CrosstalkModel,
    FDTD2DSolver,
    FDTDSolver,
    OpticalPulse,
    PhotonicCompiler,
    PhotonicEmitter,
    PhotonicTarget,
    WaveguidePair,
)


@dataclass
class _Node:
    """One operation of a graph, with the fields that the emitter reads."""

    type: str
    id: str
    inputs: list[str]
    output: str


@dataclass
class _Graph:
    """The operations of a graph."""

    nodes: list[_Node]


@pytest.mark.parametrize(
    "factory",
    [
        lambda: PhotonicTarget(""),
        lambda: PhotonicTarget("x", modulator_type=""),
        lambda: PhotonicTarget("x", modulation=cast(Any, "phase")),
        lambda: PhotonicTarget("x", wavelength_nm=0.0),
        lambda: PhotonicTarget("x", q_factor=0.0),
        lambda: PhotonicTarget("x", insertion_loss_db=-1.0),
        lambda: PhotonicTarget("x", thermo_optic_coeff=float("nan")),
        lambda: OpticalPulse(float("nan"), 0.5, 1550.0, 10.0),
        lambda: OpticalPulse(0.0, 1.1, 1550.0, 10.0),
        lambda: OpticalPulse(0.0, 0.5, 0.0, 10.0),
        lambda: OpticalPulse(0.0, 0.5, 1550.0, 0.0),
    ],
)
def test_value_contracts_reject_invalid_physical_inputs(factory: Callable[[], object]) -> None:
    """A target or a pulse that no device has is refused when it is made."""
    with pytest.raises((TypeError, ValueError)):
        factory()


def test_conversion_and_compiler_fail_closed_on_malformed_inputs() -> None:
    """Bits, sizes and records of the wrong kind are refused by the step that takes them."""
    with pytest.raises(TypeError):
        BitstreamToOptical(cast(Any, object()))
    converter = BitstreamToOptical(PhotonicTarget.lightmatter())
    invalid_bits = (
        np.zeros((1, 1)),
        np.array([object()], dtype=object),
        np.array([float("nan")]),
        np.array([2.0]),
    )
    for bits in invalid_bits:
        with pytest.raises((TypeError, ValueError)):
            converter.convert(bits)
    with pytest.raises(ValueError):
        converter.convert(np.array([1]), pulse_duration_ps=0.0)
    with pytest.raises(ValueError):
        converter.optical_power_profile(np.array([1]), input_power_mw=-1.0)

    with pytest.raises(TypeError):
        PhotonicCompiler(cast(Any, object()))
    compiler = PhotonicCompiler(PhotonicTarget.lightmatter())
    with pytest.raises(ValueError, match="empty"):
        compiler.compile_bitstream(cast(Any, None))
    with pytest.raises(ValueError, match="one-dimensional"):
        compiler.compile_bitstream(np.array(1))
    with pytest.raises(TypeError, match="Boolean"):
        compiler.compile_bitstream(np.array([1]), run_fdtd=cast(Any, 1))
    with pytest.raises(TypeError, match="integer"):
        compiler.compile_bitstream(np.array([1]), fdtd_steps=True)
    with pytest.raises(ValueError):
        compiler.generate_mzi_verilog(1)
    with pytest.raises(ValueError):
        compiler.generate_microring_verilog(1)

    with pytest.raises((TypeError, ValueError)):
        CompilationResult("", 1, 1.0, 1.0, "")
    with pytest.raises(TypeError):
        CompilationResult("x", True, 1.0, 1.0, "")
    with pytest.raises(ValueError):
        CompilationResult("x", 1, -1.0, 1.0, "")
    with pytest.raises(ValueError):
        CompilationResult("x", 1, 1.0, -1.0, "")
    with pytest.raises(ValueError):
        CompilationResult("x", 1, 1.0, 1.0, "", -1.0)
    with pytest.raises(TypeError):
        CompilationResult("x", 1, 1.0, 1.0, cast(Any, 1))

    result = CompilationResult("x", 0, 1.0, 1.0, "")
    with pytest.raises(NotImplementedError):
        result.to_gdsii("x.gds")
    result.num_modulators = 1
    for filename, length, pitch in (("", 1.0, 1.0), ("x.gds", 0.0, 1.0), ("x.gds", 1.0, 0.0)):
        with pytest.raises(ValueError):
            result.to_gdsii(filename, length, pitch)


@pytest.mark.skipif(
    importlib.util.find_spec("gdsfactory") is not None, reason="gdsfactory is installed here"
)
def test_a_layout_without_gdsfactory_names_what_is_missing(tmp_path: Path) -> None:
    """The export says which package to install and writes no file."""
    layout = tmp_path / "x.gds"
    with pytest.raises(ImportError, match="gdsfactory is not installed"):
        CompilationResult("x", 1, 1.0, 1.0, "").to_gdsii(str(layout))
    assert not layout.exists()


def test_fdtd_and_emitter_validation_rejects_malformed_state() -> None:
    """Grids, sources and graphs that cannot be computed are refused."""
    with pytest.raises(TypeError):
        FDTDSolver(grid_size=True)
    with pytest.raises(ValueError):
        FDTDSolver(grid_size=4, boundary_cells=5)
    with pytest.raises(ValueError):
        FDTDSolver(dt_factor=1.1)
    one_d = FDTDSolver(grid_size=12, boundary_cells=2)
    with pytest.raises(ValueError):
        one_d.inject_pulse(12)
    with pytest.raises(ValueError):
        one_d.inject_pulse(2, phase=float("nan"))
    with pytest.raises(TypeError):
        one_d.step(True)

    with pytest.raises(ValueError):
        FDTD2DSolver(nx=5, ny=5, pml_layers=5)
    with pytest.raises(ValueError):
        FDTD2DSolver(dt_factor=1.1)
    two_d = FDTD2DSolver(nx=8, ny=8, pml_layers=1)
    with pytest.raises(ValueError):
        two_d.set_waveguide(8, 2)
    with pytest.raises(ValueError):
        two_d.set_waveguide(4, 2, refractive_index=0.9)
    with pytest.raises(ValueError):
        two_d.set_waveguide(4, 2, x_end=0)
    two_d.set_waveguide(4, 1)
    with pytest.raises(ValueError):
        two_d.inject_source(8, 4)
    with pytest.raises(ValueError):
        two_d.inject_source(4, 8)
    two_d.n_map[0, 0] = float("nan")
    with pytest.raises(ValueError):
        two_d.step()
    two_d.n_map[0, 0] = 0.0
    with pytest.raises(ValueError):
        two_d.step()
    with pytest.raises(ValueError):
        two_d.field_at_point(8, 0)
    with pytest.raises(ValueError):
        two_d.cross_section(8)

    with pytest.raises(ValueError):
        PhotonicEmitter("")
    emitter = PhotonicEmitter()
    with pytest.raises(TypeError):
        emitter.emit_lumerical_netlist(object())
    with pytest.raises(ValueError, match="identifiers"):
        emitter.emit_lumerical_netlist(_Graph([_Node("x", "a", [], "x"), _Node("x", "a", [], "y")]))
    with pytest.raises(ValueError, match="outputs"):
        emitter.emit_lumerical_netlist(_Graph([_Node("x", "a", [], "x"), _Node("x", "b", [], "x")]))
    with pytest.raises(ValueError, match="cycle"):
        emitter.emit_lumerical_netlist(
            _Graph([_Node("x", "a", ["b_out"], "a_out"), _Node("x", "b", ["a_out"], "b_out")])
        )
    netlist = emitter.emit_lumerical_netlist(
        _Graph(
            [
                _Node("SC_AND", "c", ["a_out", "b_out"], "c_out"),
                _Node("LIF_MEMBRANE", "a", ["x"], "a_out"),
                _Node("LIF_MEMBRANE", "b", ["y"], "b_out"),
            ]
        )
    )
    added = [line.split()[-1] for line in netlist.splitlines() if line.startswith("ADD")]
    assert added == ["a", "b", "c"]
    with pytest.raises(ValueError, match="two inputs"):
        emitter.emit_lumerical_netlist(_Graph([_Node("SC_AND", "a", ["x"], "y")]))
    with pytest.raises(ValueError, match="requires an input"):
        emitter.emit_lumerical_netlist(_Graph([_Node("LIF_MEMBRANE", "a", [], "y")]))
    with pytest.raises(ValueError, match="two inputs"):
        emitter.emit_lumerical_netlist(_Graph([_Node("SC_AND", "a", ["x", "y", "z"], "q")]))
    with pytest.raises(ValueError, match="one only"):
        emitter.emit_lumerical_netlist(_Graph([_Node("LIF_MEMBRANE", "a", ["x", "y"], "q")]))
    with pytest.raises(ValueError, match="no photonic form for type 'SC_MUX'"):
        emitter.emit_lumerical_netlist(_Graph([_Node("SC_MUX", "a", ["x"], "y")]))


def test_every_signal_of_a_netlist_has_its_driver() -> None:
    """Following the connections leads from the inputs of the graph to its output."""
    netlist = PhotonicEmitter().emit_lumerical_netlist(
        _Graph(
            [
                _Node("SC_AND", "c", ["a_out", "b_out"], "c_out"),
                _Node("LIF_MEMBRANE", "a", ["x"], "a_out"),
                _Node("LIF_MEMBRANE", "b", ["y"], "b_out"),
            ]
        )
    )
    ports = [line.split()[1:] for line in netlist.splitlines() if line.startswith("CONNECT")]
    drivers = {signal: port for port, signal in ports if port.endswith(":out")}
    readers = {signal for port, signal in ports if not port.endswith(":out")}
    assert drivers == {"a_out": "a:out", "b_out": "b:out", "c_out": "c:out"}
    assert readers - set(drivers) == {"x", "y"}


def test_crosstalk_validation_rejects_malformed_geometry() -> None:
    """Counts, pairs and powers of the wrong kind or range are refused."""
    for value in (True, 1.5):
        with pytest.raises(TypeError):
            CrosstalkModel().analyze_bank(cast(Any, value), 200.0, 10.0)
    with pytest.raises(ValueError):
        CrosstalkModel().analyze_bank(-1, 200.0, 10.0)
    with pytest.raises(ValueError):
        WaveguidePair(core_index=1.45, cladding_index=1.45)
    model = CrosstalkModel()
    with pytest.raises(TypeError):
        model.add_pair(cast(Any, object()))
    with pytest.raises(TypeError):
        model.transfer_matrix(cast(Any, object()))
    pair = WaveguidePair()
    with pytest.raises(ValueError):
        model.compute_crosstalk(pair, cast(Any, (1.0, 0.0, 0.0)))
    with pytest.raises(ValueError):
        model.compute_crosstalk(pair, (float("nan"), 0.0))
    with pytest.raises(ValueError, match="distinct"):
        model.analyze_pairs([(1, 1)], [200.0], [10.0])


def test_no_pairs_are_analysed_in_python() -> None:
    """An empty list needs no compiled backend."""
    assert CrosstalkModel().analyze_pairs([], [], []) == {
        "pair_a": [],
        "pair_b": [],
        "gap_nm": [],
        "coupling_length_um": [],
        "coupling_coefficient_per_um": [],
        "coupling_ratio": [],
        "isolation_db": [],
        "num_pairs": 0,
        "backend": "python",
    }
