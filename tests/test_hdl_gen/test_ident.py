# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Identifier sanitisation regressions for HDL-facing paths

"""Public HDL identifier policy and its generation/project consumers."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from sc_neurocore.compiler.equation_compiler import equation_to_fpga
from sc_neurocore.compiler.equivalence_miter import MiterPort, build_equivalence_miter
from sc_neurocore.compiler.intelligence import (
    generate_bram_array,
    generate_dvs_aer_bridge,
    generate_weight_rom,
)
from sc_neurocore.compiler.intelligence import generate_tmr_wrapper as neuron_wrapper
from sc_neurocore.compiler.mlir_emitter import MLIREmitter, MLIRNode
from sc_neurocore.export.compiler_export import CompilerExporter
from sc_neurocore.hdl_gen import HardwareNameRefused, sanitize_ident
from sc_neurocore.hdl_gen.tmr_wrapper import generate_tmr_wrapper
from sc_neurocore.hdl_gen.verilog_generator import VerilogGenerator
from tests.studio_linked_installation import REPOSITORY, run_in_installation

_LOAD_THE_PROJECT = """
import json
from sc_neurocore.studio.project import load_project
try:
    refused = repr(load_project("malicious"))
except ValueError as error:
    refused = str(error)
print(json.dumps({"refused": refused}))
"""


class MockNode:
    """Graph node input accepted by the compiler exporter protocol."""

    def __init__(self, t: str, i: str, ins: list[str], out: str) -> None:
        """Retain the fields required by the exporter node protocol."""
        self.type = t
        self.id = i
        self.inputs = ins
        self.output = out


class MockGraph:
    """Ordered exporter input containing the supplied graph nodes."""

    def __init__(self, nodes: list[MockNode]) -> None:
        """Retain the graph nodes without transforming their names."""
        self.nodes = nodes


@pytest.mark.parametrize("name", ["hidden_layer_0", "_my_signal", "mzi42", "a" * 64, "ASSIGN"])
def test_sanitize_ident_accepts_valid_names(name: str) -> None:
    """Preserve every accepted name exactly through the public API."""
    assert sanitize_ident(name) == name


@pytest.mark.parametrize(
    "name",
    ['hidden"; // injected', "a" * 65, "9starts_with_digit", "with-dash", "module", "always"],
)
def test_sanitize_ident_rejects_invalid_names(name: str) -> None:
    """Refuse malformed and reserved identifiers through the public API."""
    with pytest.raises(ValueError, match="Invalid identifier"):
        sanitize_ident(name)


def test_verilog_generator_rejects_malicious_layer_name() -> None:
    """Refuse an invalid layer name before rendering HDL."""
    gen = VerilogGenerator()
    with pytest.raises(ValueError, match="layer name"):
        gen.add_layer("Dense", 'hidden"; // injected', {"n_neurons": 4})


def test_verilog_generator_rejects_malicious_module_name() -> None:
    """Refuse an invalid top-level name when creating a generator."""
    with pytest.raises(ValueError, match="module name"):
        VerilogGenerator(module_name="test); malicious_module(")


def test_equation_to_fpga_rejects_malicious_module_name() -> None:
    """Refuse an invalid module through the equation compiler entrypoint."""
    with pytest.raises(ValueError, match="module name"):
        equation_to_fpga("dv/dt = I", init={"v": 0.0}, module_name="test); @trojan(")


def test_equation_to_fpga_rejects_invalid_parameter_name() -> None:
    """Refuse parameter names that cannot enter generated source."""
    with pytest.raises(ValueError, match="parameter name"):
        equation_to_fpga("dv/dt = I", params={"bad-name": 1.0}, init={"v": 0.0})


def test_equation_to_fpga_rejects_reserved_state_variable_name() -> None:
    """Refuse a state variable that collides with an HDL keyword."""
    with pytest.raises(ValueError, match="state variable"):
        equation_to_fpga("dmodule/dt = I", init={"module": 0.0})


def test_mlir_emitter_rejects_invalid_module_name() -> None:
    """Refuse an invalid top-level name before MLIR generation."""
    emitter = MLIREmitter("test); @trojan(")
    emitter.emit_lfsr(16, 0xACE1)
    with pytest.raises(ValueError, match="module name"):
        emitter.generate()


def test_mlir_emitter_rejects_invalid_instance_module_name() -> None:
    """Refuse an invalid instance module before MLIR generation."""
    emitter = MLIREmitter("safe_top")
    emitter.nodes.append(
        MLIRNode(
            "hw.instance",
            [],
            "%w1",
            {"sym_name": "lfsr", "module": "bad module"},
        )
    )
    with pytest.raises(ValueError, match="module name"):
        emitter.generate()


def test_compiler_export_rejects_invalid_input_name() -> None:
    """Refuse invalid graph input names through the compiler exporter."""
    exporter = CompilerExporter()
    nodes = [MockNode("SC_AND", "m1", ["input; // bad", "input_b"], "mac_1")]
    inputs = {"input; // bad": (128,), "input_b": (128,)}
    with pytest.raises(ValueError, match="input name"):
        exporter.export_to_mlir(MockGraph(nodes), inputs)


def test_load_project_rejects_malicious_layer_name(tmp_path: Path) -> None:
    """Refuse an invalid identifier read from an actual project file."""
    payload = {
        "name": "malicious",
        "saved_at": 0.0,
        "version": "0.3.0",
        "state": {
            "layers": [{"type": "Dense", "name": 'hidden"; // injected', "params": {}}],
        },
    }
    (tmp_path / "malicious.json").write_text(json.dumps(payload), encoding="utf-8")
    answer = run_in_installation(
        REPOSITORY / "src",
        _LOAD_THE_PROJECT,
        environment={"SC_NEUROCORE_STUDIO_PROJECT_ROOT": str(tmp_path)},
    )
    assert "layer name" in answer["refused"]


@pytest.mark.parametrize(
    "word", ["cell", "uwire", "always_ff", "logic", "checker", "global", "nettype", "soft"]
)
def test_reserved_identifiers_across_hdl_outputs(word: str) -> None:
    """Reject exact keywords as modules, instances, ports and external voter references."""
    with pytest.raises(HardwareNameRefused, match=f"module name: '{word}'"):
        equation_to_fpga("dv/dt = I", init={"v": 0.0}, module_name=word)
    with pytest.raises(HardwareNameRefused, match=f"module name: '{word}'"):
        neuron_wrapper(word)
    assert f"{word}_out" in neuron_wrapper("dut", state_vars=[word])
    with pytest.raises(HardwareNameRefused, match=f"parameter name: '{word}'"):
        neuron_wrapper("dut", params={word: 16})
    with pytest.raises(HardwareNameRefused, match=f"layer name: '{word}'"):
        VerilogGenerator().add_layer("Dense", word, {"n_neurons": 4})
    with pytest.raises(HardwareNameRefused, match=f"input port: '{word}'"):
        generate_tmr_wrapper("dut", [(word, 1)], [("result", 1)])
    with pytest.raises(HardwareNameRefused, match=f"output port: '{word}'"):
        generate_tmr_wrapper("dut", [("data_in", 1)], [(word, 1)])
    with pytest.raises(HardwareNameRefused, match=f"voter module: '{word}'"):
        generate_tmr_wrapper("dut", [("data_in", 1)], [("result", 1)], voter_module=word)


def test_hdl_keyword_boundaries_in_generated_source() -> None:
    """Retain case and affixes on ordinary identifiers in the generated wrapper."""
    rtl = generate_tmr_wrapper("Cell", [("_logic", 1)], [("soft_out", 1)], voter_module="CHECKER")
    assert "module Cell_tmr" in rtl
    assert "._logic(_logic)" in rtl
    assert "CHECKER #(.DATA_WIDTH(1)) voter_soft_out" in rtl


@pytest.mark.parametrize("index", [0, 1])
def test_mlir_instance_and_parameter_names_are_checked_on_each_use(
    index: int, tmp_path: Path
) -> None:
    """Reject keywords even after a previous instance declared the same external module."""
    emitter = MLIREmitter("Cell")
    emitter.emit_lfsr(16, 17)
    emitter.emit_lfsr(16, 23)
    attributes = emitter.nodes[index].attributes
    destination = tmp_path / "export" / "design"
    attributes["sym_name"] = "cell"
    with pytest.raises(ValueError, match="signal name: 'cell'"):
        emitter.write_bundle(destination)
    assert not destination.parent.exists()
    attributes["sym_name"] = "Cell_1"
    attributes["parameters"]["logic"] = 1
    with pytest.raises(ValueError, match="parameter name: 'logic'"):
        emitter.write_bundle(destination)
    assert not destination.parent.exists()
    del attributes["parameters"]["logic"]
    assert 'hw.instance "Cell_1"' in emitter.generate()


def test_refused_mlir_reexport_preserves_existing_bundle(tmp_path: Path) -> None:
    """Keep the previous MLIR, manifest and any lowered Verilog intact on refusal."""
    emitter = MLIREmitter("Cell")
    emitter.emit_and(emitter.emit_lfsr(8, 90), emitter.emit_lfsr(8, 195))
    lower = shutil.which("circt-opt") is not None
    bundle = tmp_path / "design"
    emitter.write_bundle(bundle, run_circt=lower)
    original = {path.name: path.read_bytes() for path in bundle.iterdir()}
    assert {"Cell.mlir", "mlir_bundle_manifest.json"} <= original.keys()
    if lower:
        assert "Cell.v" in original

    emitter.nodes[1].attributes["parameters"]["logic"] = 1
    with pytest.raises(ValueError, match="parameter name: 'logic'"):
        emitter.write_bundle(bundle, run_circt=lower)
    assert {path.name: path.read_bytes() for path in bundle.iterdir()} == original


@pytest.mark.parametrize("target", ["bram", "bridge", "rom"])
def test_compiler_modules_refuse_reserved_names(target: str) -> None:
    """Validate the supplied module name before producing Verilog."""
    with pytest.raises(HardwareNameRefused, match="cell"):
        if target == "bram":
            generate_bram_array("cell")
        elif target == "bridge":
            generate_dvs_aer_bridge("cell")
        else:
            generate_weight_rom([[1]], "cell")


@pytest.mark.parametrize("format_name", ["coe", "mif"])
def test_weight_data_has_no_hdl_module_name(format_name: str) -> None:
    """A memory initialisation file has no HDL declaration."""
    assert generate_weight_rom([[1]], "cell", output_format=format_name) == generate_weight_rom(
        [[1]], output_format=format_name
    )


@pytest.mark.parametrize("role", ["miter", "dut", "reference", "port", "override"])
def test_miter_checks_generated_and_referenced_names(role: str) -> None:
    """Check the wrapper and both sides of its instantiation boundary."""
    ports = [
        MiterPort("clk", 1, False, "input"),
        MiterPort("rst_n", 1, False, "input"),
        MiterPort("cell" if role == "port" else "spike", 1, False, "output"),
    ]
    with pytest.raises(HardwareNameRefused, match="cell"):
        build_equivalence_miter(
            "cell" if role == "dut" else "design_a",
            "cell" if role == "reference" else "design_b",
            ports,
            miter_name="cell" if role == "miter" else "comparison",
            ref_params={"cell": 1} if role == "override" else None,
        )


@pytest.mark.parametrize("name", ["cell", "bit", "logic", "soft", "small", "strong", "uwire"])
def test_model_stems_do_not_stand_alone_in_verilog(name: str) -> None:
    """Keep model names that become ordinary identifiers after decoration."""
    _, state = equation_to_fpga(f"d{name}/dt = I", init={name: 0.0})
    _, parameter = equation_to_fpga("dv/dt = I", params={name: 1.0}, init={"v": 0.0})
    assert f"{name}_reg" in state and f"d{name} =" in state
    assert f"P_{name.upper()}" in parameter


@pytest.mark.parametrize(
    "wire", ["do", "dist", "design", "default", "disable", "deassign", "defparam"]
)
def test_derivative_wire_cannot_be_a_keyword(wire: str) -> None:
    """A parameter with the same stem does not produce a derivative wire."""
    name = wire[1:]
    with pytest.raises(HardwareNameRefused, match=f"state variable: '{name}'.*'{wire}'"):
        equation_to_fpga(f"d{name}/dt = I", init={name: 0.0})
    _, rtl = equation_to_fpga("dv/dt = I", params={name: 1.0}, init={"v": 0.0})
    assert f"P_{name.upper()}" in rtl


def test_equation_keyword_matrix(tmp_path: Path) -> None:
    """Compile every accepted model stem as both a state and a parameter."""
    from sc_neurocore.compiler.intelligence.bit_true_kernel import (
        generate_bittrue_kernel_from_neuron,
    )
    from sc_neurocore.hdl_gen._ident import _VERILOG_RESERVED

    if not shutil.which("iverilog") or not shutil.which("gcc"):
        pytest.skip("The keyword matrix needs Icarus and GCC")
    assert len(_VERILOG_RESERVED) == 248
    words = sorted(_VERILOG_RESERVED) + sorted(
        w[1:] for w in _VERILOG_RESERVED if w.startswith("d")
    )
    circuits: list[str] = []
    kernels: list[str] = []
    rejected: set[str] = set()
    for state in (True, False):
        start = len(circuits)
        for index, name in enumerate(words):
            var = name if state else "v"
            module = f"probe_{int(state)}_{index}"
            try:
                neuron, rtl = equation_to_fpga(
                    f"d{var}/dt = I",
                    init={var: 0.0},
                    params={} if state else {name: 1.0},
                    module_name=module,
                )
            except HardwareNameRefused as error:
                assert repr(name) in str(error)
                continue
            circuits.append(rtl)
            try:
                kernel = generate_bittrue_kernel_from_neuron(neuron, module)
            except HardwareNameRefused as error:
                assert state and repr(name) in str(error) and "reserved word of C" in str(error)
                rejected.add(name)
                continue
            path = tmp_path / f"{module}.c"
            path.write_text(kernel, encoding="utf-8")
            kernels.append(str(path))
        assert len(circuits) - start == (155 if state else 162)
    assert rejected == set(
        [
            "break",
            "continue",
            "return",
            "const",
            "do",
            "enum",
            "extern",
            "int",
            "restrict",
            "static",
            "struct",
            "typedef",
            "union",
            "void",
        ]
    )
    source = tmp_path / "models.sv"
    source.write_text("\n".join(circuits), encoding="utf-8")
    subprocess.run(["iverilog", "-g2012", "-tnull", str(source)], check=True)
    subprocess.run(["gcc", "-std=c11", "-fsyntax-only", *kernels], check=True)


@pytest.mark.parametrize("name", ["fn", "match", "self", "type"])
def test_rust_state_field_cannot_be_a_keyword(name: str) -> None:
    """Rust emits the state name as a bare field."""
    from sc_neurocore.compiler.intelligence.bit_true_kernel import (
        generate_bittrue_kernel_from_neuron,
    )

    neuron, _ = equation_to_fpga(f"d{name}/dt = I", init={name: 0.0})
    with pytest.raises(HardwareNameRefused, match=f"'{name}'.*reserved word of Rust"):
        generate_bittrue_kernel_from_neuron(neuron, language="rust")
