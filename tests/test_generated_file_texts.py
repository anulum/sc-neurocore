# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — tests for the texts of the caller in generated files

"""A name, a word or a path of the caller adds no line of its own to a generated file."""

from __future__ import annotations

import importlib
import inspect
import pkgutil
from collections.abc import Callable
from dataclasses import replace
from typing import Any
from xml.etree import ElementTree

import pytest

import sc_neurocore.compiler
from sc_neurocore._script_text import ScriptTextRefused, script_path, script_word
from sc_neurocore.compiler.certification_gen import (
    CertificationItem,
    generate_certification_evidence,
)
from sc_neurocore.compiler.constraint_gen import generate_constraints
from sc_neurocore.compiler.fpga_wrapper import equation_to_fpga
from sc_neurocore.compiler.intelligence.bitstream_encryption import generate_bitstream_encryption
from sc_neurocore.compiler.intelligence.bitstream_flow import generate_oss_makefile
from sc_neurocore.compiler.intelligence.debug_probes import insert_debug_probes
from sc_neurocore.compiler.intelligence.drift_compensation import generate_drift_compensator
from sc_neurocore.compiler.intelligence.dvfs_controller import generate_dvfs_controller
from sc_neurocore.compiler.intelligence.equivalence_sketch import generate_equivalence_sketch
from sc_neurocore.compiler.intelligence.hil_calibration import generate_hil_calibration
from sc_neurocore.compiler.intelligence.hls_export import generate_hls_cpp
from sc_neurocore.compiler.intelligence.learning_export import (
    export_learning_config,
    generate_learning_params,
)
from sc_neurocore.compiler.intelligence.power_state_machine import generate_power_state_machine
from sc_neurocore.compiler.intelligence.shadow_twin import generate_digital_twin
from sc_neurocore.compiler.intelligence.tcl_gen import generate_tcl_project
from sc_neurocore.compiler.intelligence.thermal_analysis import (
    generate_thermal_constraints,
    thermal_analysis,
)
from sc_neurocore.compiler.operator_abstraction import LiftedSignal, abstract_to_free_inputs
from sc_neurocore.compiler.riscv_driver import generate_riscv_driver
from sc_neurocore.compiler.sby_formal import generate_sby_script
from sc_neurocore.compiler.whitebox_taps import StateTap, expose_state_taps
from sc_neurocore.hdl_gen._ident import HardwareNameRefused, checked_states
from sc_neurocore.neurons.equation_builder import from_equations

PLANTED = "m\nendmodule\nmodule planted"
EQUATIONS = {"v": "(-v + I) / 10.0"}
NEURON = from_equations(
    "dv/dt = (-v + I) / 10.0", threshold="v > 1.0", reset="v = 0.0", init={"v": 0.0}
)

#: Arguments that a generator needs besides the name of its module.
ARGUMENTS: dict[str, object] = {
    "equations": EQUATIONS,
    "items": [],
    "neuron": NEURON,
    "owner_id": "owner",
    "params": {"P_GAIN": 16},
    "profile_name": "artix7",
    "state_vars": ["v"],
    "target": "artix7",
    "vendor": "xilinx",
    "verilog_source": "module fine; endmodule",
    "weights": [[1, 2]],
}

#: Generators that take a module name and need a look of their own, with the reason.
ELSEWHERE = {
    "compile_multi_target": "hands the name to the compiler, which refuses it",
    "embed_watermark": "returns a digest of the name",
    "equation_to_fpga": "has a test below",
    "generate_host_driver": "makes an identifier out of every name",
    "generate_provenance_chain": "returns the name in a record, not in a file",
    "generate_sbom": "writes the name through json",
    "generate_thermal_constraints": "has a test below",
    "lint_side_channels": "returns no name",
    "model_source": "has the settings of the compiler, which refuses the name",
    "obfuscate_ip": "returns no name",
    "protect_ip_pqc": "returns a digest of the name",
    "write_precision_formal_evidence_bundle": "has its own tests of the name",
}


def _generators() -> dict[str, Callable[..., object]]:
    """Return every public function of the compiler package that takes a module name."""
    found: dict[str, Callable[..., object]] = {}
    package = sc_neurocore.compiler
    for entry in pkgutil.walk_packages(package.__path__, f"{package.__name__}."):
        if entry.name.split(".")[-1].startswith("_"):
            continue
        module = importlib.import_module(entry.name)
        for name, function in inspect.getmembers(module, inspect.isfunction):
            if (
                function.__module__ == entry.name
                and not name.startswith("_")
                and "module_name" in inspect.signature(function).parameters
            ):
                found[f"{entry.name.removeprefix(package.__name__ + '.')}.{name}"] = function
    return found


GENERATORS = _generators()


@pytest.mark.parametrize("name", [key for key in GENERATORS if key.split(".")[-1] not in ELSEWHERE])
def test_a_generator_refuses_a_module_name_with_a_line_break(name: str) -> None:
    """The name reaches no file, and the refusal names what is wrong."""
    generate = GENERATORS[name]
    needed = {
        key: ARGUMENTS[key]
        for key, parameter in inspect.signature(generate).parameters.items()
        if parameter.default is inspect.Parameter.empty and key != "module_name"
    }
    generate(module_name="fine_name", **needed)
    with pytest.raises(HardwareNameRefused, match="(?i)module name"):
        generate(module_name=PLANTED, **needed)


@pytest.mark.parametrize(
    "name",
    [
        key
        for key, generate in GENERATORS.items()
        if key.split(".")[-1] not in ELSEWHERE
        and "equations" in inspect.signature(generate).parameters
    ],
)
def test_a_generator_refuses_a_state_with_a_line_break(name: str) -> None:
    """The names of the states go into the file as well as the name of the module."""
    generate = GENERATORS[name]
    needed = {
        key: ARGUMENTS[key]
        for key, parameter in inspect.signature(generate).parameters.items()
        if parameter.default is inspect.Parameter.empty and key not in ("module_name", "equations")
    }
    generate(module_name="fine_name", equations=EQUATIONS, **needed)
    with pytest.raises(HardwareNameRefused, match="(?i)state variable.*planted"):
        generate(module_name="fine_name", equations={**EQUATIONS, PLANTED: "-v"}, **needed)


def test_the_list_of_exceptions_names_existing_generators() -> None:
    """A generator that is gone or renamed leaves the list too."""
    assert set(ELSEWHERE) <= {key.split(".")[-1] for key in GENERATORS}


def test_the_board_wrapper_refuses_the_name() -> None:
    """The wrapper goes through the compiler, which checks the name first."""
    with pytest.raises(HardwareNameRefused):
        equation_to_fpga(
            "dv/dt = (-v + I) / 10.0",
            threshold="v > 1.0",
            reset="v = 0.0",
            init={"v": 0.0},
            module_name=PLANTED,
        )


@pytest.mark.parametrize(
    "write",
    [
        lambda bad: insert_debug_probes("fine", {bad: "-v"}),
        lambda bad: generate_power_state_machine("fine", states=["ACTIVE", bad]),
        lambda bad: generate_riscv_driver("fine", {bad: 16}),
        lambda bad: generate_constraints("fine", clock_port=bad),
        lambda bad: generate_constraints("fine", reset_port=bad),
        lambda bad: checked_states(["v", bad]),
    ],
)
def test_a_state_a_port_and_a_parameter_have_a_hardware_name(
    write: Callable[[str], object],
) -> None:
    """Every name that becomes one in the generated file is checked like the module name."""
    with pytest.raises(HardwareNameRefused, match="planted"):
        write(PLANTED)


@pytest.mark.parametrize("bad", ["", "-force", "a b", "a;exec", "$(X)", "[exec id]", "a\nb", "a'b"])
@pytest.mark.parametrize(
    "write",
    [
        lambda bad: script_word(bad, "device"),
        lambda bad: script_path(bad, "source file"),
        lambda bad: generate_oss_makefile("fine", device=bad),
        lambda bad: generate_oss_makefile("fine", package=bad),
        lambda bad: generate_oss_makefile("fine", verilog_files=["fine.v", bad]),
        lambda bad: generate_oss_makefile("fine", pcf_file=bad),
        lambda bad: generate_tcl_project("fine", part=bad),
        lambda bad: generate_tcl_project("fine", verilog_files=[bad]),
        lambda bad: generate_tcl_project("fine", constraint_file=bad),
        lambda bad: generate_bitstream_encryption("fine", key_source=bad),
        lambda bad: generate_digital_twin("fine", EQUATIONS, bad),
    ],
)
def test_a_word_or_a_path_of_a_script_stays_one_word(
    write: Callable[[str], object], bad: str
) -> None:
    """Tcl, Make and a shell would split it, replace a part of it or run it."""
    with pytest.raises(ScriptTextRefused, match="^Invalid "):
        write(bad)


@pytest.mark.parametrize(
    "path",
    ["top.v", "../rtl/top.v", "/home/u/rtl/top-2.sv", "C:/work/top.v", "práca/top.v", "a+b@2/x.v"],
)
def test_an_ordinary_path_stays_as_it_is(path: str) -> None:
    """Folders, a drive and letters of any language pass, in the script too."""
    assert script_path(path, "source file") == path
    assert f"add_files {path}\n" in generate_tcl_project("fine", verilog_files=[path])


@pytest.mark.parametrize("word", ["xc7a35tcpg236-1", "5CSEBA6U23I7", "um5g-85k", "_top", "VDD1.8"])
def test_an_ordinary_word_stays_as_it_is(word: str) -> None:
    """Names of parts and nets are no hardware identifiers and pass."""
    assert script_word(word, "part") == word


def test_free_texts_stay_inside_their_comment_or_step() -> None:
    """A label is free, so its line break is written as its code instead of being refused."""
    controller = generate_drift_compensator("fine", compensation_method=PLANTED)
    assert "\nmodule planted" not in controller.verilog_controller
    assert r"— m\x0aendmodule\x0amodule planted method" in controller.verilog_controller
    plan = generate_hil_calibration("fine", EQUATIONS, correction_model=PLANTED)
    assert any(
        r"Fit m\x0aendmodule\x0amodule planted coefficients" in step for step in plan.protocol_steps
    )
    sketch = generate_equivalence_sketch("fine", {"v": "-v\nplanted"})
    assert r"   v' = -v\x0aplanted" in sketch.proof_steps
    twin = generate_digital_twin("fine", {"v": "-v\nplanted = 1"}, "artix7")
    assert r"        # v = -v\x0aplanted = 1" in twin.splitlines()


def test_certification_evidence_stays_well_formed() -> None:
    """The texts of a requirement come back from the document as they went in."""
    texts = ("REQ\"1'\n\t\r<&>", "a < b & c", "</design_ref><planted/>", "it's < & done")
    document = generate_certification_evidence(
        "fine", [CertificationItem(*texts)], dal_level="<DAL>"
    )
    root = ElementTree.fromstring(document.encode("utf-8"))
    requirement = root.find("traceability_matrix/requirement")
    assert requirement is not None and root.findtext("level") == "<DAL>"
    assert (requirement.get("id"), *(child.text for child in requirement)) == texts


def test_thermal_constraints_refuse_the_name() -> None:
    """The analysis is a number; the name goes into the constraint file."""
    analysis = thermal_analysis(500.0, 100.0)
    assert "fine" in generate_thermal_constraints("fine", analysis)
    with pytest.raises(HardwareNameRefused):
        generate_thermal_constraints(PLANTED, analysis)
    marked = generate_thermal_constraints("fine", replace(analysis, hotspot_risk=PLANTED))
    assert r"Hotspot risk: m\x0aendmodule\x0amodule planted" in marked


def test_the_choices_of_a_generator_are_closed() -> None:
    """An unknown mode or operating system is refused before a line is written."""
    mode: Any = "bmc\nplanted"
    with pytest.raises(ValueError, match="Invalid mode"):
        generate_sby_script("fine", mode=mode)
    rtos: Any = "*/ planted"
    with pytest.raises(ValueError, match="Unsupported rtos"):
        generate_riscv_driver("fine", {"P_GAIN": 16}, rtos=rtos)
    with pytest.raises(ValueError, match="hls_tool must be"):
        generate_hls_cpp("fine", EQUATIONS, hls_tool="vitis\n#error planted")


@pytest.mark.parametrize("key", ["freq_mhz", "voltage_mv"])
def test_an_operating_point_holds_numbers(key: str) -> None:
    """A frequency or a voltage goes into the controller as it is, so a text is refused."""
    points: list[dict[str, Any]] = [
        {"freq_mhz": 50, "voltage_mv": 700},
        {"freq_mhz": 100, "voltage_mv": 850},
    ]
    assert "target_freq_mhz <= 100;" in generate_dvfs_controller("fine", operating_points=points)
    points[1][key] = "1; end planted"
    with pytest.raises(ValueError, match="frequency and voltage are numbers"):
        generate_dvfs_controller("fine", operating_points=points)


def test_a_learning_rule_stays_one_value_of_the_document() -> None:
    """A plain name stands as it is, and any other text stands in quotes on one line."""
    plain = export_learning_config(generate_learning_params(), output_format="yaml").splitlines()
    assert "learning_rule: stdp" in plain and "target_platform: akida2" in plain
    odd = generate_learning_params(learning_rule="a\nplanted: 1", target="SpiNNaker 2")
    lines = export_learning_config(odd, output_format="yaml").splitlines()
    assert len(lines) == len(plain)
    assert r'learning_rule: "a\nplanted: 1"' in lines
    assert 'target_platform: "SpiNNaker 2"' in lines
    for word in ("null", "Yes", "off"):
        named = export_learning_config(
            generate_learning_params(learning_rule=word), output_format="yaml"
        )
        assert f'learning_rule: "{word}"\n' in named


def test_a_port_that_a_proof_adds_has_a_hardware_name() -> None:
    """The new port of a tap or of a lifted signal is a line of the module."""
    source = "module m (input wire a, output wire y);\nwire p = a;\nassign y = p;\nendmodule\n"
    assert "output wire t" in expose_state_taps(source, top="m", taps=[StateTap("t", "p")])
    with pytest.raises(HardwareNameRefused, match="tap port"):
        expose_state_taps(source, top="m", taps=[StateTap(PLANTED, "p")])
    assert "input wire q" in abstract_to_free_inputs(
        source, top="m", signals=[LiftedSignal("p", "q")]
    )
    with pytest.raises(HardwareNameRefused, match="lifted port"):
        abstract_to_free_inputs(source, top="m", signals=[LiftedSignal("p", PLANTED)])
