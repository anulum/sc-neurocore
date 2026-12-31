# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Actual authored equation hardware-path entry points

"""Exercise authored equation admission, real parity, synthesis and evidence."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import TypedDict

import pytest

from sc_neurocore.cli import main
from sc_neurocore.studio.equation_hardware_path import run_equation_hardware_path
from sc_neurocore.studio.equation_ir_schema import AuthoredEquationModel
from sc_neurocore.studio.hardware_path import HardwarePathRefusal
from sc_neurocore.studio.synthesis import run_synthesis_terminal
from tests.studio_linked_installation import changed_installation, run_in_installation


def _lif() -> AuthoredEquationModel:
    """Return an authored leaky integrate-and-fire model with event reset."""
    return AuthoredEquationModel.model_validate(
        {
            "equations": [{"name": "v", "expression": "I - 0.5 * v"}],
            "dt": {"value": 0.5},
            "threshold": "v >= 1.0",
            "reset": [{"name": "v", "expression": "0.0"}],
        }
    )


def test_authored_model_runs_real_parity_and_synthesis(tmp_path: Path) -> None:
    """Use an authored LIF to produce matching C/RTL and a digest-bound netlist."""
    out = tmp_path / "lif"
    result = run_equation_hardware_path(_lif(), out_dir=out, current=1.0, n_steps=8, target="ice40")
    manifest = result.manifest
    assert manifest["request"]["source"] == "authored-equation"
    assert manifest["model"] == "sc_equation_neuron"
    for name, record in manifest["artifacts"].items():
        assert record["sha256"] == hashlib.sha256((out / name).read_bytes()).hexdigest()
    parity = json.loads((out / "cosim/report.json").read_bytes())
    assert parity["bit_exact"] and parity["stress"]["bit_exact"]
    assert parity["sample_count"] == 8
    assert parity["stress"]["sample_count"] == 56
    assert (out / "cosim/reference_trace.json").read_bytes() == (
        out / "cosim/rtl_trace.json"
    ).read_bytes()
    assert (out / "cosim/stress_reference_trace.json").read_bytes() == (
        out / "cosim/stress_rtl_trace.json"
    ).read_bytes()
    assert parity["signals"] == ["spike_out", "v_out"]
    guarantees = json.loads((out / "guarantees.json").read_bytes())
    assert guarantees["classification"] == "CO-SIMULATED ONLY"
    synthesis = json.loads((out / "synthesis/report.json").read_bytes())
    assert synthesis["success"] is True
    if shutil.which("nextpnr-ice40") is not None:
        traceability = json.loads((out / "rtl/compile_traceability.json").read_bytes())
        assert synthesis["source_chain"]["compile_input_sha256"] == traceability["input_sha256"]
        with pytest.raises(ValueError, match="requires catalogue-model or authored-equation"):
            run_synthesis_terminal(
                (out / "rtl/sc_equation_neuron.v").read_text(),
                "ice40",
                compile_traceability={**traceability, "source": "ode"},
                cosim_parity=parity,
            )
        parity["configuration"]["compile_input_sha256"] = "0" * 64
        with pytest.raises(ValueError, match="compile/co-simulation inputs do not match"):
            run_synthesis_terminal(
                (out / "rtl/sc_equation_neuron.v").read_text(),
                "ice40",
                compile_traceability=traceability,
                cosim_parity=parity,
            )


def test_equation_cli_preserves_ordered_map_declarations(tmp_path: Path) -> None:
    """The real command retains the ordered source and qualifies a two-state map."""
    source = tmp_path / "map.json"
    declaration = {
        "method": "map",
        "equations": [
            {"name": "z", "expression": "0.5 * z + I"},
            {"name": "a", "expression": "z - a"},
        ],
    }
    source.write_text(json.dumps(declaration))
    out = tmp_path / "result"
    assert (
        main(
            [
                "hardware-path",
                "--equation",
                str(source),
                "-o",
                str(out),
                "--target",
                "ice40",
                "--q-format",
                "Q4.4",
                "--current",
                "0.125",
                "--steps",
                "6",
                "--module-name",
                "authored_map",
            ]
        )
        == 0
    )
    report = json.loads((out / "hardware_path.json").read_bytes())
    assert report["request"]["equation_model"]["equations"] == declaration["equations"]
    assert report["request"]["equation_model"]["method"] == "map"
    assert report["status"] == "completed"
    assert (out / "rtl/authored_map.v").is_file()


def test_differing_emitted_equation_rtl_never_reaches_synthesis(tmp_path: Path) -> None:
    """A compiler with a wrong integrator gain fails the parity run and stops the path."""
    fault = """from sc_neurocore.neurons.equation_builder import EquationNeuron as _Neuron

_committed = compile_to_verilog


def compile_to_verilog(_neuron, module_name, width, fraction):
    changed = _Neuron({"v": "2 * I - 0.5 * v"}, dt=0.5, threshold="v >= 1.0", reset={"v": "0.0"})
    return _committed(changed, module_name, width, fraction)
"""
    source = changed_installation(tmp_path / "wrong", "compiler/verilog_compiler.py", fault)
    script = """
import json, pathlib, sys
from sc_neurocore.studio.equation_hardware_path import run_equation_hardware_path
from sc_neurocore.studio.equation_ir_schema import AuthoredEquationModel
from sc_neurocore.studio.hardware_path import HardwarePathRefusal
model = AuthoredEquationModel.model_validate_json(sys.argv[1])
out = pathlib.Path(sys.argv[2])
try:
    run_equation_hardware_path(model, out_dir=out, current=1.0, n_steps=8, target="ice40")
except HardwarePathRefusal as refusal:
    answer = {"code": refusal.code, "text": str(refusal), "manifest": str(refusal.manifest_path)}
    print(json.dumps(answer))
"""
    out = tmp_path / "different"
    answer = run_in_installation(source, script, _lif().model_dump_json(), str(out))
    assert "first difference" in answer["text"]
    assert answer["code"] == "cosim-not-bit-exact"
    assert answer["manifest"] == str(out / "hardware_path.json")
    assert not (out / "synthesis").exists()


class _HardwareOptions(TypedDict, total=False):
    """Optional authored path inputs for the refusal matrix."""

    q_format: str
    module_name: str
    target: str
    n_steps: int
    current: float


@pytest.mark.parametrize(
    ("option", "message"),
    [
        ({"q_format": "Q24.24"}, "requires a signed 8, 16 or 32-bit Q-format"),
        ({"module_name": "../escape"}, "Invalid module name"),
        ({"target": "unknown"}, "Unknown target"),
        ({"n_steps": 0}, "n_steps must be between"),
        ({"current": 1e30}, "outside Q8.8"),
        ({"current": float("inf")}, "Current must be finite"),
    ],
)
def test_equation_refusals_do_not_synthesise(
    option: _HardwareOptions, message: str, tmp_path: Path
) -> None:
    """Check that authored input and stimulus refusals never reach synthesis."""
    with pytest.raises(HardwarePathRefusal, match=message):
        run_equation_hardware_path(_lif(), out_dir=tmp_path / "refused", **option)
    assert not (tmp_path / "refused/synthesis").exists()


def test_authoring_unsupported_name_is_reported(tmp_path: Path) -> None:
    """Unknown authored operations are named before a synthesis artefact is made."""
    model = AuthoredEquationModel.model_validate(
        {"equations": [{"name": "v", "expression": "unrecognised_drive(I)"}]}
    )
    with pytest.raises(HardwarePathRefusal, match="unrecognised_drive"):
        run_equation_hardware_path(model, out_dir=tmp_path / "refused")
    assert not (tmp_path / "refused/synthesis").exists()


def test_cli_refuses_invalid_declarations_and_conflicting_modes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The command distinguishes unreadable input, invalid JSON and catalogue mode."""
    source = tmp_path / "authored.json"
    output = tmp_path / "run"
    command = ["hardware-path", "--equation", str(source), "-o", str(output)]
    assert main([*command, "--list"]) == 1
    assert "cannot be combined" in capsys.readouterr().out
    assert main([*command, "--dt", "0.5"]) == 1
    assert "set parameters, dt and method" in capsys.readouterr().out
    assert main(command) == 1
    assert "cannot load authored equation" in capsys.readouterr().out
    source.write_text("{")
    assert main(command) == 1
    assert "cannot load authored equation" in capsys.readouterr().out
    assert not output.exists()


def test_equation_refuses_a_numeric_contract_without_a_c_mirror(tmp_path: Path) -> None:
    """Expose the precise unsupported multi-substep event rule."""
    model = _lif().model_copy(update={"substeps": 2})
    with pytest.raises(HardwarePathRefusal, match="substeps > 1"):
        run_equation_hardware_path(model, out_dir=tmp_path / "refused")
    assert not (tmp_path / "refused/rtl").exists()


def test_equation_synthesis_only_preserves_parity_evidence(tmp_path: Path) -> None:
    """Synthesize on the Xilinx lane and record why routing did not run."""
    result = run_equation_hardware_path(
        _lif(), out_dir=tmp_path / "synthesised", current=1, n_steps=4, target="xilinx"
    )
    stages = {row["stage"]: row for row in result.manifest["stages"]}
    assert stages["cosimulation"]["bit_exact"] is True
    assert stages["synthesis"]["status"] == "completed"
    assert stages["place_and_route"]["status"] == "not run"


def test_equation_refuses_when_synthesis_tool_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Remove external tools through real path resolution and require a refusal."""
    monkeypatch.setenv("PATH", str(tmp_path))
    out = tmp_path / "refused"
    with pytest.raises(HardwarePathRefusal, match="Yosys is unavailable") as caught:
        run_equation_hardware_path(_lif(), out_dir=out)
    assert caught.value.stage == "capabilities"
    assert not (out / "synthesis").exists()


def test_equation_refuses_a_state_outside_its_format(tmp_path: Path) -> None:
    """Reject the authored initial value before encoding it as a different state."""
    model = AuthoredEquationModel.model_validate(
        {
            "equations": [{"name": "v", "expression": "I - v"}],
            "initial_state": [{"name": "v", "value": 200}],
        }
    )
    with pytest.raises(HardwarePathRefusal, match="Q8.8 cannot hold this neuron"):
        run_equation_hardware_path(model, out_dir=tmp_path / "refused")
    assert not (tmp_path / "refused/rtl").exists()


def test_missing_cosimulation_tools_stops_authored_synthesis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Leave the real Yosys binary visible while removing the C and RTL tools."""
    executable = shutil.which("yosys")
    assert executable is not None
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "yosys").symlink_to(executable)
    monkeypatch.setenv("PATH", str(bin_dir))
    out = tmp_path / "refused"
    with pytest.raises(HardwarePathRefusal, match="co-simulation tools unavailable") as caught:
        run_equation_hardware_path(_lif(), out_dir=out)
    assert caught.value.code == "cosim-failed"
    assert not (out / "synthesis").exists()


def test_equation_cli_reports_stage_and_refusal_record(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Print a stage refusal with its manifest and preserve an occupied output."""
    source = tmp_path / "model.json"
    source.write_text(_lif().model_dump_json())
    out = tmp_path / "result"
    command = ["hardware-path", "--equation", str(source), "-o", str(out)]
    assert main([*command, "--target", "unknown"]) == 1
    message = capsys.readouterr().out
    assert "refused at capabilities" in message
    assert str(out / "hardware_path.json") in message
    retained = (out / "hardware_path.json").read_bytes()
    assert main(command) == 1
    assert "refused at output" in capsys.readouterr().out
    assert (out / "hardware_path.json").read_bytes() == retained
