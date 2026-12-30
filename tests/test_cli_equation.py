# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — cli equation tests

"""Exercise cli equation behaviour through the public CLI."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import pytest

from sc_neurocore.compiler.equation_compiler import equation_to_fpga
from sc_neurocore.compiler.function_call_domains import function_call_contracts
from sc_neurocore.neurons.equation_builder import from_equations
from tests.cli_test_support import run_cli


def test_compile_emit_hls_writes_ap_fixed_cpp(tmp_path: Path) -> None:
    """``compile --emit-hls`` lowers the ODE to synthesisable ap_fixed HLS C++."""
    out_dir = tmp_path / "hls"
    rc = run_cli(
        "compile",
        "dv/dt = (-v + I) / 10.0",
        "--module-name",
        "lif_hls",
        "--emit-hls",
        "--hls-tool",
        "vitis",
        "--hls-threshold",
        "2.5",
        "--output",
        str(out_dir),
    )
    assert rc == 0

    hls_path = out_dir / "lif_hls.hls.cpp"
    assert hls_path.is_file()
    text = hls_path.read_text(encoding="utf-8")
    assert "ap_fixed<16,8>" in text
    assert "#pragma HLS PIPELINE II=1" in text
    assert "void lif_hls(" in text
    # The threshold flows through to the emitted spike comparison.
    assert "2.5" in text
    # The Verilog RTL is still emitted alongside the HLS C++.
    assert (out_dir / "lif_hls.v").is_file()


def test_compile_without_emit_hls_skips_cpp(tmp_path: Path) -> None:
    """Without ``--emit-hls`` no HLS C++ is written; the Verilog path is unchanged."""
    out_dir = tmp_path / "novhls"
    rc = run_cli(
        "compile",
        "dv/dt = (-v + I) / 10.0",
        "--module-name",
        "plain_neuron",
        "--output",
        str(out_dir),
    )
    assert rc == 0
    assert not (out_dir / "plain_neuron.hls.cpp").exists()
    assert (out_dir / "plain_neuron.v").is_file()


@pytest.mark.parametrize(
    "pipeline_arguments",
    [
        ("--pipeline", "auto"),
        ("--pipeline", "1", "--pipeline-points", "_mul0"),
        ("--pipeline-points", "_mul0,_mul1"),
    ],
)
def test_compile_supports_each_pipeline_configuration(
    pipeline_arguments: tuple[str, ...],
    tmp_path: Path,
) -> None:
    """Automatic, staged, and named-point pipeline modes emit valid RTL."""
    output = tmp_path / ("pipeline_" + str(len(list(tmp_path.iterdir()))))

    assert (
        run_cli(
            "compile",
            "dv/dt = v * v + I",
            "--module-name",
            "pipeline_fixture",
            *pipeline_arguments,
            "--output",
            str(output),
        )
        == 0
    )
    assert (output / "pipeline_fixture.v").is_file()


def test_compile_emits_adaptive_precision_wrapper(tmp_path: Path) -> None:
    """Adaptive precision remains wired through the installed command parser."""
    output = tmp_path / "adaptive"

    assert (
        run_cli(
            "compile",
            "dv/dt = (-v + I) / 10.0",
            "--module-name",
            "adaptive_fixture",
            "--adaptive-precision",
            "--lp-width",
            "16",
            "--lp-frac",
            "8",
            "--hp-width",
            "32",
            "--hp-frac",
            "16",
            "--output",
            str(output),
        )
        == 0
    )
    verilog = (output / "adaptive_fixture.v").read_text(encoding="utf-8")
    assert "module adaptive_fixture" in verilog


needs_yosys = pytest.mark.skipif(shutil.which("yosys") is None, reason="Yosys is required")


@needs_yosys
def test_compile_synthesises_the_verilog_it_writes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--synthesize`` runs Yosys on the module ``compile`` itself wrote.

    Before, it read the ``deploy`` layout (``hdl/*.v`` and a top ``.sv``), which
    ``compile`` never writes, and failed with ``FileNotFoundError``.
    """
    output = tmp_path / "ice40"
    rc = run_cli(
        "compile",
        "dv/dt = -v / 10.0 + I",
        "--threshold",
        "v > 1.0",
        "--reset",
        "v = 0.0",
        "--module-name",
        "synth_fixture",
        "--target",
        "ice40",
        "--synthesize",
        "--output",
        str(output),
    )
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "Synthesis complete" in out
    netlist = json.loads((output / "synth_fixture.json").read_text(encoding="utf-8"))
    assert "synth_fixture" in netlist["modules"]


@pytest.mark.skipif(
    not all(shutil.which(tool) for tool in ("yosys", "nextpnr-ecp5", "ecppack")),
    reason="Yosys, nextpnr-ecp5 and ecppack are required",
)
def test_compile_places_routes_and_packs_for_ecp5(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """ECP5 place and route writes a Trellis text configuration and ecppack packs it.

    nextpnr-ecp5 has no ``--asc`` option; before, every ECP5 run printed
    "PnR failed" after a successful synthesis.
    """
    output = tmp_path / "ecp5"
    rc = run_cli(
        "compile",
        "dv/dt = -v / 10.0 + I",
        "--threshold",
        "v > 1.0",
        "--reset",
        "v = 0.0",
        "--module-name",
        "synth_fixture",
        "--target",
        "ecp5",
        "--synthesize",
        "--output",
        str(output),
    )
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "PnR succeeded: synth_fixture.config" in out
    assert "PnR failed" not in out
    assert (output / "synth_fixture.config").is_file()
    assert (output / "synth_fixture.bit").stat().st_size > 0


@needs_yosys
def test_compile_reports_a_failed_synthesis_with_status_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A Yosys run that fails is reported as a failure, not as a missing tool.

    A directory where Yosys must write the netlist makes its ``write_json`` fail.
    """
    output = tmp_path / "blocked"
    (output / "synth_fixture.json").mkdir(parents=True)
    rc = run_cli(
        "compile",
        "dv/dt = I",
        "--module-name",
        "synth_fixture",
        "--target",
        "ice40",
        "--synthesize",
        "--output",
        str(output),
    )
    out = capsys.readouterr().out
    assert rc == 1
    assert "Yosys synthesis failed" in out
    assert "Synthesis flow failed (errors above)" in out
    assert "Yosys not found" not in out


@pytest.mark.parametrize(
    ("target", "message"),
    [("ice40", "Synthesis skipped (Yosys not found)"), ("artix7", "requires Vivado")],
)
def test_compile_reports_synthesis_it_cannot_run(
    target: str,
    message: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Without Yosys, or for a Vivado target, synthesis is skipped with the reason."""
    monkeypatch.setenv("PATH", str(tmp_path / "no-tools"))
    rc = run_cli(
        "compile",
        "dv/dt = I",
        "--target",
        target,
        "--synthesize",
        "--output",
        str(tmp_path / target),
    )
    assert rc == 0
    assert message in capsys.readouterr().out


@pytest.mark.parametrize("separator", ["; ", ";\n", "\n"])
def test_compile_equation_system_matches_fpga_api(tmp_path: Path, separator: str) -> None:
    """Preserve declaration order and parameters across RTL and optional HLS output."""
    first, second = "dx/dt = gain * y + I", "dy/dt = x - y"
    _, expected = equation_to_fpga(
        first,
        second,
        params={"gain": 0.5},
        init={"x": -1, "y": 1},
        module_name="coupled",
        dt=0.25,
    )
    assert (
        run_cli(
            "compile",
            f" {first}{separator}{second}; ",
            "--params",
            "gain=0.5",
            "--init",
            "x=-1,y=1",
            "--dt",
            "0.25",
            "--module-name",
            "coupled",
            "--emit-hls",
            "-o",
            str(tmp_path),
        )
        == 0
    )
    assert (tmp_path / "coupled.v").read_text() == expected
    hls = (tmp_path / "coupled.hls.cpp").read_text()
    assert "spike_out = (x_next > V_THRESH)" in hls
    assert hls.index("fp_t &x,") < hls.index("fp_t &y,")
    assert "fp_t d_y =" in hls and "y = y_next;" in hls


@pytest.mark.parametrize(
    ("source", "options", "reason"),
    [
        (" ; ; ", (), "at least one"),
        (
            "dv/dt = I**9",
            ("--method", "map", "--function-lowering", "lut-v1"),
            "other powers require v2",
        ),
        ("dv/dt=I; du/dt=v", ("--params", "=1"), "params"),
        ("dv/dt=I; du/dt=v", ("--init", "v=bad"), "number"),
        ("dv/dt=I; du/dt=v", ("--init", "u=nan"), "finite"),
        ("dv/dt=I; dv/dt=0", (), "duplicate"),
        ("dv/dt=I; broken", (), "Cannot parse equation"),
        ("dv/dt=I; du/dt=v", ("--reset", "v = 0; u"), "reset"),
        ("dv/dt=I; du/dt=v", ("--reset", "v = 0; v = 1"), "duplicate"),
        ("dv/dt=I; du/dt=v", ("--init", "u=1,u=2"), "duplicate"),
        ("dv/dt=I; du/dt=v", ("--params", "k=1,k=2"), "duplicate"),
    ],
)
def test_compile_rejects_ambiguous_system_before_emission(
    tmp_path: Path,
    source: str,
    options: tuple[str, ...],
    reason: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Invalid declarations must not silently drop or overwrite part of a system."""
    output = tmp_path / "invalid"
    assert run_cli("compile", source, *options, "--testbench", "--emit-hls", "-o", str(output)) == 1
    captured = capsys.readouterr()
    assert not captured.err
    assert len(captured.out.splitlines()) == 1
    assert reason in captured.out
    assert not output.exists()


@pytest.mark.parametrize("tool", ["vitis", "catapult"])
@pytest.mark.parametrize(
    ("options", "width", "integer"),
    [
        (("--data-width", "24", "--fraction", "10"), 24, 14),
        (("--data-width", "12", "--fraction", "4", "--pipeline", "1"), 12, 8),
        (("--adaptive-precision", "--hp-width", "24", "--hp-frac", "12"), 24, 12),
        (("--adaptive-precision", "--hp-precision", "Q20.12"), 32, 20),
        (("--adaptive-precision", "--lp-precision", "Q4.4", "--hp-precision", "BFP16E3X32"), 16, 1),
    ],
)
def test_hls_uses_the_rtl_interface_word(
    tmp_path: Path, tool: str, options: tuple[str, ...], width: int, integer: int
) -> None:
    """Compare the generated HLS type to the RTL input and its signed test stimulus."""
    assert (
        run_cli(
            "compile",
            "dv/dt = I",
            "--module-name",
            "cell_step",
            "--dt",
            "0.25",
            "--emit-hls",
            "--hls-tool",
            tool,
            "--hls-threshold",
            "0.5",
            "--testbench-current",
            "0.5",
            *options,
            "-o",
            str(tmp_path),
        )
        == 0
    )
    hls = (tmp_path / "cell_step.hls.cpp").read_text()
    rtl = (tmp_path / "cell_step.v").read_text()
    bench = (tmp_path / "tb_cell_step.v").read_text()
    assert f"typedef ap_fixed<{width},{integer}> fp_t;" in hls
    assert f"{tool.upper()} HLS export" in hls
    assert f"[{width - 1}:0] I_t" in rtl
    assert f"Q{integer}.{width - integer}" in bench


@pytest.mark.parametrize(
    ("model", "options", "reason"),
    [
        ("dv/dt = I", ("--method", "map"), "euler"),
        ("dv/dt = I", ("--hls-threshold", "nan"), "threshold"),
        ("dv/dt = I", ("--hls-threshold", "-129"), "threshold"),
        ("dv/dt = I", ("--hls-threshold", "128"), "threshold"),
        ("dv/dt = I", ("--hls-threshold", "127.999"), "threshold"),
        ("dv/dt = I", ("--data-width", "64", "--fraction", "63", "--dt", "0.5"), "threshold"),
        ("dv/dt = rand()", (), "rand"),
    ],
)
def test_hls_refusal_preserves_existing_outputs(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    model: str,
    options: tuple[str, ...],
    reason: str,
) -> None:
    """A failed companion export must leave a previous RTL build intact."""
    rtl = tmp_path / "cell_step.v"
    rtl.write_text("previous build")
    assert (
        run_cli(
            "compile",
            model,
            "--module-name",
            "cell_step",
            "--emit-hls",
            "--testbench-current",
            "0.5",
            *options,
            "-o",
            str(tmp_path),
        )
        == 1
    )
    diagnostic = capsys.readouterr().out
    assert "Error: --emit-hls" in diagnostic and reason in diagnostic
    assert list(tmp_path.iterdir()) == [rtl]
    assert rtl.read_text() == "previous build"


@pytest.mark.parametrize("threshold", ["-128", "127.99609375"])
def test_hls_threshold_accepts_signed_endpoints(tmp_path: Path, threshold: str) -> None:
    """Accept both exact ends of Q8.8 when no testbench is requested."""
    assert (
        run_cli(
            "compile",
            "dv/dt = I",
            "--emit-hls",
            "--hls-threshold",
            threshold,
            "--module-name",
            "endpoint",
            "-o",
            str(tmp_path),
        )
        == 0
    )
    text = (tmp_path / "endpoint.hls.cpp").read_text()
    assert f"V_THRESH = fp_t({float(threshold)});" in text
    assert not (tmp_path / "tb_endpoint.v").exists()


@pytest.mark.parametrize(
    ("expression", "options", "format_label", "quantity"),
    [
        ("140", (), "Q8.8", "140.0 becomes -116.0"),
        ("I", ("--fraction", "-1"), "equation format", "fraction"),
        ("I", ("--data-width", "0"), "equation format", "data width"),
        ("-129", ("--pipeline", "1"), "Q8.8", "-129.0 becomes 127.0"),
        ("I", ("--init", "v=128"), "Q8.8", "initial state v"),
        ("gain * I", ("--params", "gain=0.0001"), "Q8.8", "parameter gain"),
        ("I", ("--threshold", "v > 200"), "Q8.8", "200.0"),
        ("I", ("--threshold", "v > 1", "--reset", "v=-140"), "Q8.8", "-140.0"),
        ("I", ("--threshold", "v > 1", "--spike-value", "150"), "Q8.8", "150.0"),
        ("I", ("--method", "rk4", "--dt", "0.01"), "Q8.8", "dt/6"),
        ("I / 1024", (), "Q8.8", "literal divisor"),
        ("I / (1 - 0.999)", (), "Q8.8", "divisor"),
        ("10", ("--adaptive-precision", "--lp-precision", "Q4.4"), "LP Q4.4", "10.0"),
        (
            "1",
            (
                "--adaptive-precision",
                "--lp-precision",
                "Q4.4",
                "--hp-precision",
                "BFP16E3X32",
                "--method",
                "map",
            ),
            "HP Q1.15",
            "1.0",
        ),
        ("1", ("--data-width", "64", "--fraction", "63", "--method", "map"), "Q1.63", "1.0"),
    ],
)
def test_cli_refuses_unrepresentable_equations(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    expression: str,
    options: tuple[str, ...],
    format_label: str,
    quantity: str,
) -> None:
    """Diagnose the actual encoded word before any requested file can be replaced."""
    previous = tmp_path / "trial.v"
    previous.write_text("existing RTL")
    assert (
        run_cli(
            "compile",
            f"dv/dt = {expression}",
            "--module-name",
            "trial",
            *options,
            "--testbench-current",
            "0.5",
            "--emit-hls",
            "-o",
            str(tmp_path),
        )
        == 1
    )
    diagnostic = capsys.readouterr().out
    assert format_label in diagnostic and quantity in diagnostic
    assert len(diagnostic.splitlines()) == 1
    if expression == "140":
        assert "Q9.0 (9 bits)" in diagnostic
    if expression == "I / (1 - 0.999)":
        assert "Smallest signed format" not in diagnostic
    assert list(tmp_path.iterdir()) == [previous]
    assert previous.read_text() == "existing RTL"


@pytest.mark.parametrize(
    ("expression", "options"),
    [
        ("-128", ()),
        ("127.99609375", ()),
        ("140", ("--data-width", "32", "--fraction", "16")),
        ("I + 0.0001", ()),
        ("I / 256", ()),
        ("I", ("--method", "map", "--data-width", "16", "--fraction", "15")),
    ],
)
def test_cli_accepts_representable_equations(
    tmp_path: Path, expression: str, options: tuple[str, ...]
) -> None:
    """Allow signed limits, wider words, rounded guards, reciprocals and maps without dt."""
    assert run_cli("compile", f"dv/dt = {expression}", *options, "-o", str(tmp_path)) == 0
    assert (tmp_path / "sc_equation_neuron.v").is_file()


@pytest.mark.parametrize("lowering", ["lut-v1", "v2"])
def test_compile_says_how_far_the_functions_of_the_circuit_are_off(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], lowering: str
) -> None:
    """The error of each call is told, and advice comes only with the coarse tables.

    Parameters
    ----------
    tmp_path : Path
        Directory of the output.
    capsys : pytest.CaptureFixture[str]
        What the command prints.
    lowering : str
        How the functions are built.
    """
    model = "dv/dt = exp(-v) - v / 10 + I"
    assert run_cli("compile", model, "--function-lowering", lowering, "-o", str(tmp_path)) == 0

    told = capsys.readouterr().out
    (call,) = function_call_contracts(from_equations(model), 16, 8, function_lowering=lowering)
    assert call.accuracy is not None
    error, (place,) = call.accuracy.max_error, call.accuracy.worst_inputs
    assert error is not None
    found = f"largest error {error:.3g} ({error * 256:.3g} LSB) at {place:.6g}\n"
    assert call.accuracy.exhaustive
    assert f"  equation v: exp(-v): {found}" in told
    assert (error > 2.0**-8) is (lowering == "lut-v1")
    assert ("--function-lowering v2" in told) is (lowering == "lut-v1")


def test_compile_tells_the_error_of_both_datapaths(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The narrow and the wide datapath have tables of their own.

    Parameters
    ----------
    tmp_path : Path
        Directory of the output.
    capsys : pytest.CaptureFixture[str]
        What the command prints.
    """
    narrow = ("--lp-precision", "Q4.4", "--hp-precision", "Q8.8")
    options = ("--adaptive-precision", *narrow, "-o", str(tmp_path))
    assert run_cli("compile", "dv/dt = tanh(v) - v / 2 + I", *options) == 0

    told = capsys.readouterr().out
    assert "  LP equation v: tanh(v): largest error " in told
    assert "  HP equation v: tanh(v): largest error " in told


def test_compile_names_each_place_of_a_function_and_how_much_was_tried(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """One call in two equations gives two lines, and a sample is not called complete.

    Parameters
    ----------
    tmp_path : Path
        Directory of the output.
    capsys : pytest.CaptureFixture[str]
        What the command prints.
    """
    model = "dv/dt = sin(w) - v; dw/dt = sin(w) - w + I"
    wide = ("--data-width", "32", "--fraction", "16")
    assert run_cli("compile", model, *wide, "-o", str(tmp_path)) == 0

    told = capsys.readouterr().out.splitlines()
    for equation in ("v", "w"):
        (line,) = [one for one in told if one.startswith(f"  equation {equation}: sin(w): ")]
        tried, _, possible = (
            line.rpartition(", ")[2].removesuffix(" values tried").partition(" of ")
        )
        assert 0 < int(tried) < int(possible) == 2**32


def test_compile_names_a_function_that_never_has_a_value(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The logarithm of a negative number has no exact value to compare with.

    Parameters
    ----------
    tmp_path : Path
        Directory of the output.
    capsys : pytest.CaptureFixture[str]
        What the command prints.
    """
    assert run_cli("compile", "dv/dt = log(0 - 2) + I", "-o", str(tmp_path)) == 0
    told = capsys.readouterr().out
    assert "  equation v: log(0 - 2): error unknown, its argument is never where the" in told
    assert "Fixed tables" not in told


def test_compile_of_a_model_without_functions_tells_no_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A leaky integrator has no table to speak of.

    Parameters
    ----------
    tmp_path : Path
        Directory of the output.
    capsys : pytest.CaptureFixture[str]
        What the command prints.
    """
    assert run_cli("compile", "dv/dt = -v / 10 + I", "-o", str(tmp_path)) == 0
    told = capsys.readouterr().out
    assert "largest error" not in told and "Fixed tables" not in told
