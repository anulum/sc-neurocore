# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — CLI arithmetic diagnostics and pre-emission refusals

"""Exercise argument parsing, generated RTL and loss evidence through the real CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sc_neurocore.cli import main
from sc_neurocore.compiler.verilog_compiler import compile_to_verilog
from sc_neurocore.neurons.equation_builder import EquationNeuron

_MODEL = "dv/dt = 0.04 * v ** 2 + 5 * v + 140 - u + I; du/dt = a * (b * v - u)"
_PARAMS = "a=0.02,b=0.2,c=-65,d=8"


def _compile(out: Path, equation: str, *options: str) -> int:
    """Ask the same parser and command dispatcher used by the installed entry point."""
    return main(["compile", equation, "--output", str(out), *options])


def test_default_reset_warning_preserves_rtl(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Report the initial square without a special flag or a changed circuit."""
    options = [
        "--params",
        _PARAMS,
        "--init",
        "v=-65,u=-14",
        "--threshold",
        "v > 30",
        "--reset",
        "v=c;u=u+d",
        "--dt",
        "1",
    ]
    assert _compile(tmp_path, _MODEL, *options, "--fraction", "7") == 0
    output = capsys.readouterr()
    assert "Q9.7" in output.err and "zero drive at reset" in output.err
    assert "v ** 2 (square) changes 4225 to 129" in output.err
    assert "2 more conversions" in output.err
    assert "24-bit word with 7 fractional bits" in output.err
    model = EquationNeuron(
        {"v": "0.04 * v ** 2 + 5 * v + 140 - u + I", "u": "a * (b * v - u)"},
        parameters={"a": 0.02, "b": 0.2, "c": -65, "d": 8},
        state={"v": -65, "u": -14},
        threshold="v > 30",
        reset={"v": "c", "u": "u+d"},
        dt=1.0,
    )
    assert (tmp_path / "sc_equation_neuron.v").read_text() == compile_to_verilog(model, fraction=7)
    assert _compile(tmp_path, _MODEL, *options, "--data-width", "19", "--fraction", "5") == 0
    coarse = capsys.readouterr()
    assert not coarse.err
    assert "0.04 becomes 0.03125 (21.87500% relative error)" in coarse.out


def test_proof_refusal_does_not_replace_a_previous_circuit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A failed range or unknown proof preserves all companions and reports the input."""
    target = tmp_path / "rtl"
    options = ["--method", "map", "--require-arithmetic-fit", "--testbench"]
    equation = "dv/dt = 10 * I"
    assert _compile(target, equation, *options, "--arithmetic-range", "I=-12:12") == 0
    assert "proven_fit" in capsys.readouterr().err
    previous = {path: path.read_bytes() for path in target.iterdir()}
    assert len(previous) >= 2
    assert _compile(target, equation, *options, "--arithmetic-range", "I=-13:12") == 1
    failure = capsys.readouterr()
    assert "Q8.8 arithmetic fit not proved (possible_loss)" in failure.out
    assert "product" in failure.err
    assert _compile(target, "dv/dt = I / v", *options, "--init", "v=1") == 1
    unknown = capsys.readouterr()
    assert "divisor may encode zero" in unknown.err
    assert "arithmetic fit not proved (unknown)" in unknown.out
    assert previous == {path: path.read_bytes() for path in target.iterdir()}


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("I", "NAME=LOW:HIGH"),
        ("I=1:2:3", "NAME=LOW:HIGH"),
        ("I=1:inf", "NAME=LOW:HIGH"),
        ("I=1/0:2", "NAME=LOW:HIGH"),
        ("v=2:1", "ordered finite"),
        ("I=-128:128", "outside"),
        ("k=1:2", "declared parameter"),
        ("v=-1:2", "duplicate"),
    ],
)
def test_invalid_cli_input_boxes_leave_no_directory(
    tmp_path: Path, text: str, reason: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """Invalid declarations are never replaced by looser or silently rounded bounds."""
    target = tmp_path / "invalid"
    extra = ["--arithmetic-range", "v=0:0"] if reason == "duplicate" else []
    status = _compile(
        target,
        "dv/dt = k * I",
        "--params",
        "k=1",
        "--arithmetic-range",
        text,
        *extra,
    )
    assert status == 1 and not target.exists()
    assert reason in capsys.readouterr().out


def test_report_keeps_live_values_and_wire_spans(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Machine reports include the actual legal trial and exact signed product codes."""
    code = _compile(
        tmp_path,
        "dv/dt = gain * I",
        "--method",
        "map",
        "--params",
        "gain=0.2",
        "--param-ports",
        "gain",
        "--arithmetic-range",
        "gain=3:3",
        "--arithmetic-range",
        "I=50:50",
        "--arithmetic-report",
    )
    assert code == 0
    report = json.loads(capsys.readouterr().err)
    assert report["datapath"] == "Q8.8"
    assert report["verdict"] == "witnessed_loss"
    assert report["witness"]["gain"] == "768"
    assert report["param_ports"] == ["gain"]
    assert report["rounding"] == "truncate" and report["overflow"] == "saturate"
    assert report["function_lowering"] == "lut-v1"
    assert report["rounded_operands"] == []
    (product,) = report["witnessed_losses"]
    assert product["operation"] == "product" and product["column"] == 0
    assert product["before"] == ["38400", "38400"]
    assert product["after"] == ["-27136", "-27136"]


def test_last_code_of_a_wide_word_is_readable_without_float_rounding(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The last two displayed integer values differ by one even at the 64-bit rail."""
    status = _compile(
        tmp_path,
        "dv/dt = I + 1",
        "--method",
        "map",
        "--data-width",
        "64",
        "--fraction",
        "0",
        "--arithmetic-range",
        "I=9223372036854775807:9223372036854775807",
    )
    shown = capsys.readouterr()
    assert status == 0
    assert "changes 9223372036854775808 to 9223372036854775807" in shown.err
    assert "No supported wider word" in shown.err


def test_unknown_divisor_preserves_other_diagnostics(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A range that includes a zero divisor has no valid width recommendation."""
    assert (
        _compile(
            tmp_path, "dv/dt = 10 * I + I / v", "--method", "map", "--arithmetic-range", "v=-1:1"
        )
        == 0
    )
    warning = capsys.readouterr().err
    assert "divisor may encode zero" in warning and "10 * I" in warning
    assert "wider word" not in warning


def test_fraction_only_words_keep_default_emission_without_an_invalid_proof(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A legal raw format with no integer bit cannot be a signed QFormat input box."""
    options = ["--method", "map", "--data-width", "8", "--fraction", "8"]
    assert _compile(tmp_path, "dv/dt = I", *options) == 0
    assert not capsys.readouterr().err
    assert _compile(tmp_path, "dv/dt = I", *options, "--require-arithmetic-fit") == 1
    assert "integer" in capsys.readouterr().out


def test_adaptive_report_uses_the_shifted_external_drive(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Telemetry shifts negative words arithmetically before feeding its equation."""
    args = ["--adaptive-precision", "--arithmetic-report", "--method", "map"]
    assert _compile(tmp_path, "dv/dt = I", *args, "--arithmetic-range", "I=-0.0001:300") == 0
    low, high = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    assert low["datapath"] == "LP Q8.8" and low["inputs"]["I"] == ["-1", "32767"]
    assert high["datapath"] == "HP Q16.16" and high["inputs"]["I"] == ["-7", "19660800"]
    assert _compile(tmp_path, "dv/dt = I ** 2", *args) == 0
    low, high = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    assert low["losses"][0]["required_bits"] == 24
    assert high["losses"][0]["required_bits"] == 48


def test_pipeline_request_without_a_product_can_still_prove_fit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Use actual circuit timing when a stage request found no product to register."""
    options = [
        "--method",
        "map",
        "--pipeline",
        "1",
        "--arithmetic-range",
        "I=1:1",
        "--require-arithmetic-fit",
        "--arithmetic-report",
        "--testbench",
    ]
    assert _compile(tmp_path, "dv/dt = I + 2", *options) == 0
    report = json.loads(capsys.readouterr().err)
    assert report["verdict"] == "proven_fit"
    assert report["next_state"]["v"] == ["768", "768"]
    rtl = (tmp_path / "sc_equation_neuron.v").read_text()
    assert rtl == compile_to_verilog(
        EquationNeuron({"v": "I + 2"}, dt=1.0, method="map"), pipeline_stages=1
    )


def test_delayed_products_require_history_before_strict_admission(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Never report a proof when a requested pipeline could use an older drive."""
    target = tmp_path / "delayed"
    assert (
        _compile(
            target,
            "dv/dt = I * 2",
            "--method",
            "map",
            "--pipeline",
            "1",
            "--arithmetic-range",
            "I=1:1",
            "--require-arithmetic-fit",
        )
        == 1
    )
    assert "pipeline history" in capsys.readouterr().err
    assert not target.exists()
