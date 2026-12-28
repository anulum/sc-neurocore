# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Serial readback validation through the power capture CLI

"""Verify instrument readback against compiled RTL and reject misbound acquisitions."""

from __future__ import annotations

import json
import subprocess
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest

from tests.test_power_capture import _attach_instrument_readback, _capture_setup, _reduce
from tests.test_power_capture import sweep_report as sweep_report
from tools.host_limits import time_limit


def _lanes(packed: str, count: int, width: int) -> list[int]:
    """Decode the recorded frame in lane order from the least significant word."""
    value = int(packed, 16)
    return [(value >> (index * width)) & ((1 << width) - 1) for index in range(count)]


def _serial_trace(
    harness: dict[str, Any], wrapper: dict[str, Any], directory: Path
) -> tuple[list[list[int]], list[list[int]]]:
    """Read the loaded lanes and returned serial words from the emitted Verilog."""
    directory.mkdir()
    output = directory / "sim.vvp"
    design, bench = directory / "wrapper.sv", directory / "bench.sv"
    design.write_text(wrapper["rtl"], encoding="utf-8")
    testbench = wrapper["testbench"]
    readout = "            read = 0;"
    assert testbench.count(readout) == 1
    bench.write_text(
        testbench.replace(
            readout,
            readout + '\n            $display("CAPTURE %h %h", dut.operands, observed);',
        ),
        encoding="utf-8",
    )
    subprocess.run(
        ["iverilog", "-g2012", "-s", "measurement_tb", "-o", output, design, bench],
        check=True,
        capture_output=True,
        text=True,
        timeout=time_limit(15),
    )
    run = subprocess.run(
        ["vvp", "-n", output], check=True, capture_output=True, text=True, timeout=time_limit(15)
    )
    operands, scores = [], []
    for line in run.stdout.splitlines():
        if line.startswith("CAPTURE "):
            _, sent, returned = line.split()
            operands.append(_lanes(sent, harness["operand_count"], harness["operand_word_bits"]))
            scores.append(_lanes(returned, harness["result_count"], harness["result_word_bits"]))
    assert len(operands) == wrapper["verified_transactions"]
    return operands, scores


def test_reduce_power_accepts_bit_true_serial_readback(sweep_report: Path, tmp_path: Path) -> None:
    """Attach observed pin results from the compiled wrapper to the test waveform."""
    setup = _capture_setup(sweep_report, tmp_path)
    _attach_instrument_readback(sweep_report, setup)
    harness = json.loads(sweep_report.read_bytes())["measurement_harness"]
    expected: dict[str, list[dict[str, str | int]]] = {}
    for name, wrapper in (("binary", harness["binary"]), ("stochastic", harness["stochastic"][0])):
        operands, scores = _serial_trace(harness, wrapper, tmp_path / name)
        expected[name] = []
        for capture in setup[name]:
            receipt = capture["readback"]
            receipt.update(operand_words=operands, score_words=scores)
            encoded = json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode()
            expected[name].append(
                {
                    "sha256": sha256(encoded).hexdigest(),
                    "program_image_sha256": receipt["program_image_sha256"],
                    "verified_transactions": 3,
                }
            )
    output = tmp_path / "power.json"
    assert _reduce(sweep_report, setup, output) == 0
    report = json.loads(output.read_bytes())
    assert report["source_kind"] == "instrument"
    for name, rows in expected.items():
        assert [capture["readback"] for capture in report[name]["captures"]] == rows


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("schema", None, "requires a version 1 serial readback"),
        ("operator_note", "same trace", "exactly the seven version 1 fields"),
        ("capture_id", "another-repeat", "does not bind the capture ID"),
        ("rail_sha256", "4" * 64, "does not bind the capture ID"),
        ("rtl_sha256", "5" * 64, "does not bind the capture ID"),
        ("program_image_sha256", 123, "requires a programming image SHA-256"),
        ("program_image_sha256", "F" * 64, "requires a programming image SHA-256"),
        ("program_image_sha256", "3" * 64, "must share the same programming image"),
        ("operand_words", [[128, 256], [256, 256], [0, 256]], "Serial operand words differ"),
        ("score_words", [[1], [2], [3]], "Serial score words differ"),
        ("score_words", [[True], [2], [3]], "unsigned integer words"),
        ("score_words", [[-1], [2], [3]], "unsigned integer words"),
        ("score_words", [0, 2, 3], "unsigned integer words"),
        ("score_words", None, "must be an array of word rows"),
    ],
)
def test_reduce_power_rejects_unbound_readback(
    sweep_report: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    field: str,
    value: object,
    message: str,
) -> None:
    """Refuse a wrong, malformed or reassigned record despite intact rail bytes."""
    setup = _capture_setup(sweep_report, tmp_path)
    _attach_instrument_readback(sweep_report, setup)
    setup["binary"][1]["readback"][field] = value
    output = tmp_path / "power.json"
    assert _reduce(sweep_report, setup, output) == 2
    assert message in capsys.readouterr().out
    assert not output.exists()


def test_reduce_power_refuses_one_image_for_distinct_wrappers(
    sweep_report: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Reject a reused image even when both designs report the correct serial words."""
    setup = _capture_setup(sweep_report, tmp_path)
    _attach_instrument_readback(sweep_report, setup)
    baseline = setup["binary"][0]["readback"]
    for capture in setup["stochastic"]:
        assert capture["rtl_sha256"] != baseline["rtl_sha256"]
        capture["readback"]["program_image_sha256"] = baseline["program_image_sha256"]

    output = tmp_path / "power.json"
    assert _reduce(sweep_report, setup, output) == 2
    assert "programming image cannot identify different RTL" in capsys.readouterr().out
    assert not output.exists()


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("rtl", None, "does not bind the wrapped core"),
        ("rtl", "other RTL", "does not bind the wrapped core"),
        ("rtl_sha256", "7" * 64, "does not bind the wrapped core"),
        ("inputs", [], "must contain operands and scores"),
        ("inputs", [[], [], []], "must contain operands and scores"),
        ("weights", [], "must contain operands and scores"),
        ("weights", [[0, 0]], "Serial operand rows do not match"),
        ("scores", [[0]], "Serial score rows do not match"),
        ("scores", [[0, 0], [0], [0]], "Serial score rows do not match"),
    ],
)
def test_reduce_power_checks_sweep_readback_reference(
    sweep_report: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    field: str,
    value: object,
    message: str,
) -> None:
    """Exercise semantic sweep validation after legitimately rebinding the file hash."""
    setup = _capture_setup(sweep_report, tmp_path)
    _attach_instrument_readback(sweep_report, setup)
    data = json.loads(sweep_report.read_bytes())
    section = "workload" if field in ("weights", "inputs") else "binary_baseline"
    data[section][field] = value
    altered = tmp_path / "altered.json"
    altered.write_text(json.dumps(data), encoding="utf-8")
    setup["sweep_sha256"] = sha256(altered.read_bytes()).hexdigest()
    output = tmp_path / "power.json"
    assert _reduce(altered, setup, output) == 2
    assert message in capsys.readouterr().out
    assert not output.exists()
