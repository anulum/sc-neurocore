# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Process verdicts of hand-written simulation benches

"""Check the exit code and the reason reported by the standalone Icarus benches."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from tests.neuron_rtl_support import needs_icarus
from tools.cosim_dense_int8_verilog import python_reference as dense_reference
from tools.host_limits import time_limit

ROOT = Path(__file__).resolve().parents[1]
HDL = ROOT / "hdl"
SAFETY = ROOT / "src/sc_neurocore/hdl_gen/safety"
DENSE = (
    "sc_bitstream_encoder",
    "sc_bitstream_synapse",
    "sc_dotproduct_to_current",
    "sc_lif_neuron",
)
SHD = ("sc_axonal_delay", "sc_dense_int8_sparse", "sc_vmin_lif_neuron", "sc_shd_top")
IDLE = "running === 1'b0 && run_done === 1'b0"

pytestmark = needs_icarus


def _compile(
    directory: Path,
    bench: Path,
    *modules: str,
) -> Path:
    binary = directory / "run.vvp"
    base = SAFETY if bench.suffix == ".sv" else HDL
    result = subprocess.run(
        [
            "iverilog",
            "-g2012",
            "-Wimplicit",
            "-I",
            str(HDL),
            "-s",
            bench.stem,
            "-o",
            str(binary),
            str(bench),
            *(str(base / f"{name}{bench.suffix}") for name in modules),
        ],
        cwd=directory,
        capture_output=True,
        text=True,
        check=True,
        timeout=time_limit(60),
    )
    assert result.stderr == ""
    return binary


def _run(binary: Path, *options: str, fault: str = "") -> str:
    result = subprocess.run(
        ["vvp", "-n", str(binary), *options],
        cwd=binary.parent,
        capture_output=True,
        text=True,
        check=False,
        timeout=time_limit(60),
    )
    output = result.stdout + result.stderr
    if fault:
        assert result.returncode > 0, output
        assert "FATAL:" in output and fault in output, output
    else:
        assert result.returncode == 0, output
        assert "FAIL" not in output and "ERROR" not in output, output
    return output


@pytest.mark.parametrize(
    ("bench", "modules", "summary", "expected", "wrong", "reason"),
    [
        (
            HDL / "tb_sc_dense_layer_core.v",
            ("sc_dense_layer_core", *DENSE),
            "5 passed, 0 failed",
            IDLE,
            "running === 1'b1",
            "not idle after reset",
        ),
        (
            HDL / "tb_sc_dense_matrix_layer.v",
            ("sc_dense_matrix_layer", *DENSE),
            "7 passed, 0 failed",
            IDLE,
            "running === 1'b1",
            "not idle after reset",
        ),
        (
            HDL / "tb_sc_firing_rate_bank.v",
            ("sc_firing_rate_bank",),
            "8 passed, 0 failed",
            "rate_q16[0] == 32'd10",
            "rate_q16[0] == 32'd11",
            "neuron0 rate",
        ),
        (
            HDL / "tb_sc_edt_controller.v",
            ("sc_edt_controller",),
            "All EDT tests complete.",
            "decision_ready !== 1'b0",
            "decision_ready !== 1'b1",
            "while EDT disabled",
        ),
        (
            HDL / "tb_sc_tmr_voter.v",
            ("sc_tmr_voter",),
            "21 passed, 0 failed",
            "voted === 16'hA5A5",
            "voted === 16'hA5A4",
            "All agree test",
        ),
        (
            HDL / "tb_sc_masking_shield.v",
            ("sc_masking_shield",),
            "7 passed, 0 failed",
            "share_b === 16'h5678",
            "share_b === 16'h5679",
            "share_b != mask_rng",
        ),
        (
            SAFETY / "tb_safety_monitor.sv",
            ("safety_monitor",),
            "11 passed, 0 failed",
            '"T3: P1 voltage overflow", 6\'b000001',
            '"T3: P1 voltage overflow", 6\'b000010',
            "wrong flag",
        ),
    ],
    ids=["layer", "matrix", "rates", "early-decision", "voter", "shield", "monitor"],
)
def test_wrong_expectation_fails_the_process(
    tmp_path: Path,
    bench: Path,
    modules: tuple[str, ...],
    summary: str,
    expected: str,
    wrong: str,
    reason: str,
) -> None:
    """Run the actual circuit twice, changing one expectation only in a local bench copy."""
    assert summary in _run(_compile(tmp_path, bench, *modules))
    source = bench.read_text(encoding="utf-8")
    assert source.count(expected) == 1
    changed = tmp_path / bench.name
    changed.write_text(source.replace(expected, wrong), encoding="utf-8")
    output = _run(_compile(tmp_path, changed, *modules), fault=reason)
    assert summary not in output


@pytest.mark.parametrize("directory", ["tb", "hdl"])
def test_lif_stimuli_and_result_file(tmp_path: Path, directory: str) -> None:
    """A complete short trace is valid, but losing a column or a file is fatal."""
    sim = _compile(tmp_path, ROOT / directory / "tb_sc_lif_neuron.v", "sc_lif_neuron")
    source = tmp_path / "stimuli.txt"
    target = tmp_path / "results_verilog.txt"
    _run(sim, fault="stimuli.txt")
    source.touch()
    _run(sim, fault="stimuli.txt")
    source.write_text("0 256 64 0\n0 256 128 0\n0 256 128 0\n", encoding="ascii")
    _run(sim)
    rows = [line.split() for line in target.read_text(encoding="ascii").splitlines()]
    assert rows == [["0", "64"], ["0", "192"], ["1", "0"]]
    # A missing column must not consume the first value of the next line.
    for incomplete in (
        "",
        "0 256 128",
        "0 256 128 0 4",
        "0 256 X 0",
        "text",
        "0 256 64 0" + " " * 260,
    ):
        source.write_text(incomplete + "\n0 256 64 0\n", encoding="ascii")
        _run(sim, fault="stimuli.txt")
    source.write_text("0 256 64 0\n", encoding="ascii")
    target.unlink()
    target.mkdir()
    _run(sim, fault="results_verilog.txt")


@pytest.mark.parametrize(
    ("name", "module", "stimuli"),
    [
        ("tb_sc_axonal_delay", "sc_axonal_delay", "1\n0\n1\n1\n"),
        ("tb_vmin_lif_neuron", "sc_vmin_lif_neuron", "0100\nfe00\n0000\n0180\n"),
    ],
    ids=["delay", "voltage-floor"],
)
def test_sample_range_and_files(tmp_path: Path, name: str, module: str, stimuli: str) -> None:
    """Reject a bad extent, a missing sample, or an unwritable result path."""
    sim = _compile(tmp_path, HDL / f"{name}.v", module)
    for size in ("0", "4097", "x"):
        _run(sim, f"+N={size}", fault="invalid +N")
    if module == "sc_axonal_delay":
        _run(sim, "+N=4", "+READ_OFFSET=31", fault="invalid +READ_OFFSET")
    args = ("+N=4", "+INPUT_FILE=values.hex")
    source = tmp_path / "values.hex"
    _run(sim, *args, fault="values.hex")
    source.write_text(stimuli, encoding="ascii")
    _run(sim, *args, "+OUTPUT_FILE=.", fault="cannot open output")
    output = _run(sim, *args, "+OUTPUT_FILE=values.txt")
    assert "drove 4 samples" in output
    rows = (tmp_path / "values.txt").read_text(encoding="ascii").splitlines()[1:]
    # Q8.8 values from the voltage-floor model in tools/cosim_vmin_lif_verilog.py.
    expected = (
        ["0 1", "1 0", "2 1", "3 1"]
        if module == "sc_axonal_delay"
        else ["0 1 2", "1 0 -500", "2 0 -368", "3 0 109"]
    )
    assert rows == expected
    source.write_text(stimuli.splitlines()[0] + "\n", encoding="ascii")
    _run(sim, *args, fault="values.hex")


def _network_data(directory: Path, full: bool) -> None:
    """Use the weight and delay pattern of hdl/test_shd_axi.sh and its one-bin recording."""
    shapes = [(128, 140), (128, 128), (20, 128)] if full else [(128, 140)]
    for layer, (rows, cols) in enumerate(shapes, start=1):
        weights = directory / (f"weights_layer{layer}.hex" if full else "weights.hex")
        weights.write_text(
            "".join(
                f"{((i * 13 + i // cols * 7) % 17 - 8) & 255:02x}\n" for i in range(rows * cols)
            ),
            encoding="ascii",
        )
        if full and layer < 3:
            (directory / f"delays_layer{layer}.hex").write_text(
                "".join(f"{(271 - (i * 7) % 31) % 256:02x}\n" for i in range(cols)),
                encoding="ascii",
            )
    spikes = sum(1 << i for i in range(140) if (7 * i + 13) % 17 < 11)
    (directory / "spikes.hex").write_text(f"{spikes:035x}\n", encoding="ascii")


@pytest.mark.parametrize("full", [False, True], ids=["dense", "shd"])
def test_dense_inputs_and_outputs(tmp_path: Path, full: bool) -> None:
    """Run the layer or full network and require a failure on each invalid file."""
    _network_data(tmp_path, full)
    names = SHD if full else ("sc_dense_int8_sparse",)
    sim = _compile(tmp_path, HDL / f"tb_{names[-1]}.v", *names)
    size = "+T" if full else "+N"
    arg = f"{size}=1"
    scales = tmp_path / ("scales.txt" if full else "scale.txt")
    _run(sim, f"{size}=0", fault=f"invalid {size}")
    _run(sim, arg, fault=f"cannot open {scales.name}")
    for bad in ("invalid", "x 4096 2048"):
        scales.write_text(bad + "\n", encoding="ascii")
        _run(sim, arg, fault=f"cannot parse {scales.name}")
    scales.write_text("4096 4096 2048\n" if full else "4096\n", encoding="ascii")
    _run(sim, arg)
    output = tmp_path / "outputs.txt"
    rows = [
        list(map(int, line.split())) for line in output.read_text(encoding="ascii").splitlines()[1:]
    ]
    if full:
        reference = (HDL / "fixtures/shd_axi_expected.hex").read_text(encoding="utf-8")
        words = [int(row, 16) for row in reference.splitlines() if row and not row.startswith("//")]
        assert [[index, value & 0xFFFFFFFF] for index, value in rows] == [
            [index, word] for index, word in enumerate(words[20:40])
        ]
    else:
        encoded = bytes.fromhex((tmp_path / "weights.hex").read_text(encoding="ascii"))
        values = [value if value < 128 else value - 256 for value in encoded]
        weights = [values[i : i + 140] for i in range(0, len(values), 140)]
        spikes = int((tmp_path / "spikes.hex").read_text(encoding="ascii"), 16)
        expected = dense_reference(weights, 4096, [(spikes >> bit) & 1 for bit in range(140)])
        assert rows == [[0, *expected]]
    output.unlink()
    # Leave one coefficient unread, including on the first path where the
    # network can turn an unknown intermediate activation into twenty zeros.
    parameter_file = tmp_path / ("weights_layer1.hex" if full else "weights.hex")
    data = parameter_file.read_bytes()
    parameter_file.write_bytes(data[:-3])
    _run(sim, arg, fault=parameter_file.name)
    assert not output.exists()
    parameter_file.write_bytes(data)
    if full:
        delay = tmp_path / "delays_layer2.hex"
        saved = delay.read_bytes()
        delay.unlink()
        _run(sim, arg, fault=delay.name)
        assert not output.exists()
        delay.write_bytes(saved)
    output.mkdir()
    _run(sim, arg, fault="cannot open outputs.txt")
    (tmp_path / "spikes.hex").unlink()
    _run(sim, arg, fault="spikes.hex")
