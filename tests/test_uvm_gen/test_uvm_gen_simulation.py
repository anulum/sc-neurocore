# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests that compile and run a generated UVM bench

"""Let the generated Makefile compile a bench with Verilator and run its tests.

The module under test prints the words that it receives. One bit of its output is wrong whenever
all bits of its first input are 1. ``UVM_HOME`` names the folder of the UVM library; Verilator 5.054
runs the library 2020.3.1 of Accellera, which 5.020 does not.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from itertools import groupby
from pathlib import Path

import pytest

from sc_neurocore.uvm_gen import RTLModule, ScoreboardConfig, StimulusConfig, UVMGenerator
from tools.host_limits import time_limit

pytestmark = pytest.mark.skipif(
    shutil.which("verilator") is None or "UVM_HOME" not in os.environ,
    reason="Verilator and the folder UVM_HOME are required",
)

GATES = """`timescale 1ns/1ps
module gates(input wire clk, input wire rst, input wire [7:0] a, input wire [7:0] b,
             output wire [7:0] y);
    always @(posedge clk) if (!rst) $display("WORD %b %b", a, b);
    assign y = (a & b) ^ {7'd0, &a};
endmodule
"""
STIMULUS = StimulusConfig(
    num_transactions=200,
    bitstream_density_range=(0.25, 0.75),
    max_consecutive_ones=2,
    max_consecutive_zeros=3,
    lfsr_seed_range=(100, 200),
)


@pytest.fixture(scope="module", params=[0, 1], ids=["exact", "one-bit-allowed"])
def bench(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Compile the bench with this tolerance and return its folder."""
    folder = tmp_path_factory.mktemp("bench")
    (folder / "gates.v").write_text(GATES, encoding="utf-8")
    bundle = folder / f"allows-{request.param}"
    bundle.mkdir()
    scoreboard = ScoreboardConfig(
        check_golden_comparison=True,
        golden_expressions={"y": "txn.a & txn.b"},
        tolerance_bits=request.param,
    )
    generator = UVMGenerator(stimulus=STIMULUS, scoreboard=scoreboard, simulator="verilator")
    files = generator.generate(RTLModule.from_verilog_source(GATES)).to_dict()
    for name, text in files.items():
        (bundle / name).write_text(text, encoding="utf-8")
    ended = subprocess.run(
        ["make", "compile"], cwd=bundle, capture_output=True, text=True, timeout=time_limit(900)
    )
    assert ended.returncode == 0, ended.stdout[-2000:] + ended.stderr[-2000:]
    return bundle


def _run(bundle: Path, kind: str) -> tuple[str, list[tuple[str, str]]]:
    """Run one test without compiling again; return its output and the words of both inputs."""
    ended = subprocess.run(
        ["make", "sim", f"TEST=gates_{kind}", "-o", "compile"],
        cwd=bundle,
        capture_output=True,
        text=True,
        timeout=time_limit(300),
    )
    assert ended.returncode == 0, ended.stdout[-2000:] + ended.stderr[-2000:]
    assert f"Running test gates_{kind}..." in ended.stdout
    return ended.stdout, re.findall(r"^WORD ([01]{8}) ([01]{8})$", ended.stdout, re.MULTILINE)


def test_random_words_keep_every_limit(bench: Path) -> None:
    """Between the known start and the end each word has 2 to 6 ones and short runs."""
    output, words = _run(bench, "random")
    assert words[0] == ("00000000", "00000000")
    sent = words[1:201]
    assert len(sent) == 200
    assert len(set(sent)) > 150
    for word in (word for pair in sent for word in pair):
        assert 2 <= word.count("1") <= 6
        runs = {
            bit: max(len(list(run)) for key, run in groupby(word) if key == bit) for bit in "01"
        }
        assert runs["1"] <= 2 and runs["0"] <= 3, word
    assert "mismatches=0" in output


def test_the_corner_case_finds_the_fault_that_random_words_cannot_reach(bench: Path) -> None:
    """All ones give one wrong bit: an exact comparison reports it, a tolerance of one does not."""
    output, words = _run(bench, "corner")
    assert words[1:3] == [("0" * 8, "0" * 8), ("1" * 8, "1" * 8)]
    found = "MISMATCH y: got=fe exp=ff" in output
    assert found is (bench.name == "allows-0")


def test_the_words_of_the_shift_register_follow_from_a_start_in_its_range(bench: Path) -> None:
    """One start value between 100 and 200 gives every bit of all 256 words."""
    _, words = _run(bench, "lfsr")
    received = [word[::-1] for pair in words[1:257] for word in pair]
    fitting = []
    for start in range(100, 201):
        state, bits = start, []
        for _ in range(16):
            state = (
                state << 1 | (state >> 15 ^ state >> 13 ^ state >> 12 ^ state >> 10) & 1
            ) & 0xFFFF
            bits.append(str(state & 1))
        if "".join(bits) == received[0] + received[1]:
            fitting.append(state)
    assert len(fitting) == 1
    state = fitting[0]
    for word in received[2:]:
        for bit in word:
            state = (
                state << 1 | (state >> 15 ^ state >> 13 ^ state >> 12 ^ state >> 10) & 1
            ) & 0xFFFF
            assert str(state & 1) == bit
