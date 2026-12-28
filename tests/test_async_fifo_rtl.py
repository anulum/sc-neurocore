# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The asynchronous FIFO keeps every word, at every supported depth

"""Run the FIFO between two clocks and prove it for any two, with faulty versions as controls."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess

import pytest

from tools.host_limits import time_limit

HDL = Path(__file__).resolve().parents[1] / "hdl"
PRIMITIVES = HDL / "sc_cdc_primitives.v"

needs_icarus = pytest.mark.skipif(not shutil.which("iverilog"), reason="Icarus is not installed")
needs_solver = pytest.mark.skipif(
    not (shutil.which("sby") and shutil.which("yices-smt2")),
    reason="SymbiYosys or Yices is not installed",
)

BENCH = """\
`timescale 1ps/1ps
module bench;
    // Half periods of the two clocks, and how much later the read clock starts
    parameter EXPONENT = 3, WRITE = 4000, READ = 6000, LATER = 0;
    localparam WIDTH = 12, DEPTH = 1 << EXPONENT, WORDS = 40 * DEPTH;
    reg wr_clk = 0, rd_clk = 0, rst = 0, wr_en = 0, rd_en = 0;
    reg [WIDTH-1:0] wr_data = 0;
    wire [WIDTH-1:0] rd_data;
    wire full, empty;
    integer sent = 0, got = 0, stalls = 0, waits = 0, round;

    sc_async_fifo #(.DATA_WIDTH(WIDTH), .DEPTH_LOG2(EXPONENT)) dut (
        .wr_clk(wr_clk), .wr_rst(rst), .wr_data(wr_data), .wr_en(wr_en), .wr_full(full),
        .rd_clk(rd_clk), .rd_rst(rst), .rd_data(rd_data), .rd_en(rd_en), .rd_empty(empty)
    );
    function [WIDTH-1:0] word(input integer number);
        word = number * 1237 + 91;
    endfunction
    always #(WRITE) wr_clk = ~wr_clk;
    initial begin
        #(READ + LATER) rd_clk = 1;
        forever #(READ) rd_clk = ~rd_clk;
    end
    always @(posedge wr_clk) if (!rst && wr_en) begin
        if (full === 1'b0) begin
            if (sent - got >= DEPTH) $fatal(1, "word %0d finds no room", sent);
            sent = sent + 1;
        end else if (full === 1'b1) stalls = stalls + 1;
        else $fatal(1, "full is unknown");
    end
    always @(posedge rd_clk) if (!rst && rd_en) begin
        if (empty === 1'b0) begin
            if (got >= sent) $fatal(1, "word %0d was not written yet", got);
            if (rd_data !== word(got)) $fatal(1, "word %0d reads %h", got, rd_data);
            got = got + 1;
        end else if (empty === 1'b1) waits = waits + 1;
        else $fatal(1, "empty is unknown");
    end
    always @(negedge wr_clk) wr_data = word(sent);
    task fill;
        begin
            repeat (DEPTH + 3) begin @(negedge wr_clk); wr_en = 1; end
            @(negedge wr_clk) wr_en = 0;
            if (sent - got != DEPTH || full !== 1'b1)
                $fatal(1, "full is %b with %0d of %0d words", full, sent - got, DEPTH);
        end
    endtask
    task drain;
        begin
            repeat (DEPTH + 6) begin @(negedge rd_clk); rd_en = 1; end
            @(negedge rd_clk) rd_en = 0;
            if (sent != got || empty !== 1'b1) $fatal(1, "%0d words stay", sent - got);
            repeat (4) @(negedge wr_clk);
            if (full !== 1'b0) $fatal(1, "the empty FIFO stays full");
        end
    endtask
    initial begin
        for (round = 0; round < 2; round = round + 1) begin
            #1 rst = 1; sent = 0; got = 0;
            repeat (3) @(negedge wr_clk);
            repeat (3) @(negedge rd_clk);
            rst = 0;
            fill;
            drain;
            fork
                while (sent < WORDS) @(negedge wr_clk) wr_en = sent < WORDS && $urandom_range(3) > 0;
                while (got < WORDS) @(negedge rd_clk) rd_en = $urandom_range(3) > 0;
            join
            wr_en = 0; rd_en = 0;
            fill;
            drain;
        end
        if (stalls < 4 || waits < 4) $fatal(1, "%0d stalls, %0d waits", stalls, waits);
        $display("PASS");
        $finish(0);
    end
    initial #(400 * WORDS * (WRITE + READ)) $fatal(1, "the FIFO stands still at word %0d", got);
endmodule
"""


def _run(folder: Path, source: Path, **values: int) -> subprocess.CompletedProcess[str]:
    """Compile the bench with one source of the FIFO, and run it."""
    (folder / "bench.sv").write_text(BENCH, encoding="utf-8")
    parameters = [f"-Pbench.{name.upper()}={value}" for name, value in values.items()]
    subprocess.run(
        ["iverilog", "-g2012", *parameters, "-s", "bench", "-o", "sim", str(source), "bench.sv"],
        cwd=folder,
        check=True,
        timeout=time_limit(60),
    )
    return subprocess.run(
        ["vvp", "-n", "sim"], cwd=folder, capture_output=True, text=True, timeout=time_limit(120)
    )


@needs_icarus
@pytest.mark.parametrize("exponent", [1, 2, 3, 4, 5])
@pytest.mark.parametrize(
    ("write", "read"), [(4000, 1250), (4000, 6000), (5000, 5000)], ids=["slow", "fast", "equal"]
)
@pytest.mark.parametrize("later", [-1, 0, 1])
def test_every_word_arrives_once_and_in_order(
    tmp_path: Path, exponent: int, write: int, read: int, later: int
) -> None:
    """Edges of the two clocks meet; the read clock samples just before, with or just after."""
    done = _run(tmp_path, PRIMITIVES, exponent=exponent, write=write, read=read, later=later)
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout.splitlines()[-1] == "PASS"


@needs_icarus
@pytest.mark.parametrize(
    ("right", "wrong", "sentence"),
    [
        ("FULL_MASK = 3 <<", "FULL_MASK = 2 <<", "word 4 finds no room"),
        (".enable(wr_en && !wr_full)", ".enable(wr_en)", "word 4 finds no room"),
        (".enable(rd_en && !rd_empty)", ".enable(rd_en)", "word"),
        ("if (wr_en && !wr_full)\n", "if (wr_en)\n", "word 0 reads"),
        ("(rd_ptr_gray == wr_ptr_gray_rd[1])", "(1'b0)", "word 4 was not written yet"),
    ],
    ids=["mask", "counts when full", "counts when empty", "writes when full", "never empty"],
)
def test_the_bench_finds_a_wrong_fifo(
    tmp_path: Path, right: str, wrong: str, sentence: str
) -> None:
    """Each condition that guards a word is needed."""
    text = PRIMITIVES.read_text(encoding="utf-8")
    assert text.count(right) == 1
    source = tmp_path / "wrong.v"
    source.write_text(text.replace(right, wrong), encoding="utf-8")
    done = _run(tmp_path, source, exponent=2)
    assert done.returncode == 1, done.stdout + done.stderr
    assert sentence in done.stdout + done.stderr


TOOLS = {
    "iverilog": ["iverilog", "-g2012", "-s", "outer", "-tnull", str(PRIMITIVES), "outer.sv"],
    "verilator": ["verilator", "--lint-only", "--top-module", "outer", str(PRIMITIVES), "outer.sv"],
    "yosys": [
        "yosys",
        "-q",
        "-p",
        f"read_verilog -sv {PRIMITIVES} outer.sv; hierarchy -check -top outer",
    ],
}


@pytest.mark.parametrize(
    "tool",
    [
        pytest.param(
            tool,
            marks=pytest.mark.skipif(not shutil.which(tool), reason=f"{tool} is not installed"),
        )
        for tool in TOOLS
    ],
)
@pytest.mark.parametrize("exponent", [-2, -1, 0, 1])
def test_a_depth_below_two_words_is_refused_by_name(
    tmp_path: Path, tool: str, exponent: int
) -> None:
    """The message of the tool says which value is wrong."""
    (tmp_path / "outer.sv").write_text(
        f"module outer; sc_async_fifo #(.DEPTH_LOG2({exponent})) dut (); endmodule\n",
        encoding="utf-8",
    )
    done = subprocess.run(
        TOOLS[tool], cwd=tmp_path, capture_output=True, text=True, timeout=time_limit(120)
    )
    refusal = "sc_async_fifo_requires_DEPTH_LOG2_at_least_one"
    assert (refusal in done.stdout + done.stderr) == (exponent < 1)
    if exponent < 1:
        assert done.returncode != 0


def _prove(folder: Path, task: str, right: str = "", wrong: str = "") -> tuple[int, str]:
    """Run one task of the proof job, on the FIFO or on a changed copy."""
    formal = folder / "formal"
    formal.mkdir()
    for name in ("async_fifo.sby", "async_fifo_formal.sv"):
        shutil.copy(HDL / "formal" / name, formal)
    text = PRIMITIVES.read_text(encoding="utf-8")
    if right:
        assert text.count(right) == 1
        text = text.replace(right, wrong)
    (folder / PRIMITIVES.name).write_text(text, encoding="utf-8")
    done = subprocess.run(
        ["sby", "-f", "async_fifo.sby", task],
        cwd=formal,
        capture_output=True,
        text=True,
        timeout=time_limit(240),
    )
    return done.returncode, done.stdout + done.stderr


@needs_solver
@pytest.mark.parametrize("task", ["two", "four", "sync_two", "sync_four"])
def test_no_order_of_clock_edges_loses_a_word(tmp_path: Path, task: str) -> None:
    """The solver moves both clocks as it likes, for runs of every length."""
    returned, log = _prove(tmp_path, task)
    assert returned == 0, log
    assert "successful proof by k-induction" in log


@needs_solver
@pytest.mark.parametrize(
    ("right", "wrong", "broken"),
    [
        ("FULL_MASK = 3 <<", "FULL_MASK = 2 <<", "room_unless_full"),
        ("gray   <= binary_next ^ (binary_next >> 1)", "gray   <= binary ^ (binary >> 1)",
         "codes_follow_counts"),
        ("if (wr_en && !wr_full)\n", "if (wr_en)\n", "word_is_kept"),
        ("(rd_ptr_gray == wr_ptr_gray_rd[1])", "(1'b0)", "word_unless_empty"),
    ],
    ids=["mask", "late code", "writes when full", "never empty"],
)  # fmt: skip
def test_the_proof_fails_for_a_wrong_fifo(
    tmp_path: Path, right: str, wrong: str, broken: str
) -> None:
    """The solver names the property that no longer holds."""
    returned, log = _prove(tmp_path, "four", right, wrong)
    assert returned != 0
    assert f"Assert failed in async_fifo_formal: {broken}" in log


@needs_solver
def test_release_cannot_skip_the_first_stage(tmp_path: Path) -> None:
    """A reversed shift releases a domain on its first edge after reset."""
    returned, log = _prove(tmp_path, "sync_two", "{sync_ff[0], data_in}", "{data_in, sync_ff[1]}")
    assert returned != 0
    assert any(
        f"Assert failed in async_fifo_formal: {side}_release_order" in log
        for side in ("write", "read")
    ), log
