# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The generated clock-crossing modules in netlist and simulation

"""Check each way of crossing in the netlist, and run it between clocks of any ratio."""

from __future__ import annotations

from pathlib import Path
import re
import shutil
import subprocess
from typing import Any

import pytest

from sc_neurocore.compiler.intelligence import generate_cdc_synchroniser
from tests.clock_crossing_netlist import Netlist

from tools.host_limits import time_limit

needs_yosys = pytest.mark.skipif(not shutil.which("yosys"), reason="Yosys is not installed")
needs_icarus = pytest.mark.skipif(not shutil.which("iverilog"), reason="Icarus is not installed")

CLOCKS = pytest.mark.parametrize(
    ("write", "read"),
    [(5000, 10000), (10000, 5000), (5000, 5000), (4000, 6300)],
    ids=["slow reader", "fast reader", "equal", "drifting"],
)
LATER = pytest.mark.parametrize("later", [-1, 0, 1])


@needs_yosys
@pytest.mark.parametrize("stages", [2, 4])
@pytest.mark.parametrize(
    ("width", "crossing", "bits"),
    [(1, None, 1), (5, "gray_coded", 5), (1, "handshake", 2), (5, "handshake", 2)],
)
def test_only_a_held_word_crosses_through_logic(
    tmp_path: Path, stages: int, width: int, crossing: Any, bits: int
) -> None:
    """All else goes from one register to the first of a marked pair."""
    source = tmp_path / "sync.v"
    text = generate_cdc_synchroniser("x", width=width, stages=stages, crossing=crossing)
    source.write_text(text, encoding="utf-8")
    crossings, _ = Netlist(tmp_path, [source], "cdc_sync_x").crossings()
    held = [found for found in crossings if any("held" in name for name in found.sources)]
    assert len(held) == (width if crossing == "handshake" else 0)
    paired = [found for found in crossings if found not in held]
    assert len(paired) == bits
    assert all(found.direct and found.followed and found.marked for found in paired)


@needs_yosys
@pytest.mark.parametrize(
    ("crossing", "pairs"),
    [
        (None, {"sync_0[0]", "x_out[0]"}),
        ("handshake", {"request_0[0]", "request_1[0]", "answer_0[0]", "answer_1[0]"}),
    ],
)
def test_every_register_leaves_its_reset_with_its_own_clock(
    tmp_path: Path, crossing: Any, pairs: set[str]
) -> None:
    """Two marked registers in each clock end the reset; no other register sees the port."""
    source = tmp_path / "sync.v"
    source.write_text(generate_cdc_synchroniser("x", crossing=crossing), encoding="utf-8")
    netlist = Netlist(tmp_path, [source], "cdc_sync_x")
    name = netlist.names
    # A register that drives a second name appears under it: src_rst is src_reset[1].
    chain = {"src_reset[0]", "src_rst[0]", "dst_reset[0]", "dst_rst[0]"}
    assert {name[bit] for bit, reset in netlist.resets.items() if name[reset] == "rst[0]"} == chain
    for bit, (clock, _) in netlist.registers.items():
        if name[bit] not in chain:
            reset = netlist.resets[bit]
            assert netlist.registers[reset][0] == clock
            assert name[netlist.registers[reset][1]] in chain
    assert {name[bit] for bit in netlist.marked} == chain | pairs


HEAD = """\
`timescale 1ps/1ps
module bench;
    parameter WRITE = 5000, READ = 5000, LATER = 0;
    localparam WIDTH = {width};
    reg clk_src = 0, clk_dst = 0, rst = 0;
    reg [WIDTH-1:0] x_in = 0;
    wire [WIDTH-1:0] x_out;
    always #(WRITE) clk_src = ~clk_src;
    initial begin
        #(READ + LATER) clk_dst = 1;
        forever #(READ) clk_dst = ~clk_dst;
    end
"""

HANDSHAKE = (
    HEAD
    + """\
    reg valid = 1;
    reg [WIDTH-1:0] shown = 0;
    wire ready, arrived;
    integer sent = 0, got = 0, changed = 0, late = 0, round;
    cdc_sync_x dut (
        .clk_src(clk_src), .clk_dst(clk_dst), .rst(rst), .x_in(x_in), .x_out(x_out),
        .x_in_valid(valid), .x_in_ready(ready), .x_out_valid(arrived)
    );
    function [WIDTH-1:0] word(input integer number);
        word = (number * 1237 + 91) >> (number % 3);
    endfunction
    always @(negedge clk_src) begin
        x_in = word(sent);
        valid = round == 0 ? 1 : $urandom_range(2) > 0;
    end
    always @(posedge clk_src) if (valid && ready === 1'b1) sent = sent + 1;
    always @(dut.held) changed = $time;
    always @(posedge clk_dst) if (dut.request_{last} !== dut.answer && !dut.dst_rst)
        if ($time - changed < 2 * ({last}) * READ) $fatal(1, "word %0d is not at rest", got);
    always @(negedge clk_dst) if (arrived === 1'b1) begin
        if (got >= sent) $fatal(1, "word %0d was not sent", got);
        if (x_out !== word(got)) $fatal(1, "word %0d arrives as %h", got, x_out);
        shown = x_out;
        got = got + 1;
    end else if (got > 0 && !dut.dst_rst && x_out !== shown)
        $fatal(1, "word %0d changes after its arrival", got - 1);
    initial begin
        for (round = 0; round < 2; round = round + 1) begin
            #1 rst = 1;
            repeat (3) @(negedge clk_src);
            repeat (3) @(negedge clk_dst);
            sent = 0; got = 0;
            #(WRITE / 3) rst = 0;
            wait (got >= 200);
        end
        $display("PASS");
        $finish(0);
    end
    initial #(80000 * (WRITE + READ)) $fatal(1, "word %0d never arrives", got);
endmodule
"""
)


def _simulate(
    folder: Path, module: str, bench: str, **values: int
) -> subprocess.CompletedProcess[str]:
    """Run a bench around one generated module."""
    (folder / "sync.v").write_text(module, encoding="utf-8")
    (folder / "bench.sv").write_text(bench, encoding="utf-8")
    parameters = [f"-Pbench.{name.upper()}={value}" for name, value in values.items()]
    subprocess.run(
        ["iverilog", "-g2012", *parameters, "-s", "bench", "-o", "sim", "sync.v", "bench.sv"],
        cwd=folder,
        check=True,
        timeout=time_limit(60),
    )
    return subprocess.run(
        ["vvp", "-n", "sim"], cwd=folder, capture_output=True, text=True, timeout=time_limit(120)
    )


def _passes(done: subprocess.CompletedProcess[str]) -> None:
    """Expect that the bench came to its end."""
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout.splitlines()[-1] == "PASS"


@needs_icarus
@CLOCKS
@LATER
@pytest.mark.parametrize(("width", "stages"), [(16, 2), (16, 3), (1, 2)])
def test_a_handshake_brings_every_word_once(
    tmp_path: Path, width: int, stages: int, write: int, read: int, later: int
) -> None:
    """Words offered during the reset wait for its end, and each word rests while it is read."""
    module = generate_cdc_synchroniser("x", width=width, stages=stages, crossing="handshake")
    bench = HANDSHAKE.format(width=width, last=stages - 1)
    _passes(_simulate(tmp_path, module, bench, write=write, read=read, later=later))


@needs_icarus
@pytest.mark.parametrize(
    ("right", "wrong", "sentence"),
    [
        ("x_in_valid && x_in_ready", "x_in_valid", "word"),
        ("= !src_rst && answer_1", "= answer_1", "word 0"),
        ("if (request_1 != answer) taken", "taken", "changes after its arrival"),
        ("arrived <= request_1 != answer", "arrived <= 1'b1", "word 0 arrives as 0000"),
    ],
    ids=["ignores ready", "ready in reset", "takes at any time", "always arrives"],
)
def test_the_bench_finds_a_wrong_handshake(
    tmp_path: Path, right: str, wrong: str, sentence: str
) -> None:
    """Each condition of the handshake is needed."""
    module = generate_cdc_synchroniser("x", width=16, crossing="handshake")
    assert module.count(right) == 1
    done = _simulate(
        tmp_path, module.replace(right, wrong), HANDSHAKE.format(width=16, last=1), read=7000
    )
    assert done.returncode == 1, done.stdout + done.stderr
    assert sentence in done.stdout


GRAY = (
    HEAD
    + """\
    reg [WIDTH-1:0] count = 0, seen = 0, now;
    integer steps = 0, k;
    cdc_sync_x dut (.clk_src(clk_src), .clk_dst(clk_dst), .rst(rst), .x_in(x_in), .x_out(x_out));
    always @(negedge clk_src) if (!rst && $urandom_range(1)) begin
        count = count + 1;
        x_in = count ^ (count >> 1);
    end
    always @(negedge clk_dst) if (!dut.dst_rst) begin
        for (k = 0; k < WIDTH; k = k + 1) now[k] = ^(x_out >> k);
        steps = steps + ((now - seen) & {{WIDTH{{1'b1}}}});
        if (((now - seen) & {{WIDTH{{1'b1}}}}) > 6) $fatal(1, "%0d follows %0d", now, seen);
        seen = now;
    end
    initial begin
        #1 rst = 1;
        #(WRITE + READ) rst = 0;
        wait (steps > 400);
        $display("PASS");
        $finish(0);
    end
    initial #(4000 * (WRITE + READ)) $fatal(1, "only %0d steps", steps);
endmodule
"""
)


@needs_icarus
@CLOCKS
@LATER
def test_a_gray_code_never_steps_back(tmp_path: Path, write: int, read: int, later: int) -> None:
    """The reader may miss counts, but sees none that lies behind or far ahead."""
    module = generate_cdc_synchroniser("x", width=5, crossing="gray_coded")
    bench = GRAY.format(width=5)
    _passes(_simulate(tmp_path, module, bench, write=write, read=read, later=later))


PULSE = (
    HEAD
    + """\
    integer sent = 0, got = 0, k;
    reg last = 0;
    {connection}
    always @(negedge clk_dst) begin
        if ({event_seen}) got = got + 1;
        last = x_out;
    end
    initial begin
        #1 rst = 1;
        #(3 * (WRITE + READ)) rst = 0;
        #(20 * (WRITE + READ));
        for (k = 0; k < 100; k = k + 1) begin
            @(negedge clk_src) x_in = 1;
            @(negedge clk_src) x_in = 0;
            sent = sent + 1;
            repeat (11 + k % 2) @(negedge clk_src);
        end
        #(20 * (WRITE + READ)) $display("%0d of %0d", got, sent);
        $finish(0);
    end
endmodule
"""
)


@needs_icarus
def test_a_short_pulse_needs_the_handshake(tmp_path: Path) -> None:
    """A reader at half the speed misses pulses of one source cycle, as the guide says."""
    ports = ".clk_src(clk_src), .clk_dst(clk_dst), .rst(rst), .x_out(x_out)"
    plain = PULSE.format(
        width=1, connection=f"cdc_sync_x dut ({ports}, .x_in(x_in));", event_seen="x_out && !last"
    )
    done = _simulate(tmp_path, generate_cdc_synchroniser("x"), plain, write=5000, read=10000)
    seen, sent = map(int, done.stdout.split(" of "))
    assert sent == 100
    assert 0 < seen < sent
    safe = PULSE.format(
        width=1,
        connection=f"wire arrived; cdc_sync_x dut ({ports}, .x_in(1'b1), .x_in_valid(x_in), "
        ".x_in_ready(), .x_out_valid(arrived));",
        event_seen="arrived",
    )
    module = generate_cdc_synchroniser("x", crossing="handshake")
    done = _simulate(tmp_path, module, safe, write=5000, read=10000)
    assert done.stdout.strip() == "100 of 100"


@pytest.mark.parametrize(
    ("changed", "reason"),
    [
        ({"width": 16}, "the 16 bits of x can arrive in different cycles.*gray_coded.*handshake"),
        ({"width": 0}, "at least one bit, got width=0"),
        ({"stages": 1}, "at least two registers, got stages=1"),
        ({"crossing": "gray"}, "must be 'gray_coded' or 'handshake', got 'gray'"),
        ({"signal_name": "x y"}, "Invalid signal name"),
        ({"src_clock": "wire"}, "Invalid source clock"),
        ({"dst_clock": "1clk"}, "Invalid destination clock"),
        ({"dst_clock": "clk_src"}, "a name twice: clk_src"),
        ({"src_clock": "x_in", "dst_clock": "sync_1"}, "a name twice: sync_1, x_in"),
        ({"src_clock": "answer_2", "stages": 3, "crossing": "handshake"}, "twice: answer_2"),
    ],
)
def test_an_unsafe_request_is_refused_with_its_reason(changed: dict[str, Any], reason: str) -> None:
    """No default stands in for a word whose way is not stated."""
    with pytest.raises(ValueError, match=reason):
        generate_cdc_synchroniser(**{"signal_name": "x", **changed})


@needs_icarus
def test_the_modules_of_the_deployment_guide_elaborate(tmp_path: Path) -> None:
    """Each example of the guide gives a module of its own, with the ports that the text names."""
    guide = Path(__file__).resolve().parents[1] / "docs/guides/deployment_guide.md"
    section = guide.read_text(encoding="utf-8").split("\n## CDC Synchronisers")[1].split("\n## ")[0]
    (example,) = re.findall(r"^```python\n(.*?)^```$", section, re.M | re.S)
    names: dict[str, Any] = {}
    exec(compile(example, str(guide), "exec"), names)
    modules = {name: names[name] for name in ("enable", "spike", "voltage")}
    (tmp_path / "all.v").write_text("\n".join(modules.values()), encoding="utf-8")
    subprocess.run(
        ["iverilog", "-g2012", "-tnull", "all.v"], cwd=tmp_path, check=True, timeout=time_limit(60)
    )
    for port in re.findall(r"`(v_reg_\w+)`", section):
        assert re.search(rf"^    (?:input |output) wire .*\b{port},?$", modules["voltage"], re.M)
