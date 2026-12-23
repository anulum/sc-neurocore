# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — the AER router's output under every short stall of its receiver

"""The AER router hands every fan-out word over exactly once, however its receiver stalls.

The benches run ``hdl/sc_aer_router.v`` in Icarus Verilog. Three sources send one event each, every
event fans out to three targets, and the receiver refuses words in every pattern over eight clocks.
Each word carries its source, its place in the fan-out and its priority, so a lost word that a
repeated one replaces is seen although the count is right.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import re
import shutil
import subprocess

import pytest

HDL = Path(__file__).resolve().parents[1] / "hdl"
SOURCES, FANOUT = 3, 3
STALL_PATTERNS = 256
PRIORITIES = ((0, 0, 0), (3, 3, 3), (2, 1, 0), (0, 3, 1), (3, 0, 0))

BENCH = r"""
`timescale 1ns/1ps
module bench;
    parameter ENABLED = 1;
    parameter DEPTH = 4;
    parameter LIMIT = 1000;
    reg clk = 0, rst_n = 0, in_valid = 0, out_ready = 1;
    reg [1:0] in_source = 0, in_priority = 0;
    reg [2:0] fanout_count [0:3];
    reg [3:0] target_id [0:3][0:7];
    reg signed [7:0] target_weight [0:3][0:7];
    wire in_ready, out_valid, busy, full, dropped, late;
    wire [3:0] out_target;
    wire signed [7:0] out_weight;
    wire [7:0] out_time;
    wire [1:0] out_priority;
    always #5 clk = ~clk;

    sc_aer_router #(
        .N_SRC(4), .N_TGT(16), .MAX_FANOUT(8), .DATA_WIDTH(8), .TIMESTAMP_WIDTH(8),
        .PRIO_WIDTH(2), .PRIORITY_ENABLED(ENABLED), .QUEUE_DEPTH(DEPTH), .MAX_LATENCY_CYCLES(LIMIT)
    ) router (
        .clk(clk), .rst_n(rst_n), .in_event_valid(in_valid), .in_event_ready(in_ready),
        .in_neuron_id(in_source), .in_timestamp({6'd21, in_source}), .in_priority(in_priority),
        .fanout_count(fanout_count), .target_id(target_id), .target_weight(target_weight),
        .out_event_valid(out_valid), .out_event_ready(out_ready), .out_target_id(out_target),
        .out_weight(out_weight), .out_timestamp(out_time), .out_priority(out_priority), .busy(busy),
        .queue_full(full), .dropped_event(dropped), .critical_deadline_violation(late)
    );

    // What the receiver sees at each rising edge, before the registers move on.
    reg held = 0;
    reg [21:0] word;
    wire [21:0] shown = {out_target, out_weight, out_time, out_priority};
    always @(posedge clk) begin
        if (held && (!out_valid || shown !== word)) $display("CHANGED while it was held");
        if (out_valid && !busy) $display("IDLE with a word on the output");
        if (out_valid && out_ready)
            $display("TAKEN %0d %0d %0d %0d", out_target, out_weight, out_time[1:0], out_priority);
        held <= rst_n && out_valid && !out_ready;
        word <= shown;
    end

    integer s, k;
    task start;
        begin
            @(negedge clk);
            rst_n = 0; in_valid = 0; out_ready = 1; held = 0;
            for (s = 0; s < 4; s = s + 1) begin
                fanout_count[s] = 3;
                for (k = 0; k < 8; k = k + 1) begin
                    target_id[s][k] = s * 4 + k;
                    target_weight[s][k] = s * 16 + k - 40;
                end
            end
            @(negedge clk);
            rst_n = 1;
        end
    endtask

    // Offers one event and returns after the edge that took it.
    task send(input [1:0] source, input [1:0] urgency);
        begin
            in_source = source; in_priority = urgency; in_valid = 1;
            while (!in_ready) @(negedge clk);
            @(negedge clk);
            in_valid = 0;
        end
    endtask
    BODY
endmodule
"""

EVERY_STALL = r"""
    integer stall, edge_number, waited;
    reg [7:0] refused;
    reg running = 0;
    // The receiver refuses on the clocks the pattern names and takes everything afterwards.
    always @(negedge clk) if (running) begin
        out_ready = (edge_number < 2 || edge_number > 9) ? 1'b1 : !refused[edge_number - 2];
        edge_number = edge_number + 1;
    end
    initial begin
        for (stall = 0; stall < 256; stall = stall + 1) begin
            start;
            $display("RUN %0d", stall);
            refused = stall; edge_number = 0; running = 1;
            send(0, P0); send(1, P1); send(2, P2);
            waited = 0;
            while (busy && waited < 200) begin @(negedge clk); waited = waited + 1; end
            running = 0;
            $display("END busy=%0d dropped=%0d late=%0d", busy, dropped, late);
        end
        $finish;
    end
"""


def _simulate(folder: Path, body: str, **parameters: int) -> list[str]:
    """Compile the bench with one body and the given parameters, and return the lines it prints."""
    compiler, runner = shutil.which("iverilog"), shutil.which("vvp")
    if compiler is None or runner is None:
        pytest.skip("Icarus Verilog runs these benches")
    bench, program = folder / "bench.sv", folder / "bench.vvp"
    bench.write_text(BENCH.replace("BODY", body), encoding="utf-8")
    settings = [f"-Pbench.{name}={value}" for name, value in parameters.items()]
    sources = [HDL / "sc_aer_priority_queue.v", HDL / "sc_aer_router.v", bench]
    built = subprocess.run(
        [compiler, "-g2012", "-s", "bench", *settings, "-o", str(program), *map(str, sources)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert built.returncode == 0, built.stderr
    done = subprocess.run([runner, str(program)], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr + done.stdout
    return done.stdout.splitlines()


def _words(source: int, priority: int) -> list[tuple[int, int, int, int]]:
    """Return the fan-out of one source as the bench prints it: target, weight, source, priority."""
    return [(source * 4 + k, source * 16 + k - 40, source, priority) for k in range(FANOUT)]


@pytest.mark.parametrize("priorities", PRIORITIES, ids=lambda p: "-".join(map(str, p)))
@pytest.mark.parametrize("enabled", [0, 1], ids=["direct", "queued"])
def test_every_word_is_taken_once_under_every_short_stall(
    tmp_path: Path, enabled: int, priorities: tuple[int, int, int]
) -> None:
    """No stall pattern loses, repeats or alters a word, and equal priorities keep their order."""
    body = EVERY_STALL
    for source, priority in enumerate(priorities):
        body = body.replace(f"P{source}", f"2'd{priority}")
    lines = _simulate(tmp_path, body, ENABLED=enabled)
    assert not [line for line in lines if line.startswith(("CHANGED", "IDLE"))]

    runs = re.split(r"(?m)^RUN \d+$", "\n".join(lines))[1:]
    assert len(runs) == STALL_PATTERNS
    sent = [word for source in range(SOURCES) for word in _words(source, priorities[source])]
    for pattern, run in enumerate(runs):
        assert "END busy=0 dropped=0 late=0" in run, (pattern, run)
        taken = [tuple(map(int, line.split()[1:])) for line in run.splitlines() if "TAKEN" in line]
        assert sorted(taken) == sorted(sent), pattern
        if not enabled:
            assert taken == sent, pattern
        by_priority: dict[int, list[tuple[int, ...]]] = defaultdict(list)
        for word in taken:
            by_priority[word[3]].append(word)
        for priority, words in by_priority.items():
            assert words == [word for word in sent if word[3] == priority], (pattern, priority)


def test_an_urgent_event_overtakes_what_waits_in_the_queue(tmp_path: Path) -> None:
    """Behind a stalled receiver only the word already on the output goes before an urgent event."""
    lines = _simulate(
        tmp_path,
        r"""
    initial begin
        start;
        out_ready = 0;
        send(1, 3); send(2, 0);
        repeat (12) @(negedge clk);
        out_ready = 1;
        while (busy) @(negedge clk);
        $finish;
    end
""",
        DEPTH=8,
    )
    taken = [tuple(map(int, line.split()[1:])) for line in lines if line.startswith("TAKEN")]
    waiting = _words(1, 3)
    assert taken == [waiting[0], *_words(2, 0), *waiting[1:]]
    assert not [line for line in lines if line.startswith(("CHANGED", "IDLE"))]


@pytest.mark.parametrize(("stalled_clocks", "priority", "late"), [(4, 0, 0), (5, 0, 1), (30, 1, 0)])
def test_a_word_waiting_on_the_output_counts_for_the_deadline(
    tmp_path: Path, stalled_clocks: int, priority: int, late: int
) -> None:
    """One urgent word with an empty queue behind it raises the trap after the limit, and it stays."""
    lines = _simulate(
        tmp_path,
        rf"""
    initial begin
        start;
        fanout_count[0] = 1;
        out_ready = 0;
        send(0, {priority});
        while (!out_valid) @(negedge clk);
        repeat ({stalled_clocks}) @(negedge clk);
        out_ready = 1;
        repeat (6) @(negedge clk);
        $display("END late=%0d busy=%0d", late, busy);
        start;
        $display("RESET late=%0d", late);
        $finish;
    end
""",
        LIMIT=4,
    )
    assert f"END late={late} busy=0" in lines
    assert "RESET late=0" in lines
    assert [line for line in lines if line.startswith("TAKEN")] == [f"TAKEN 0 -40 0 {priority}"]
