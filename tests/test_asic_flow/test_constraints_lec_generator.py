# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests that the equivalence script accepts and refuses with Yosys
"""The equivalence script is run by Yosys on pairs of netlists that a flow can leave behind.

The former script failed on every netlist of library cells, and where it did run it accepted
registers that start with opposite values. Each refusal here names the message of the tool,
so that a script that fails for another reason does not count as one that noticed the fault.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from sc_neurocore.asic_flow.asic_flow import DesignParams, LECGenerator, PDKConfig, PDKType

pytestmark = pytest.mark.skipif(shutil.which("yosys") is None, reason="Yosys is required")

ROOT = Path(__file__).resolve().parents[2]
OPEN_POINT = "unproven $equiv cells in 'equiv_status -assert'"
BROKEN_NET = "problems in 'check -assert'"


def _gate(name: str, inputs: str, function: str) -> str:
    """Return one combinational cell of the small library."""
    pins = "".join(f"    pin({pin}) {{ direction : input; }}\n" for pin in inputs.split())
    return (
        f"  cell({name}) {{\n    area : 1;\n{pins}"
        f'    pin(X) {{ direction : output; function : "{function}"; }}\n  }}\n'
    )


def _register(name: str) -> str:
    """Return one register with an active-low reset."""
    return f"""  cell({name}) {{
    area : 4;
    ff(IQ, IQ_N) {{ next_state : "D"; clocked_on : "CLK"; clear : "RESET_B'"; }}
    pin(CLK) {{ direction : input; clock : true; }}
    pin(D) {{ direction : input; }}
    pin(RESET_B) {{ direction : input; }}
    pin(Q) {{ direction : output; function : "IQ"; }}
  }}
"""


LATCH = """  cell(dlxtp_1) {
    area : 3;
    latch(IQ, IQ_N) { data_in : "D"; enable : "GATE"; }
    pin(D) { direction : input; }
    pin(GATE) { direction : input; }
    pin(Q) { direction : output; function : "IQ"; }
  }
"""

LIBRARY = (
    "library(small) {\n"
    + "".join(_gate(f"buf_{size}", "A", "A") for size in (1, 4))
    + "".join(_gate(f"and2_{size}", "A B", "A & B") for size in (1, 2))
    + _gate("or2_1", "A B", "A | B")
    + _gate("and3_1", "A B C", "(A & B) & C")
    + _gate("or3_1", "A B C", "(A | B) | C")
    + _gate("a21o_1", "A1 A2 B1", "(A1 & A2) | B1")
    + "".join(_register(f"dfrtp_{size}") for size in (1, 2))
    + LATCH
    + "  cell(gate_1) { area : 1; pin(CLK) { direction : input; }"
    " pin(GCLK) { direction : output; } }\n}\n"
)

SYNTHESISED = """\
module top(clk, rst_n, a, b, c, q, y);
  input clk, rst_n, a, b, c;
  output q, y;
  wire _0_;
  wire [1:0] next, state;
  and3_1 _2_ (.A(a), .B(b), .C(state[1]), .X(_0_));
  a21o_1 _3_ (.A1(_0_), .A2(c), .B1(state[0]), .X(next[0]));
  and3_1 _7_ (.A(state[0]), .B(c), .C(a), .X(next[1]));
  dfrtp_1 state_reg (.CLK(clk), .D(next[0]), .RESET_B(rst_n), .Q(state[0]));
  dfrtp_1 _5_ (.CLK(clk), .D(next[1]), .RESET_B(rst_n), .Q(state[1]));
  or2_1 _6_ (.A(state[0]), .B(state[1]), .X(y));
  assign q = state[1];
endmodule
"""

# Larger cells, exchanged equal inputs, a clock tree, buffers and a bus written bit by bit.
ROUTED = """\
module top (a, b, c, clk, q, rst_n, y);
  input a, b, c, clk, rst_n;
  output q, y;
  wire _0_, net1, net7, net9, clknet_0_clk, clknet_1_clk;
  wire \\next[0] , \\next[1] , \\state[0] ;
  buf_1 input1 (.A(a), .X(net1));
  and3_1 _2_ (.A(net7), .B(b), .C(net1), .X(_0_));
  a21o_1 _3_ (.A1(c), .A2(_0_), .B1(\\state[0] ), .X(\\next[0] ));
  and3_1 _7_ (.A(net1), .B(c), .C(\\state[0] ), .X(\\next[1] ));
  buf_1 hold1 (.A(\\next[0] ), .X(net9));
  buf_4 clkbuf_0_clk (.A(clk), .X(clknet_0_clk));
  buf_4 clkbuf_1_clk (.A(clknet_0_clk), .X(clknet_1_clk));
  dfrtp_2 state_reg (.D(net9), .Q(\\state[0] ), .RESET_B(rst_n), .CLK(clknet_0_clk));
  dfrtp_1 _5_ (.D(\\next[1] ), .Q(net7), .RESET_B(rst_n), .CLK(clknet_1_clk));
  or2_1 _6_ (.A(net7), .B(\\state[0] ), .X(y));
  buf_4 output7 (.A(net7), .X(q));
endmodule
"""


# Two modules, and the names a router gives to their nets when it joins them.
NESTED = """\
module half(clk, rst_n, d, x);
  input clk, rst_n, d;
  output x;
  wire _0_, held;
  and3_1 _1_ (.A(d), .B(rst_n), .C(held), .X(_0_));
  dfrtp_1 _2_ (.CLK(clk), .D(_0_), .RESET_B(rst_n), .Q(held));
  or2_1 _3_ (.A(held), .B(d), .X(x));
endmodule
module top(clk, rst_n, a, b, y);
  input clk, rst_n, a, b;
  output y;
  wire one, two;
  half first (.clk(clk), .rst_n(rst_n), .d(a), .x(one));
  half second (.clk(clk), .rst_n(rst_n), .d(b), .x(two));
  and2_1 _0_ (.A(one), .B(two), .X(y));
endmodule
"""
JOINED = """\
module top (a, b, clk, rst_n, y);
  input a, b, clk, rst_n;
  output y;
  wire one, two, \\first/_0_ , \\first/held , \\second/_0_ , \\second/held ;
  and3_1 \\first/_1_ (.A(\\first/held ), .B(rst_n), .C(a), .X(\\first/_0_ ));
  dfrtp_1 \\first/_2_ (.D(\\first/_0_ ), .Q(\\first/held ), .RESET_B(rst_n), .CLK(clk));
  or2_1 \\first/_3_ (.A(a), .B(\\first/held ), .X(one));
  and3_1 \\second/_1_ (.A(\\second/held ), .B(rst_n), .C(b), .X(\\second/_0_ ));
  dfrtp_1 \\second/_2_ (.D(\\second/_0_ ), .Q(\\second/held ), .RESET_B(rst_n), .CLK(clk));
  or2_1 \\second/_3_ (.A(\\second/held ), .B(b), .X(two));
  and2_2 _0_ (.A(two), .B(one), .X(y));
endmodule
"""


def _prove(
    folder: Path, golden: str, revised: str, *, library: str | None = None
) -> tuple[int, str]:
    """Run the generated script on two netlists and return its status and its output."""
    pdk = None
    if library is not None:
        (folder / "small.lib").write_text(library, encoding="utf-8")
        path = "small.lib" if library else ""
        pdk = replace(PDKConfig.from_pdk_type(PDKType.CUSTOM), liberty_file=path)
    (folder / "synth_top.v").write_text(golden, encoding="utf-8")
    (folder / "top_final.v").write_text(revised, encoding="utf-8")
    (folder / "lec.ys").write_text(
        LECGenerator.generate(DesignParams(top_module="top"), pdk), encoding="utf-8"
    )
    ended = subprocess.run(
        ["yosys", "-s", "lec.ys"], cwd=folder, capture_output=True, text=True, timeout=120
    )
    return ended.returncode, ended.stdout + ended.stderr


def _changed(text: str, old: str, new: str) -> str:
    """Return ``text`` with one passage replaced, which must be there exactly once."""
    assert text.count(old) == 1, old
    return text.replace(old, new)


def test_what_a_router_changes_keeps_the_function(tmp_path: Path) -> None:
    """Accept sizes, exchanged equal inputs, buffers, a clock tree and renamed nets."""
    status, output = _prove(tmp_path, SYNTHESISED, ROUTED, library=LIBRARY)

    assert status == 0, output[-2000:]
    assert "Equivalence successfully proven!" in output


def test_each_net_of_a_bus_is_a_point_of_comparison(tmp_path: Path) -> None:
    """Compare a bus with the single nets of the router, which keeps every proof small."""
    ports = "module top(a, b, c, y);\n  input a, b, c;\n  output y;\n"
    golden = (
        ports + "  wire [1:0] sum;\n  and3_1 _0_ (.A(a), .B(b), .C(c), .X(sum[0]));\n"
        "  or3_1 _1_ (.A(a), .B(b), .C(c), .X(sum[1]));\n"
        "  and2_1 _2_ (.A(sum[0]), .B(sum[1]), .X(y));\nendmodule\n"
    )
    revised = (
        ports + "  wire \\sum[0] , \\sum[1] ;\n"
        "  and3_1 _0_ (.A(c), .B(b), .C(a), .X(\\sum[0] ));\n"
        "  or3_1 _1_ (.A(c), .B(b), .C(a), .X(\\sum[1] ));\n"
        "  and2_1 _2_ (.A(\\sum[1] ), .B(\\sum[0] ), .X(y));\nendmodule\n"
    )
    status, output = _prove(tmp_path, golden, revised, library=LIBRARY)

    assert status == 0, output[-2000:]
    for net in ("sum[0]", "sum[1]"):
        assert f"Trying to prove $equiv for \\{net}:" in output


def test_a_latch_behind_a_buffer_keeps_its_place(tmp_path: Path) -> None:
    """Accept a buffered input of a latch, and refuse a latch that opens for another net."""
    ports = "module top(d, en, q);\n  input d, en;\n  output q;\n  wire next;\n"
    golden = (
        ports + "  and2_1 _0_ (.A(d), .B(q), .X(next));\n"
        "  dlxtp_1 store (.D(next), .GATE(en), .Q(q));\nendmodule\n"
    )
    revised = (
        ports + "  wire net1;\n  and2_2 _0_ (.A(q), .B(d), .X(next));\n"
        "  buf_1 hold1 (.A(next), .X(net1));\n"
        "  dlxtp_1 store (.D(net1), .GATE(en), .Q(q));\nendmodule\n"
    )
    status, output = _prove(tmp_path, golden, revised, library=LIBRARY)
    assert status == 0, output[-2000:]

    status, output = _prove(
        tmp_path, golden, _changed(revised, ".GATE(en)", ".GATE(d)"), library=LIBRARY
    )

    assert status != 0
    assert OPEN_POINT in output, output[-2000:]


def test_joined_modules_keep_the_names_of_the_router(tmp_path: Path) -> None:
    """Match the nets of joined modules, and refuse one that took the register of the other."""
    options = subprocess.run(
        ["yosys", "-p", "help flatten"], capture_output=True, text=True, timeout=60, check=True
    ).stdout
    if "-separator" not in options:
        pytest.skip("Yosys 0.49 or newer is required to name joined modules as a router does")
    for golden in (NESTED, "(* keep_hierarchy *)\n" + NESTED):
        status, output = _prove(tmp_path, golden, JOINED, library=LIBRARY)
        assert status == 0, output[-2000:]

    crossed = _changed(JOINED, ".A(a), .B(\\first/held )", ".A(a), .B(\\second/held )")
    status, output = _prove(tmp_path, NESTED, crossed, library=LIBRARY)

    assert status != 0
    assert OPEN_POINT in output, output[-2000:]


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        pytest.param("and3_1 _2_", "or3_1 _2_", OPEN_POINT, id="another gate"),
        pytest.param(
            ".A1(c), .A2(_0_), .B1(\\state[0] )",
            ".A1(c), .A2(\\state[0] ), .B1(_0_)",
            OPEN_POINT,
            id="unequal inputs exchanged",
        ),
        pytest.param(".D(net9)", ".D(_0_)", OPEN_POINT, id="register loads another net"),
        pytest.param(
            ".RESET_B(rst_n), .CLK(clknet_1_clk)",
            ".RESET_B(a), .CLK(clknet_1_clk)",
            OPEN_POINT,
            id="register reset by another net",
        ),
        pytest.param(
            ".RESET_B(rst_n), .CLK(clknet_1_clk)",
            ".RESET_B(rst_n), .CLK(net1)",
            OPEN_POINT,
            id="register clocked by another net",
        ),
        pytest.param("  buf_4 output7 (.A(net7), .X(q));\n", "", BROKEN_NET, id="output lost"),
        pytest.param(
            "endmodule",
            "  and2_1 extra (.A(b), .B(c), .X(y));\nendmodule",
            BROKEN_NET,
            id="two gates drive one net",
        ),
        pytest.param(
            "buf_1 input1 (.A(a), .X(net1));",
            "gate_1 input1 (.CLK(a), .GCLK(net1));",
            "is not part of the design",
            id="cell without a function",
        ),
        pytest.param(
            "output q, y;",
            "output [1:0] q;\n  output y;",
            "No matching port",
            id="port of another width",
        ),
    ],
)
def test_a_damaged_netlist_is_refused(tmp_path: Path, old: str, new: str, message: str) -> None:
    """Refuse one fault in the routed netlist, each for its own reason."""
    status, output = _prove(tmp_path, SYNTHESISED, _changed(ROUTED, old, new), library=LIBRARY)

    assert status != 0
    assert message in output, output[-2000:]


def test_library_cells_need_the_library(tmp_path: Path) -> None:
    """Refuse a mapped netlist when no process says what its cells do."""
    for library in (None, ""):
        status, output = _prove(tmp_path, SYNTHESISED, SYNTHESISED, library=library)

        assert status != 0
        assert "is not part of the design" in output, output[-2000:]


def _behaviour(body: str, ports: str = "input clk, input d, output q, output y") -> str:
    """Return a module that needs no library."""
    return f"module top({ports});\n{body}endmodule\n"


def _toggle(start: str) -> str:
    """Return a register that changes with every clock."""
    return _behaviour(
        f"reg s;\n{start}always @(posedge clk) s <= ~s;\nassign q = s;\nassign y = d;\n"
    )


def _limit(count: int) -> str:
    """Return a counter that reports one value, long after its start."""
    return _behaviour(
        "reg [3:0] n = 0;\nalways @(posedge clk) n <= n + 1;\n"
        f"assign q = n == {count};\nassign y = d;\n"
    )


def _memory(value: str) -> str:
    """Return two stored bits, one of them written with every clock."""
    return _behaviour(
        "reg m [0:1];\nreg at;\nalways @(posedge clk) begin\nat <= ~at;\n"
        f"m[at] <= {value};\nend\nassign q = m[~at];\nassign y = d;\n"
    )


_STORE = "reg s;\nalways @(posedge clk) s <= d;\nassign q = s;\n"
_ZERO = "initial s = 0;\n"
_ONE = "initial s = 1;\n"
_LEAF = "module leaf(input a, output x);\nassign x = a;\nendmodule\n"
_BOX = "(* blackbox *) module box(input a, output x);\nendmodule\n"
_CROSS = "wire n, o;\nassign n = ~(d & o);\nassign o = ~(clk & n);\nassign y = n;\n"


@pytest.mark.parametrize(
    ("golden", "revised"),
    [
        pytest.param(_toggle(_ZERO), _toggle(_ZERO), id="equal start"),
        pytest.param(_toggle(""), _toggle(""), id="no start given"),
        pytest.param(
            _LEAF + _behaviour(_STORE + "leaf u(.a(d), .x(y));\n"),
            _behaviour(_STORE + "assign y = d;\n"),
            id="module joined into its parent",
        ),
        pytest.param(
            _behaviour(_STORE + "assign y = s;\n"),
            _behaviour(
                "reg s, t;\nalways @(posedge clk) begin s <= d; t <= d; end\n"
                "assign q = s;\nassign y = t;\n"
            ),
            id="register doubled",
        ),
        pytest.param(
            _behaviour(
                "reg s;\nwire n;\nassign n = ~s;\nalways @(posedge clk) if (d) s <= n;\n"
                "assign q = s;\nassign y = n;\n"
            ),
            _behaviour(
                "reg s;\nwire n;\nassign n = ~s;\nalways @(posedge clk) s <= d ? n : s;\n"
                "assign q = s;\nassign y = n;\n"
            ),
            id="enable written as a choice",
        ),
    ],
)
def test_equal_designs_are_proven(tmp_path: Path, golden: str, revised: str) -> None:
    """Accept designs whose registers start and continue alike."""
    status, output = _prove(tmp_path, golden, revised)

    assert status == 0, output[-2000:]


@pytest.mark.parametrize(
    ("golden", "revised", "message"),
    [
        pytest.param(_toggle(_ZERO), _toggle(_ONE), OPEN_POINT, id="opposite start"),
        pytest.param(_toggle(_ZERO), _toggle(""), OPEN_POINT, id="start lost"),
        pytest.param(_toggle(""), _toggle(_ZERO), OPEN_POINT, id="start added"),
        pytest.param(_limit(7), _limit(8), OPEN_POINT, id="late difference"),
        pytest.param(
            _behaviour(_STORE + "assign y = d;\n"),
            _behaviour(_STORE.replace("posedge", "negedge") + "assign y = d;\n"),
            OPEN_POINT,
            id="other clock edge",
        ),
        pytest.param(
            _behaviour(
                "reg s;\nalways @(posedge clk) if (d) s <= ~s;\nassign q = s;\nassign y = d;\n"
            ),
            _behaviour(
                "reg s;\nwire g;\nassign g = clk & d;\nalways @(posedge g) s <= ~s;\n"
                "assign q = s;\nassign y = d;\n"
            ),
            OPEN_POINT,
            id="clock gated without a latch",
        ),
        pytest.param(
            _behaviour(_STORE + "assign y = 1'b0;\n"),
            _behaviour(_STORE + "assign y = 1'bx;\n"),
            OPEN_POINT,
            id="constant became unknown",
        ),
        pytest.param(_memory("d"), _memory("d ^ (d == q)"), OPEN_POINT, id="memory"),
        pytest.param(_behaviour(_STORE), _behaviour(_STORE), BROKEN_NET, id="output open in both"),
        pytest.param(
            _behaviour(_STORE + _CROSS), _behaviour(_STORE + _CROSS), BROKEN_NET, id="loop of gates"
        ),
        pytest.param(
            _BOX + _behaviour(_STORE + "box u(.a(d), .x(y));\n"),
            _BOX + _behaviour(_STORE + "box u(.a(~d), .x(y));\n"),
            "selection is not empty",
            id="closed box",
        ),
        pytest.param(
            _behaviour("", "input clk"),
            _behaviour("", "input clk"),
            "less than the minimum number",
            id="nothing to compare",
        ),
    ],
)
def test_designs_without_a_proof_are_refused(
    tmp_path: Path, golden: str, revised: str, message: str
) -> None:
    """Refuse differences at the start, later, between clocks, and what cannot be judged."""
    status, output = _prove(tmp_path, golden, revised)

    assert status != 0
    assert message in output, output[-2000:]


_TRAP = (ROOT / "hdl/sc_precision_overflow_trap.v").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("old", "new"),
    [
        pytest.param("trap_vector | trap_event_vector;", "trap_vector;", id="capture lost"),
        pytest.param(" or negedge rst_n", "", id="reset waits for the clock"),
        pytest.param(
            "if (!rst_n) begin\n        trap_vector <= {TRAP_WIDTH{1'b0}}",
            "if (!rst_n) begin\n        trap_vector <= {TRAP_WIDTH{1'b1}}",
            id="reset to one",
        ),
    ],
)
def test_a_module_of_the_library_with_an_asynchronous_reset(
    tmp_path: Path, old: str, new: str
) -> None:
    """Prove the overflow trap equal to itself and refuse three faults in its register."""
    golden = _changed(_TRAP, "module sc_precision_overflow_trap", "module top")
    same, output = _prove(tmp_path, golden, golden)
    assert same == 0, output[-2000:]

    status, output = _prove(tmp_path, golden, _changed(golden, old, new))

    assert status != 0
    assert OPEN_POINT in output, output[-2000:]
