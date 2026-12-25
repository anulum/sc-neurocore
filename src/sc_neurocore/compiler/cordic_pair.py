# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Paired circular pipeline

"""Generate a stallable sine and cosine pipeline for signed Q8.8 radians."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from typing import Literal

from . import _cordic_pair_stages as pipeline
from .cordic import _constants, _GUARD_BITS, _RANGE_GUARD_BITS
from .function_units import shift_round

Profile = Literal["compact", "throughput", "deep"]


def pair_transfer_cycles(profile: Profile) -> int:
    """Return intervals from input acceptance to output transfer without stalls.

    All profiles accept a new angle every cycle. The output register becomes
    valid one interval before transfer. Unknown profile names raise ValueError.
    """
    if profile == "compact":
        return 24
    if profile == "throughput":
        return 45
    if profile == "deep":
        return 60
    raise ValueError("Expected compact, throughput or deep")


def _check_count(name: str, value: int, minimum: int = 1) -> None:
    """Require a whole number in the specified range without rounding."""
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


@dataclass(frozen=True)
class PairRoute:
    """Describe one routed implementation at its intended operating clock.

    Use a positive clock_hz supported by this implementation and a positive
    logic_cells count from the same place and route run. The profile must
    match the emitter that generated the design.
    """

    profile: Profile
    clock_hz: int
    logic_cells: int

    def __post_init__(self) -> None:
        """Reject unknown implementations and invalid physical measurements."""
        pair_transfer_cycles(self.profile)
        _check_count("clock_hz", self.clock_hz)
        _check_count("logic_cells", self.logic_cells)


def select_pair_route(
    routes: Iterable[PairRoute],
    *,
    pairs: int,
    downstream_cycles: int = 0,
    max_logic_cells: int | None = None,
    min_pairs_per_second: int | None = None,
    max_first_ns: int | None = None,
    max_burst_ns: int | None = None,
) -> PairRoute:
    """Return the fastest feasible route for a continuous burst of angle codes.

    Each route accepts one angle per cycle. The first transfer includes the
    common downstream pipeline delay. The rate limit applies to steady state.
    With continuous readiness, max_burst_ns limits the time from accepting
    the first angle to transferring the last pair, including downstream
    delay. Both time limits include equality and use exact cycle counts.
    All counts are positive integers except downstream_cycles, which may be
    zero. Equal burst times favour fewer cells, then shorter cycle latency.
    Pass the returned profile to emit_cordic_pair_verilog. An empty or
    infeasible set of routes raises ValueError.
    """
    _check_count("pairs", pairs)
    _check_count("downstream_cycles", downstream_cycles, 0)
    for name, limit in (
        ("max_logic_cells", max_logic_cells),
        ("min_pairs_per_second", min_pairs_per_second),
        ("max_first_ns", max_first_ns),
        ("max_burst_ns", max_burst_ns),
    ):
        if limit is not None:
            _check_count(name, limit)

    best: PairRoute | None = None
    best_key: tuple[Fraction, int, int] | None = None
    for route in routes:
        if max_logic_cells is not None and route.logic_cells > max_logic_cells:
            continue
        if min_pairs_per_second is not None and route.clock_hz < min_pairs_per_second:
            continue
        first = pair_transfer_cycles(route.profile) + downstream_cycles
        if max_first_ns is not None and first * 1_000_000_000 > max_first_ns * route.clock_hz:
            continue
        cycles = first + pairs - 1
        if max_burst_ns is not None and cycles * 1_000_000_000 > max_burst_ns * route.clock_hz:
            continue
        duration = Fraction(cycles, route.clock_hz)
        key = (duration, route.logic_cells, first)
        if best_key is None or key < best_key:
            best, best_key = route, key
    if best is None:
        raise ValueError("No feasible paired CORDIC route for the requested constraints")
    return best


def _intercept(code: int, low: int) -> int:
    """Pack quadrant and reduced phase with the low-byte contribution removed."""
    c = _constants(8)
    remainder = ((code << _RANGE_GUARD_BITS) + c.wide_pi) % (2 * c.wide_pi) - c.wide_pi
    phase = shift_round(remainder, _GUARD_BITS - _RANGE_GUARD_BITS)
    flip = abs(phase) > c.half_pi
    if flip:
        phase += c.pi if phase < 0 else -c.pi
    return (int(flip) << 20) | ((phase - (low << _GUARD_BITS)) & 0xFFFFF)


@cache
def _table() -> str:
    """Encode each signed high byte as one or two linear phase segments."""
    rows = []
    for high in range(256):
        start = (high if high < 128 else high - 256) << 8
        left = _intercept(start, 0)
        right = _intercept(start + 255, 255)
        # An interval spans less than one radian, so at most one fold occurs.
        threshold = 0
        if left != right:
            lo, hi = 0, 255
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if _intercept(start + mid, mid) == left:
                    lo = mid
                else:
                    hi = mid
            threshold = hi
        word = ((255 - threshold) << 42) | (right << 21) | left
        rows.append(f"    table_data[{high}] = 50'h{word:013x};")
    return "\n".join(rows)


def _first_two() -> str:
    """Fold constant coordinates into four choices indexed by rotation signs."""
    constants = _constants(8)
    a, b = constants.angles[:2]
    x = constants.inverse_gain
    rows = []
    for signs in range(4):
        # The first rotation starts with y=0, leaving x unchanged.
        y = -x if signs & 2 else x
        direction = -1 if signs & 1 else 1
        real = x - direction * (y >> 1)
        imag = y + direction * (x >> 1)
        word = (real << 20) | (imag & 0xFFFFF)
        rows.append(f"      2'd{signs}: {{x2,y2}} <= 40'h{word:010x};")
    table = "\n".join(rows)
    return f"""  reg signed [19:0] z1, z2, x2, y2;
  reg sign1, f1, f2;
  always @(posedge clk) if (advance) begin
    sign1 <= z0[19];
    z1 <= z0 + (z0[19] ? 20'sd{a} : -20'sd{a});
    f1 <= f0;
    case ({{sign1,z1[19]}})
{table}
    endcase
    z2 <= z1 + (z1[19] ? 20'sd{b} : -20'sd{b});
    f2 <= f1;
  end
"""


def _coordinates(j: int) -> str:
    """Recover signed coordinates using the reachable Q8.8 rotation ranges."""
    # x fits [-131072, 393215]. In the low 19 bits only the top quarter
    # represents negative values. Five stages can enter that quarter.
    high = f"(lx{j}[18] & lx{j}[17])" if j in (4, 6, 7, 12, 13) else "1'b0"
    x = f"""  wire [18:0] lx{j} = rx{j}[18:0] ^ {{19{{!sign{j}}}}};
  wire signed [19:0] x{j} = {{{high},lx{j}}};"""
    y = f"  wire signed [19:0] y{j} = ry{j} ^ {{20{{sign{j}}}}};"
    if j <= 9:
        # Stage ten reaches +262144, outside the signed 19-bit range.
        y = f"""  wire signed [18:0] ly{j} = ry{j}[18:0] ^ {{19{{sign{j}}}}};
  wire signed [19:0] y{j} = ly{j};"""
    return x + "\n" + y


def _rotate_stage(i: int, angle: int, profile: Profile) -> str:
    """Complement the accumulator before and after addition for subtraction."""
    j = i + 1
    compact = profile == "compact"
    prepare = "always @*" if compact else "always @(posedge clk) if (advance)"
    assign = "=" if compact else "<="
    boundary = "  end\n  always @(posedge clk) if (advance) begin\n" if compact else ""
    # At stage six the residual fits 14 signed bits. The remaining angle
    # steps are 4096, 2048, ..., 1. Each step determines the next sign but
    # leaves all lower bits intact, so delay the residue and read its bits.
    bit = 19 - i
    invert = "!" if i > 6 else ""
    adjust = i < 6
    offset = f", bz{i}" if adjust else ""
    update = f"    bz{i} {assign} neg{i} ? 20'sd{angle} : -20'sd{angle};" if adjust else ""
    add = f" + bz{i}" if adjust else ""
    if profile == "deep":
        decl, finish = pipeline.split_rotation(i)
    else:
        decl = ""
        finish = f"""    rx{j} <= ax{i} + bx{i};
    ry{j} <= ay{i} + by{i};
    z{j} <= az{i}{add};
    sign{j} <= sy{i};
    f{j} <= mid{i};"""
    return f"""{decl}  reg signed [19:0] rx{j}, ry{j}, z{j};
  reg sign{j};
{_coordinates(j)}
  reg f{j};
  wire neg{i} = {invert}z{i}[{bit}];
  reg [19:0] ax{i}, bx{i};
  reg [19:0] ay{i}, by{i};
  reg sy{i};
  reg [19:0] az{i}{offset};
  reg mid{i};
  {prepare} begin
    ax{i} {assign} x{i} ^ {{20{{!neg{i}}}}};
    bx{i} {assign} $signed(y{i} >>> {i});
    ay{i} {assign} y{i} ^ {{20{{neg{i}}}}};
    by{i} {assign} $signed(x{i} >>> {i});
    sy{i} {assign} neg{i};
    az{i} {assign} z{i};
{update}
    mid{i} {assign} f{i};
{boundary}{finish}
  end
"""


_CONTROL = """module @NAME@_core(input wire blocked,input wire clk,rst,in_valid,output wire in_ready,
  input wire signed [15:0] argument0,output wire out_valid,input wire out_ready,
  output wire [19:0] result);
  localparam L = @DEPTH@;
  reg [L-1:0] valid;
  reg occupied;
  wire load = !occupied || out_ready;
  reg advance;
  wire both = !out_ready && occupied;
  wire either = !out_ready || occupied;
  wire needs_space = (both && (valid[L-1] || valid[L-2])) ||
                     (either && valid[L-1] && valid[L-2]);
  wire stop_next = blocked && needs_space;
  always @(posedge clk)
    if (rst) advance <= 1;
    else advance <= !stop_next;
  always @(posedge clk)
    if (rst) occupied <= 0;
    else if (load) occupied <= valid[L-1];
  assign in_ready = !rst && advance;
  assign out_valid = !rst && occupied;
"""

_STANDARD = """  always @(posedge clk) begin
    if (rst) valid <= 0;
    else if (advance) valid <= {valid[L-2:0],in_valid};
  end
  reg [49:0] table_data [0:255];
  initial begin
"""

_COMPACT = """  reg [49:0] row;
  reg [7:0] low0;
  reg [19:0] z0;
  reg f0;
  wire signed [19:0] x0 = 20'sd@GAIN@, y0 = 0;
  always @(posedge clk) if (advance) begin
    row <= table_data[argument0[15:8]];
    low0 <= argument0[7:0];
  end
  wire [49:0] stage = row;
  wire [7:0] low = low0;
  wire [8:0] compare_sum = {1'b0,low} + {1'b0,stage[49:42]} + 9'd1;
  wire choose = compare_sum[8];
  wire [19:0] left = stage[19:0] + {low,10'd0};
  wire [19:0] right = stage[40:21] + {low,10'd0};
  always @(posedge clk) if (advance) begin
    z0 <= choose ? right : left;
    f0 <= choose ? stage[41] : stage[20];
  end
"""

_THROUGHPUT = """  reg [49:0] row;
  reg [41:0] pair;
  reg [20:0] selected;
  reg [7:0] threshold;
  wire [8:0] compare_sum = {1'b0,low1} + {1'b0,threshold} + 9'd1;
  wire choose = compare_sum[8];
  reg [7:0] low0,low1,low2;
  reg [19:0] z0;
  reg f0;
  wire signed [19:0] x0 = 20'sd@GAIN@, y0 = 0;
  always @(posedge clk) if (advance) begin
    row <= table_data[argument0[15:8]];
    low0 <= argument0[7:0];
    threshold <= row[49:42];
    pair <= row[41:0];
    low1 <= low0;
    selected <= choose ? pair[41:21] : pair[20:0];
    low2 <= low1;
    z0 <= selected[19:0] + {low2,10'd0};
    f0 <= selected[20];
  end
"""

_OUTPUT = """  assign result = {code_cos,code};
endmodule
module @NAME@(input wire clk,rst,in_valid,output wire in_ready,
  input wire signed [15:0] argument0,output wire out_valid,input wire out_ready,
  output wire signed [15:0] sine, cosine);
  reg [19:0] result;
  assign sine = {{6{result[9]}},result[9:0]};
  assign cosine = {{6{result[19]}},result[19:10]};
  wire [19:0] data;
  wire present;
  reg full, spill;
  reg [19:0] spare;
  wire accept = !spill;
  assign out_valid = !rst && full;
  @NAME@_core source(full && !out_ready,clk,rst,in_valid,in_ready,argument0,present,accept,data);
  always @(posedge clk) begin
    if (rst) begin
      result <= 0;
      full <= 0;
    end else if (!full || out_ready) begin
      result <= spill ? spare : data;
      full <= spill || present;
    end
    if (rst) spill <= 0;
    else spill <= !out_ready && (spill || (full && present));
    if (!spill && present) spare <= data;
  end
endmodule
"""


def emit_cordic_pair_verilog(profile: Profile) -> str:
    """Emit Verilog for simultaneous signed Q8.8 sine and cosine.

    The top name is cordic_pair_ followed by compact, throughput or deep.
    Deep uses a 512-row ROM and split adds. Its first transfer occurs after
    60 cycles without stalls, excluding downstream registers. Assert rst on
    a rising edge before use. Input argument0 is a signed 16-bit radian code.
    The outputs sine and cosine share out_valid and out_ready. Reset discards
    pending transactions. Unknown profile names raise ValueError.
    """
    depth = pair_transfer_cycles(profile) - 2
    name = f"cordic_pair_{profile}"
    constants = _constants(8)
    if profile == "deep":
        phase = pipeline.phase_rom(_intercept)
    else:
        front = _COMPACT if profile == "compact" else _THROUGHPUT
        phase = (
            _STANDARD
            + _table()
            + "\n  end\n"
            + front.replace("@GAIN@", str(constants.inverse_gain))
        )
    start = 0 if profile == "throughput" else 2
    stages = _first_two() if profile == "compact" else ""
    stages += "".join(
        _rotate_stage(i, a, profile) for i, a in enumerate(constants.angles[start:], start)
    )
    return (
        _CONTROL.replace("@DEPTH@", str(depth)).replace("@NAME@", name)
        + phase
        + stages
        + pipeline.round_outputs(profile == "deep")
        + _OUTPUT.replace("@NAME@", name)
    )
