# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — SC chaotic-map Q8.24 co-simulation

"""Compare the chaotic map RTL with its signed Q8.24 reference across drive boundaries."""

from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path

import pytest

from sc_neurocore.neurons.models.sc_chaotic_map_neuron import SCChaoticMapNeuron
from sc_neurocore.neurons.universal_dsl import UniversalNeuron
from tests.bit_true_drive_support import kernel_words
from tests.cosim_support import HAS_IVERILOG
from tools.host_limits import time_limit

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_DIR = ROOT / "src/sc_neurocore/neurons/model_schemas"
RTL = ROOT / "hdl/formal/catalogue/sc_chaotic_map.v"
SCALE = 1 << 24
Q_TEN = 10 * SCALE


EXTREMES = [Q_TEN, 2**31 - 1, -(2**31), -(2**31), 2**31 - 1, 0]
TABLE = [round(SCALE / (1 + math.exp((128 - i) / 8))) for i in range(256)]
Row = tuple[int, int, int, int, int, int]


def _feedback(x: int, y: int, alpha: int) -> tuple[int, int, int, int]:
    """Calculate the signed bin and fast feedback before adding the external drive."""
    raw = (x + (alpha + 16) * SCALE) >> 21
    index = max(0, min(255, raw))
    sigmoid = TABLE[index]
    fast = (11744051 * x) >> 24
    return raw, index, sigmoid, ((fast * sigmoid) >> 24) - y


def _slow(x: int, y: int) -> int:
    """Read both old registers and quantise the products separately."""
    return max(-Q_TEN, min(Q_TEN, ((15938355 * y) >> 24) + ((838861 * x) >> 24)))


def _fixed_trace(current: list[int], alpha: int) -> list[Row]:
    """Pair each pre-clock LUT selection with the committed event and states."""
    x = y = 0
    rows = []
    for drive in current:
        raw, index, sigmoid, feedback = _feedback(x, y, alpha)
        previous = x
        x, y = max(-Q_TEN, min(Q_TEN, feedback + drive)), _slow(x, y)
        rows.append((raw, index, sigmoid, int(previous < SCALE // 2 <= x), x, y))
    return rows


def _drives(alpha: int) -> list[int]:
    """Steer x to both sides of each reachable bin edge, then consume the final bin."""
    x = y = 0
    drives = []
    for edge in range(-80, 337):
        for offset in (-1, 0, 1):
            target = (edge << 21) - (alpha + 16) * SCALE + offset
            if -Q_TEN <= target <= Q_TEN:
                drives.append(target - _feedback(x, y, alpha)[3])
                x, y = target, _slow(x, y)
    return drives + [0]


def _literal(value: int) -> str:
    """Encode a signed drive or parameter word."""
    return f"-32'sd{-value}" if value < 0 else f"32'sd{value}"


def _rtl_trace(current: list[int], alpha: int, rtl: Path, root: Path) -> list[Row]:
    """Sample the combinational path before each update and reject missing or unknown words."""
    override = "" if alpha == 2 else f"#(.P_ALPHA({_literal(alpha * SCALE)}))"
    (root / "drive.hex").write_text("".join(f"{v & 0xFFFFFFFF:08x}\n" for v in current))
    testbench = f"""`timescale 1ns/1ps
module tb;
reg clk = 1'b0;
reg rst_n = 1'b0;
reg signed [31:0] I_t = 32'sd0;
wire spike_out;
wire signed [31:0] x_out;
wire signed [31:0] y_out;
always #5 clk = ~clk;
integer i;
reg signed [31:0] drives [0:{len(current) - 1}];
sc_chaotic_map {override} uut(.clk(clk), .rst_n(rst_n), .I_t(I_t), .spike_out(spike_out), .x_out(x_out), .y_out(y_out));
initial begin
  #23; rst_n = 1'b1;
  $readmemh("drive.hex", drives);
  for (i=0; i<{len(current)}; i=i+1) begin
    I_t = drives[i];
    @(posedge clk);
    $write("SCCM_TRACE %0d %0d %0d ", uut._sigmoid_lut1_raw, uut._sigmoid_lut1_idx, uut._sigmoid_lut1_out);
    #1; $display("%0d %0d %0d", spike_out, x_out, y_out);
  end
  $finish;
end
endmodule
"""
    tb = root / "tb.v"
    tb.write_text(testbench, encoding="utf-8")
    subprocess.run(
        ["iverilog", "-g2012", "-o", "tb", str(rtl), str(tb)],
        cwd=root,
        check=True,
        timeout=time_limit(30),
    )
    run = subprocess.run(
        ["vvp", "tb"], cwd=root, check=True, capture_output=True, text=True, timeout=time_limit(30)
    )
    rows: list[Row] = []
    for line in run.stdout.splitlines():
        if line.startswith("SCCM_TRACE "):
            raw, index, value, event, x, y = map(int, line.split()[1:])
            rows.append((raw, index, value, event, x, y))
    assert len(rows) == len(current)
    return rows


@pytest.fixture(params=["retained", "emitted"])
def rtl_path(request: pytest.FixtureRequest, tmp_path: Path) -> Path:
    """Exercise the shipped module and a fresh emission from the public schema."""
    if request.param == "retained":
        return RTL
    path = tmp_path / "emitted.v"
    path.write_text(
        UniversalNeuron.from_schema("sc_chaotic_map").to_verilog(
            module_name="sc_chaotic_map",
            data_width=32,
            fraction=24,
            function_lowering="lut-v1",
        )
    )
    return path


@pytest.mark.skipif(not HAS_IVERILOG, reason="Icarus Verilog unavailable")
@pytest.mark.parametrize("alpha", [-16, 0, 2, 16])
def test_signed_bins_and_saturation(alpha: int, rtl_path: Path, tmp_path: Path) -> None:
    """Check every reachable bin, including underflow and overflow with shifted alpha."""
    current = _drives(alpha)
    assert _rtl_trace(current, alpha, rtl_path, tmp_path) == _fixed_trace(current, alpha)


@pytest.mark.skipif(not HAS_IVERILOG, reason="Icarus Verilog unavailable")
def test_full_scale_clips_before_narrowing(tmp_path: Path, rtl_path: Path) -> None:
    """Keep the historical overflow counterexample separate from emitter acceptance."""
    observed = _rtl_trace(EXTREMES, 2, rtl_path, tmp_path)
    expected = _fixed_trace(EXTREMES, 2)
    if rtl_path == RTL:
        # Three archived formal measurements bind this exact pre-fix source.
        assert observed[0] == expected[0]
        assert observed[1][3:] == (0, -Q_TEN, 8388610)
        assert observed[2][3:] == (1, Q_TEN, -419431)
    else:
        assert observed == expected


@pytest.mark.skipif(
    not shutil.which("gcc") or not shutil.which("rustc"), reason="Requires GCC and Rust"
)
@pytest.mark.parametrize("alpha", [-16, 0, 2, 16])
def test_compiled_kernels(alpha: int, tmp_path: Path) -> None:
    """Compare both generated kernels across reset against the same integer oracle."""
    model = UniversalNeuron.from_schema("sc_chaotic_map").to_equation_neuron()
    model.parameters["alpha"] = float(alpha)
    current = _drives(alpha) + EXTREMES
    assert kernel_words(model, current, 32, 24, "lut-v1", tmp_path) == [
        list(row[3:]) for row in _fixed_trace(current, alpha)
    ]


@pytest.mark.skipif(not HAS_IVERILOG, reason="Icarus Verilog unavailable")
def test_q824_is_bit_exact_to_quantized_project_specification(
    rtl_path: Path, tmp_path: Path
) -> None:
    """Preserve alternating-drive event parity and the floating error bounds."""
    current = [SCALE, -SCALE] * 16
    observed = [row[3:] for row in _rtl_trace(current, 2, rtl_path, tmp_path)]
    expected = [row[3:] for row in _fixed_trace(current, 2)]
    assert observed == expected
    hand = SCChaoticMapNeuron()
    hand_rows = [(hand.step(value / SCALE), hand.x, hand.y) for value in current]
    assert [event for event, _, _ in observed] == [event for event, _, _ in hand_rows]
    for (_, fixed_x, fixed_y), (_, source_x, source_y) in zip(observed, hand_rows, strict=True):
        assert fixed_x / SCALE == pytest.approx(source_x, abs=0.009)
        assert fixed_y / SCALE == pytest.approx(source_y, abs=0.0016)


def test_paired_schemas_preserve_hand_recurrence() -> None:
    """Compare both public schema formats with the hand recurrence."""
    schemas = (
        UniversalNeuron.from_schema(SCHEMA_DIR / "sc_chaotic_map.toml"),
        UniversalNeuron.from_schema(SCHEMA_DIR / "sc_chaotic_map.json"),
    )
    hand = SCChaoticMapNeuron()
    for current in (0.1, 0.2, -0.1, 0.4, -0.3):
        event = hand.step(current)
        for schema in schemas:
            assert int(bool(schema.step(I=current))) == event
            assert schema.state == {"x": hand.x, "y": hand.y}
