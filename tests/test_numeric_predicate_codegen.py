# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Numeric and event predicate co-simulation

"""Compare value and truth contexts through the maintained equation compilers."""

from pathlib import Path
import subprocess

import pytest

from sc_neurocore.compiler.equation_ir_compiler import compile_to_ir
from sc_neurocore.compiler.intelligence.bit_true_kernel import generate_bittrue_kernel_from_neuron
from sc_neurocore.compiler.verilog_compiler import compile_to_datapath, compile_to_verilog
from sc_neurocore.compiler.verilog_compiler_config import Q88
from sc_neurocore.neurons.equation_builder import EquationNeuron
from tests.bit_true_cosim_support import HAS_COSIM, HAS_RUST, _rows
from tests.engine_requirement import require_engine
from tests.test_equation_compiler_review_fixes import _run_c, _run_rust
from tools.host_limits import time_limit

require_engine()

_DRIVES = (0.0, -0.875, -0.5, 0.0, 0.5, 0.875, 0.0, 0.5, -0.5)
_FORMATS = ((16, 8, "lut-v1"), (16, 8, "v2"), (64, 32, "v2"), (64, 63, "v2"))


def _folded_registers(model: EquationNeuron, q: Q88) -> str:
    """Carry state and crossing history across calls to the public folded datapath."""
    width = q.data_width
    edge = model._edge_detection
    history = "reg previous_threshold; wire threshold;" if edge else ""
    history_ports = ".thr_prev_in(previous_threshold), .thr_cond_out(threshold), " if edge else ""
    initialise_history = (
        f"previous_threshold <= 1'b{int(model.initial_threshold_active())};" if edge else ""
    )
    update_history = "previous_threshold <= threshold;" if edge else ""
    return f"""
module m(input clk, rst_n, input signed [{width - 1}:0] I_t,
         output reg spike_out, output reg signed [{width - 1}:0] v_out, spike_value_out);
{history}
wire spike;
wire signed [{width - 1}:0] next_v, value;
pe dut(.I_t(I_t), .v_reg(v_out), {history_ports}
       .v_next_out(next_v), .spike_out(spike), .spike_value_out(value));
always @(posedge clk or negedge rst_n)
    if (!rst_n) begin
        v_out <= 0; spike_out <= 0; spike_value_out <= 0; {initialise_history}
    end else begin
        v_out <= next_v; spike_out <= spike; spike_value_out <= value; {update_history}
    end
endmodule
"""


def _hdl_trace(source: str, q: Q88, directory: Path) -> list[list[str]]:
    """Compile a real RTL emitter's output and sample the committed transaction."""
    top, tb, executable = directory / "m.sv", directory / "tb.sv", directory / "rtl"
    top.write_text(source)
    stimulus = "\n".join(
        f"I_t={q.encode_signed_literal(drive)}; #2; clk=1; #1; "
        '$display("%0d %0d %0d", spike, value, state); clk=0; #1;'
        for drive in _DRIVES
    )
    tb.write_text(
        f"""
module tb;
reg clk=0, rst_n=1;
reg signed [{q.data_width - 1}:0] I_t=0;
wire spike;
wire signed [{q.data_width - 1}:0] value, state;
m uut(.clk(clk), .rst_n(rst_n), .I_t(I_t), .spike_out(spike), .spike_value_out(value), .v_out(state));
initial begin
#1; rst_n=0; #1; rst_n=1;
{stimulus}
$finish;
end
endmodule
"""
    )
    build = subprocess.run(
        ["iverilog", "-g2012", "-s", "tb", "-o", str(executable), str(top), str(tb)],
        check=False,
        capture_output=True,
        text=True,
        timeout=time_limit(90),
    )
    assert build.returncode == 0, build.stderr
    trace = subprocess.run(
        ["vvp", str(executable)], check=True, capture_output=True, text=True, timeout=time_limit(90)
    )
    return _rows(trace.stdout)


def _kernel_traces(model: EquationNeuron, q: Q88) -> tuple[list[list[str]], list[list[str]]]:
    """Build and execute the generated C and Rust with the same quantized inputs."""
    inputs = ", ".join(str(round(drive * (1 << q.fraction))) for drive in _DRIVES)
    c_main = f"""
#include <stdio.h>
int main(void) {{
    m_state_t st;
    m_reset(&st);
    const int64_t inputs[] = {{ {inputs} }};
    for (unsigned index = 0; index < sizeof(inputs) / sizeof(inputs[0]); ++index) {{
        int spike = m_step(&st, inputs[index]);
        printf("%d %lld %lld\\n", spike, (long long)st.spike_value_out, (long long)st.v_out);
    }}
    return 0;
}}
"""
    history = ", thr_prev: 0" if model._edge_detection else ""
    rust_main = f"""
fn main() {{
    let mut st = MState {{ v: 0, v_out: 0, spike_out: 0, spike_value_out: 0{history} }};
    st.reset();
    let inputs: [i{q.data_width}; {len(_DRIVES)}] = [{inputs}];
    for input in inputs {{
        let spike = st.step(input);
        println!("{{}} {{}} {{}}", spike, st.spike_value_out, st.v_out);
    }}
}}
"""
    c = _run_c(
        generate_bittrue_kernel_from_neuron(
            model,
            "m",
            data_width=q.data_width,
            fraction=q.fraction,
            function_lowering=q.function_lowering,
        ),
        c_main,
    )
    rust = _run_rust(
        generate_bittrue_kernel_from_neuron(
            model,
            "m",
            data_width=q.data_width,
            fraction=q.fraction,
            language="rust",
            function_lowering=q.function_lowering,
        ),
        rust_main,
    )
    assert c.returncode == rust.returncode == 0, (c.stderr, rust.stderr)
    return _rows(c.stdout), _rows(rust.stdout)


@pytest.mark.skipif(not (HAS_COSIM and HAS_RUST), reason="Icarus, gcc and rustc are required")
@pytest.mark.parametrize(
    ("width", "fraction", "lowering"), _FORMATS, ids=("lut-Q8.8", "v2-Q8.8", "Q32.32", "Q1.63")
)
def test_numeric_predicates_match_source_across_equation_emitters(
    width: int, fraction: int, lowering: str, tmp_path: Path
) -> None:
    """Match updates, resets, and graded values, with nonzero and ternary edge predicates."""
    q = Q88(width, fraction, function_lowering=lowering)
    if fraction == 63:
        model = EquationNeuron(
            {"v": "I"},
            method="map",
            detection="crossing",
            threshold="I > 0 if I < 0.75 else I < 0",
            spike_value="0.25",
        )
    else:
        model = EquationNeuron(
            {"v": "I > 0"},
            method="map",
            threshold="I",
            reset={"v": "I < 0"},
            spike_value="I > 0 and I < 0.75",
        )
    sources = (
        compile_to_verilog(model, "m", width, fraction, function_lowering=lowering),
        compile_to_datapath(model, "pe", width, fraction, function_lowering=lowering)
        + _folded_registers(model, q),
        compile_to_ir(model, "m", width, fraction, function_lowering=lowering).graph.emit_sv(),
    )
    expected = []
    for drive in _DRIVES:
        event = model.step(I=drive)
        expected.append(
            [
                str(event),
                str(round(model.last_spike_value * (1 << fraction))),
                str(round(model.state["v"] * (1 << fraction))),
            ]
        )
    assert {row[0] for row in expected} == {"0", "1"}
    for source in sources:
        assert _hdl_trace(source, q, tmp_path) == expected
    assert _kernel_traces(model, q) == (expected, expected)


def test_numeric_predicate_refuses_a_format_that_cannot_hold_one() -> None:
    """A bare comparison cannot silently encode one as the negative rail."""
    model = EquationNeuron({"v": "I > 0"}, method="map")
    for emit in (compile_to_verilog, compile_to_datapath, compile_to_ir):
        with pytest.raises(ValueError, match=r"1\.0"):
            emit(model, "m", 64, 63, function_lowering="v2")
    for language in ("c", "rust"):
        with pytest.raises(ValueError, match=r"1\.0"):
            generate_bittrue_kernel_from_neuron(
                model, data_width=64, fraction=63, language=language, function_lowering="v2"
            )
