# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Ports of a compiled neuron

"""A neuron compiled for a wrapper computes what the standalone module computes."""

from __future__ import annotations

import random
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pytest

from sc_neurocore.compiler.equation_compiler import compile_to_verilog
from sc_neurocore.compiler.neuron_ports import NeuronPorts, neuron_ports, parameter_ports
from sc_neurocore.compiler.verilog_compiler import compile_to_datapath
from sc_neurocore.neurons.equation_builder import EquationNeuron, from_equations
from sc_neurocore.neurons.universal_dsl import UniversalNeuron
from tests.cli_test_support import run_cli
from tests.neuron_rtl_support import needs_icarus, simulate

WIDTH, FRACTION = 24, 12


def _leaky(tau: float = 4.0, gain: float = 2.0) -> EquationNeuron:
    """Return a leaky neuron that fires within a few steps of a random drive."""
    return from_equations(
        "dv/dt = -(v - rest)/tau + gain*I",
        threshold="v > 1",
        reset="v = rest",
        params={"rest": 0.25, "tau": tau, "gain": gain},
        init={"v": 0.25},
        dt=0.25,
    )


def _crossing() -> EquationNeuron:
    """Return an oscillator that fires on a crossing, once per four sub-steps."""
    return EquationNeuron(
        {"v": "w + I", "w": "-stiffness * v"},
        threshold="v > 0.5",
        parameters={"stiffness": 4.0},
        state={"v": 0.0, "w": 1.0},
        dt=0.125,
        detection="crossing",
        method="gauss_seidel",
        substeps=4,
    )


def _escape() -> EquationNeuron:
    """Return a neuron with a random threshold of its own shift register."""
    return EquationNeuron(
        {"v": "-v/tau + I"},
        reset={"v": "0"},
        parameters={"tau": 4.0, "rate": 3.0},
        state={"v": 0.0},
        dt=0.25,
        detection="escape_rate",
        rate_expression="rate * v",
    )


def _graded() -> EquationNeuron:
    """Return a neuron with a random draw in its equation and a value on its spike."""
    return from_equations(
        "dv/dt = -v/tau + I + rand()",
        threshold="v > 1",
        reset="v = 0",
        params={"tau": 4.0},
        init={"v": 0.0},
        dt=0.25,
        spike_value="2.0 * v",
    )


def _silent() -> EquationNeuron:
    """Return a filter that never fires."""
    return from_equations("dv/dt = -v/tau + I", params={"tau": 4.0}, init={"v": 0.5}, dt=0.25)


_CASES: list[tuple[Callable[[], EquationNeuron], dict[str, Any]]] = [
    (_leaky, {}),
    (_leaky, {"pipeline_stages": 1}),
    (_leaky, {"rounding": "nearest", "overflow": "wrap"}),
    (_crossing, {}),
    (_escape, {}),
    (_graded, {}),
    (_silent, {}),
]


def _outputs(source: str) -> list[str]:
    """Return the names of the output registers, the spike first."""
    names = re.findall(r"output reg (?:signed \[\d+:0\] )?(\w+)", source)
    assert names[0] == "spike_out"
    return cast(list[str], names)


def _bench(source: str, ports: str, steps: list[str]) -> str:
    """Write a bench that applies each step and prints the outputs after it."""
    outputs = _outputs(source)
    wires = "".join(f"wire signed [{WIDTH - 1}:0] {name}; " for name in outputs[1:])
    connected = ", ".join(f".{name}({name})" for name in outputs)
    shown = " ".join(["%0d"] * len(outputs))
    printed = f'$display("{shown}", {", ".join(outputs)});'
    body = "\n".join(f"{step} #1 clk = 1; #1 {printed} clk = 0; #1;" for step in steps)
    return f"""
module bench;
reg clk = 0, reset = 0, en = 0;
reg signed [{WIDTH - 1}:0] drive = 0;
wire spike_out;
{wires}
neuron dut(.clk(clk), {ports}.I_t(drive), {connected});
initial begin
#1 reset = 1; #1 {printed} reset = 0; #1;
{body}
$finish(0);
end
endmodule
"""


def _names(neuron: EquationNeuron) -> tuple[str, ...]:
    return (*neuron.parameters, *neuron.constants)


def _connections(ports: NeuronPorts) -> str:
    """Connect every parameter input to the value of the model."""
    return "".join(
        f".{name}({ports.data_width}'d{word}), " for name, word in ports.parameters.items()
    )


@needs_icarus
@pytest.mark.parametrize(("model", "options"), _CASES)
def test_enabled_clocks_compute_what_the_standalone_module_computes(
    tmp_path: Path, model: Callable[[], EquationNeuron], options: dict[str, Any]
) -> None:
    """Every enabled clock is a step; a clock between them keeps the state and is silent."""
    neuron = model()
    names = _names(neuron)
    standalone = compile_to_verilog(neuron, "neuron", WIDTH, FRACTION, **options)
    wrapped = compile_to_verilog(
        neuron, "neuron", WIDTH, FRACTION, control_ports=True, param_ports=names, **options
    )
    drives = random.Random(7)
    steps, gated, enabled = [], [], []
    for _ in range(80):
        while drives.random() < 0.3:
            gated.append(f"en = 0; drive = {drives.randrange(1 << 14)};")
            enabled.append(False)
        drive = drives.randrange(-(1 << 10), 1 << 13)
        steps.append(f"drive = {drive};")
        gated.append(f"en = 1; drive = {drive};")
        enabled.append(True)

    expected = simulate(tmp_path, _bench(standalone, ".rst_n(!reset), ", steps), standalone)
    ports = neuron_ports(neuron, WIDTH, FRACTION, param_ports=names)
    control = f".rst(reset), .en(en), {_connections(ports)}"
    seen = simulate(tmp_path, _bench(wrapped, control, gated), wrapped)

    assert [seen[0], *(row for row, on in zip(seen[1:], enabled, strict=True) if on)] == expected
    fired = [row for row in expected if row.startswith("1")]
    assert bool(fired) == (model is not _silent)
    states = [f"{name}_out" for name in ports.states]
    columns = [_outputs(wrapped).index(name) for name in states]
    for before, row, on in zip(seen, seen[1:], enabled, strict=False):
        if not on:
            kept, now = before.split(), row.split()
            assert [now[c] for c in columns] == [kept[c] for c in columns]
            assert all(now[c] == "0" for c in range(len(now)) if c not in columns)


@pytest.mark.parametrize("compiler", [compile_to_verilog, compile_to_datapath])
def test_an_equation_over_two_lines_stays_in_its_comment(compiler: Callable[..., str]) -> None:
    """The heading of a module shows the equations on one line."""
    neuron = from_equations("dv/dt = (-v\n + I)", threshold="v > 1", reset="v = 0", init={"v": 0})
    lines = compiler(neuron, "neuron", WIDTH, FRACTION).splitlines()
    heading = lines[: next(i for i, line in enumerate(lines) if line.startswith("`timescale"))]
    assert r"// Source: EquationNeuron(dv/dt = (-v\x0a + I))" in heading
    assert all(line.startswith("//") for line in heading)


@needs_icarus
@pytest.mark.parametrize(("model", "options"), _CASES)
def test_a_standalone_module_waits_between_its_steps(
    tmp_path: Path, model: Callable[[], EquationNeuron], options: dict[str, Any]
) -> None:
    """With a clock enable the outputs of a step stay until the next enabled clock."""
    free = compile_to_verilog(model(), "neuron", WIDTH, FRACTION, **options)
    gated = compile_to_verilog(model(), "neuron", WIDTH, FRACTION, clock_enable=True, **options)
    draws = random.Random(11)
    steps, clocks, waits = [], [], []
    for _ in range(80):
        while draws.random() < 0.3:
            clocks.append(f"en = 0; drive = {draws.randrange(1 << 14)};")
            waits.append(True)
        steps.append(f"drive = {draws.randrange(-(1 << 10), 1 << 13)};")
        clocks.append(f"en = 1; {steps[-1]}")
        waits.append(False)
    expected = simulate(tmp_path, _bench(free, ".rst_n(!reset), ", steps), free)
    seen = simulate(tmp_path, _bench(gated, ".rst_n(!reset), .en(en), ", clocks), gated)
    rows = iter(expected)
    held = [next(rows)]
    for waiting in waits:
        held.append(held[-1] if waiting else next(rows))
    assert seen == held


def test_a_module_takes_one_enable() -> None:
    """The ports of a wrapper hold an enable that treats a spike in another way."""
    with pytest.raises(ValueError, match="control_ports already gives the module an enable"):
        compile_to_verilog(_leaky(), control_ports=True, clock_enable=True)


@needs_icarus
def test_a_parameter_input_replaces_the_value_of_the_model(tmp_path: Path) -> None:
    """Another word on the input gives the module of a model with that value."""
    live = compile_to_verilog(
        _leaky(), "neuron", WIDTH, FRACTION, control_ports=True, param_ports=("tau", "gain")
    )
    other = _leaky(tau=2.0, gain=3.0)
    steps = [f"en = 1; drive = {drive};" for drive in range(0, 1 << 12, 97)]
    baked = compile_to_verilog(other, "neuron", WIDTH, FRACTION, control_ports=True)
    values = neuron_ports(other, WIDTH, FRACTION, param_ports=("tau", "gain"))

    assert f"parameter signed [{WIDTH - 1}:0] P_REST" in live
    expected = simulate(tmp_path, _bench(baked, ".rst(reset), .en(en), ", steps), baked)
    control = f".rst(reset), .en(en), {_connections(values)}"
    assert simulate(tmp_path, _bench(live, control, steps), live) == expected
    own = neuron_ports(_leaky(), WIDTH, FRACTION, param_ports=("tau", "gain"))
    control = f".rst(reset), .en(en), {_connections(own)}"
    assert simulate(tmp_path, _bench(live, control, steps), live) != expected


@needs_icarus
def test_a_divisor_may_wait_for_its_value_on_the_input(tmp_path: Path) -> None:
    """A model whose divisor is still zero compiles only if an input will supply it."""
    unset, chosen = _leaky(tau=0.0), _leaky()
    with pytest.raises(ValueError, match="zero"):
        compile_to_verilog(unset, "neuron", WIDTH, FRACTION, control_ports=True)
    live = compile_to_verilog(
        unset, "neuron", WIDTH, FRACTION, control_ports=True, param_ports=("tau",)
    )
    baked = compile_to_verilog(chosen, "neuron", WIDTH, FRACTION, control_ports=True)
    steps = [f"en = 1; drive = {drive};" for drive in range(0, 1 << 12, 97)]
    values = _connections(neuron_ports(chosen, WIDTH, FRACTION, param_ports=("tau",)))

    expected = simulate(tmp_path, _bench(baked, ".rst(reset), .en(en), ", steps), baked)
    seen = simulate(tmp_path, _bench(live, f".rst(reset), .en(en), {values}", steps), live)
    assert seen == expected


@pytest.mark.parametrize("schema", ["lif", "izhikevich", "hodgkin_huxley"])
def test_the_port_list_is_the_one_in_the_module(schema: str) -> None:
    """States, parameters and values agree with the text the compiler writes."""
    neuron = UniversalNeuron.from_schema(schema).to_equation_neuron()
    names = _names(neuron)
    ports = neuron_ports(neuron, 32, 16, param_ports=names)
    wrapped = compile_to_verilog(neuron, "neuron", 32, 16, control_ports=True, param_ports=names)
    standalone = compile_to_verilog(neuron, "neuron", 32, 16)

    header = re.findall(r"^    input wire (?:signed \[31:0\] )?(\w+),$", wrapped, re.MULTILINE)
    assert header == ["clk", "rst", "en", *ports.parameters, "I_t"]
    assert _outputs(wrapped)[1:] == [f"{name}_out" for name in ports.states]
    defaults = re.findall(r"parameter signed \[31:0\] (\w+) = 32'sd(\d+)", standalone)
    assert dict(ports.parameters) == {name: int(word) for name, word in defaults}
    assert ports.parameter_widths == dict.fromkeys(ports.parameters, 32)


def test_names_that_differ_only_in_case_keep_ports_of_their_own() -> None:
    """Of names with the same capitals each has its own port; the last needs a number."""
    neuron = EquationNeuron(
        {"v": "tAU*I - tau*v - TAU"},
        parameters={"tAU": 1.0, "tau": 2.0},
        constants={"TAU": 0.5, "tau_2": 0.0},
        state={"v": 0.0},
    )
    ports = parameter_ports(neuron)
    assert ports == {"tAU": "P_TAU", "tau": "P_tau", "TAU": "P_TAU_2", "tau_2": "P_tau_2"}


@pytest.mark.parametrize("compiler", [compile_to_verilog, compile_to_datapath, neuron_ports])
@pytest.mark.parametrize(
    ("names", "error", "reason"),
    [
        ("tau", TypeError, "not text"),
        (cast(list[str], ["tau", 1]), TypeError, "entries must all be strings"),
        (["tau", "tau"], ValueError, "must not contain duplicates"),
        (["tau", "leak"], ValueError, r"are not parameters of .*: \['leak'\]"),
    ],
)
def test_wrong_parameter_names_are_refused_everywhere(
    compiler: Callable[..., object], names: Any, error: type[Exception], reason: str
) -> None:
    """The three entries refuse the same names with the same words."""
    with pytest.raises(error, match=reason):
        compiler(_leaky(), param_ports=names)


_MODEL = ["compile", "dv/dt = -v/tau + I", "--params", "tau=4", "--threshold", "v > 1"]


def test_the_command_writes_the_ports_of_a_wrapper(tmp_path: Path) -> None:
    """Both options reach the compiler; without them the module keeps its own ports."""
    options = ["--reset", "v = 0", "--module-name", "leaky", "-o", str(tmp_path)]
    assert run_cli(*_MODEL, *options, "--control-ports", "--param-ports", " tau ") == 0
    text = (tmp_path / "leaky.v").read_text(encoding="utf-8")
    assert re.findall(r"input wire (?:signed \[15:0\] )?(\w+)", text) == [
        "clk",
        "rst",
        "en",
        "P_TAU",
        "I_t",
    ]
    assert run_cli(*_MODEL, *options) == 0
    text = (tmp_path / "leaky.v").read_text(encoding="utf-8")
    assert re.findall(r"input wire (?:signed \[15:0\] )?(\w+)", text) == ["clk", "rst_n", "I_t"]


@pytest.mark.parametrize("ports", [["--control-ports"], ["--param-ports", "tau"]])
@pytest.mark.parametrize(
    "other", [["--testbench"], ["--testbench-current", "0"], ["--adaptive-precision"]]
)
def test_the_command_refuses_companions_of_the_standalone_module(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], ports: list[str], other: list[str]
) -> None:
    """A bench and the adaptive pair drive ``rst_n``, so nothing is written with them."""
    target = tmp_path / "out"
    assert run_cli(*_MODEL, *ports, *other, "-o", str(target)) == 1
    assert "write a module for a wrapper" in capsys.readouterr().out
    assert not target.exists()


def test_live_parameter_must_have_a_representable_default() -> None:
    """A generated driver starts with the declared value of each live port."""
    model = _leaky(gain=128.0)
    with pytest.raises(ValueError, match="parameter gain=128.0 outside signed Q8.8"):
        neuron_ports(model, param_ports=("gain",))
    assert list(neuron_ports(model, 32, 16, param_ports=("gain",)).parameters.values()) == [
        128 << 16
    ]


@pytest.mark.parametrize(
    ("expression", "sentinel"), [("gain * gain", "0.0078125"), ("sin(gain)", "0")]
)
def test_cli_live_divisor_uses_the_port_word(
    tmp_path: Path, expression: str, sentinel: str
) -> None:
    """A fixed zero denominator may be replaced by a live input in a wrapper."""
    args = [
        "compile",
        f"dv/dt = I / ({expression})",
        "--method",
        "map",
        "--control-ports",
        "--data-width",
        str(WIDTH),
        "--fraction",
        str(FRACTION),
        "--module-name",
        "neuron",
        "--params",
        f"gain={sentinel}",
        "-o",
        str(tmp_path),
    ]
    assert run_cli(*args) == 1
    assert not list(tmp_path.iterdir())
    assert run_cli(*args, "--param-ports", " gain ") == 0
    live = (tmp_path / "neuron.v").read_text()
    chosen = EquationNeuron({"v": f"I / ({expression})"}, parameters={"gain": 1.0}, method="map")
    baked = compile_to_verilog(chosen, "neuron", WIDTH, FRACTION, control_ports=True)
    steps = [f"en = 1; drive = {drive};" for drive in (4096, -2048, 512)]
    control = ".rst(reset), .en(en), "
    expected = simulate(tmp_path, _bench(baked, control, steps), baked)
    seen = simulate(tmp_path, _bench(live, control + ".P_GAIN(24'sd4096), ", steps), live)
    assert seen == expected


@pytest.mark.parametrize("options", [(), ("--adaptive-precision",), ("--pipeline", "1")])
def test_cli_zero_sentinel_preserves_outputs(
    tmp_path: Path, options: tuple[str, ...], capsys: pytest.CaptureFixture[str]
) -> None:
    """Reject a hardware zero before overwriting RTL or writing any companion."""
    previous = tmp_path / "neuron.v"
    previous.write_text("previous RTL")
    result = run_cli(
        "compile",
        "dv/dt = I / sqrt(-1)",
        "--method",
        "map",
        "--module-name",
        "neuron",
        "--testbench",
        "--emit-hls",
        *options,
        "-o",
        str(tmp_path),
    )
    assert result == 1
    assert "divisor 'sqrt(-1)' encodes zero" in capsys.readouterr().out
    assert list(tmp_path.iterdir()) == [previous]
    assert previous.read_text() == "previous RTL"
