# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestTestbenchGenerator from former test_equation_compiler.py

"""Check stimulus length, state signals and clock counts in emitted testbenches."""

from __future__ import annotations

from pathlib import Path
import subprocess

import pytest

from sc_neurocore.compiler.equation_compiler import generate_testbench
from sc_neurocore.neurons.equation_builder import (
    EquationNeuron,
    from_equations,
)
from tests.cli_test_support import run_cli
from tools.host_limits import time_limit


class TestTestbenchGenerator:
    """Generating Verilog testbenches."""

    def test_generates_testbench(self) -> None:
        """A testbench module is generated with a dump."""
        neuron = from_equations(
            "dv/dt = -(v - E_L)/tau_m + I/C",
            threshold="v > -50",
            reset="v = -65",
            params=dict(E_L=-65, tau_m=10, C=1),
            init=dict(v=-65),
        )
        tb = generate_testbench(neuron, module_name="test_lif", n_steps=100, input_current=2.0)
        assert "module tb_test_lif" in tb
        assert "endmodule" in tb
        assert "$dumpfile" in tb
        assert "$dumpvars" in tb
        assert "spike_count" in tb
        assert "100" in tb
        assert "v_out" in tb
        assert "uut" in tb

    def test_testbench_multi_variable(self) -> None:
        """The testbench outputs every variable."""
        neuron = EquationNeuron(
            equations={"v": "I - w", "w": "0.01 * v"},
            state={"v": 0.0, "w": 0.0},
            dt=0.1,
        )
        tb = generate_testbench(neuron, module_name="two_var_tb")
        assert "v_out" in tb
        assert "w_out" in tb

    def test_cycles_per_step_scales_run_length(self) -> None:
        """A latency-aware testbench runs n_steps × cycles_per_step clocks for a pipelined DUT."""
        neuron = from_equations(
            "dv/dt = -(v - E_L)/tau_m + I/C",
            threshold="v > -50",
            reset="v = -65",
            params=dict(E_L=-65, tau_m=10, C=1),
            init=dict(v=-65),
        )
        tb1 = generate_testbench(neuron, module_name="lif_p1", n_steps=100, cycles_per_step=1)
        tb3 = generate_testbench(neuron, module_name="lif_p3", n_steps=100, cycles_per_step=3)
        assert "repeat (100)" in tb1
        assert "repeat (300)" in tb3
        assert "spikes in 300 cycles" in tb3

    def test_cycles_per_step_must_be_positive(self) -> None:
        """cycles_per_step below 1 is rejected rather than emitting a zero-length run."""
        neuron = EquationNeuron(equations={"v": "I"}, state={"v": 0.0}, dt=0.1)
        with pytest.raises(ValueError, match="cycles_per_step must be >= 1"):
            generate_testbench(neuron, module_name="bad", cycles_per_step=0)


def _simulate(directory: Path) -> str:
    """Elaborate both CLI products, rejecting any port padding or truncation."""
    compile_result = subprocess.run(
        ["iverilog", "-g2012", "-s", "tb_probe", "-o", "sim", "probe.v", "tb_probe.v"],
        cwd=directory,
        capture_output=True,
        text=True,
        check=True,
        timeout=time_limit(30),
    )
    assert not compile_result.stderr, compile_result.stderr
    return subprocess.run(
        ["vvp", "sim"],
        cwd=directory,
        capture_output=True,
        text=True,
        check=True,
        timeout=time_limit(30),
    ).stdout


@pytest.mark.parametrize(
    ("options", "clocks", "fraction", "word_format"),
    [
        ((), 200, 8, "Q8.8"),
        (("--data-width", "24", "--fraction", "12"), 200, 12, "Q12.12"),
        (("--pipeline", "1"), 600, 8, "Q8.8"),
        (("--pipeline-points", "_mul0"), 400, 8, "Q8.8"),
        (("--adaptive-precision",), 200, 16, "Q16.16"),
        (("--adaptive-precision", "--hp-width", "24", "--hp-frac", "10"), 200, 10, "Q14.10"),
        (("--adaptive-precision", "--hp-precision", "Q20.12"), 200, 12, "Q20.12"),
    ],
)
def test_cli_counts_first_spike_and_exactly_two_hundred_updates(
    tmp_path: Path,
    options: tuple[str, ...],
    clocks: int,
    fraction: int,
    word_format: str,
) -> None:
    """Spike on steps 1, 4, ..., 199 and integrate once more to reach 0.5."""
    assert (
        run_cli(
            "compile",
            "dv/dt = I * 0.5",
            "--init",
            "v=1",
            "--threshold",
            "v >= 1.5",
            "--reset",
            "v = 0",
            "--module-name",
            "probe",
            "--testbench",
            *options,
            "-o",
            str(tmp_path),
        )
        == 0
    )
    result = _simulate(tmp_path)
    assert f"Simulation complete: 67 spikes in {clocks} cycles" in result
    assert f"Final v = {1 << (fraction - 1)} ({word_format})" in result


def test_cli_drives_signed_block_mantissa_without_wrapping(tmp_path: Path) -> None:
    """The HP block mantissa is Q1.15, even when the numeric fallback says Q16.16."""
    options = (
        "compile",
        "dv/dt = I",
        "--method",
        "map",
        "--module-name",
        "probe",
        "--adaptive-precision",
        "--lp-precision",
        "Q4.4",
        "--hp-precision",
        "BFP16E3X32",
        "--testbench",
        "-o",
        str(tmp_path),
    )
    assert run_cli(*options) == 1
    assert not list(tmp_path.iterdir())
    assert run_cli(*options, "--testbench-current", "-0.5") == 0
    assert "Final v = -16384 (Q1.15)" in _simulate(tmp_path)


@pytest.mark.parametrize("current", [-129.0, 128.0, float("nan"), float("inf")])
def test_invalid_stimulus_never_produces_a_wrapped_literal(current: float) -> None:
    """An invalid signed input must fail before writing an incorrect stimulus."""
    with pytest.raises(ValueError, match="input_current"):
        generate_testbench(EquationNeuron(equations={"v": "I"}), input_current=current)


def test_cli_current_alone_generates_a_bench_at_the_negative_endpoint(tmp_path: Path) -> None:
    """Q1.15 represents -1 exactly even though it cannot represent +1."""
    assert (
        run_cli(
            "compile",
            "dv/dt = I",
            "--method",
            "map",
            "--module-name",
            "probe",
            "--fraction",
            "15",
            "--testbench-current",
            "-1",
            "-o",
            str(tmp_path),
        )
        == 0
    )
    assert "Final v = -32768 (Q1.15)" in _simulate(tmp_path)


def test_wide_stimulus_uses_the_exact_signed_bound() -> None:
    """A float-rounded upper bound must never admit positive one into Q1.63."""
    with pytest.raises(ValueError, match="input_current"):
        generate_testbench(EquationNeuron(equations={"v": "I"}), data_width=64, fraction=63)


@pytest.mark.parametrize("steps", [0, -1, True])
def test_step_count_must_be_a_positive_integer(steps: int) -> None:
    """Reject empty runs and invalid Verilog repeat counts."""
    with pytest.raises(ValueError, match="n_steps"):
        generate_testbench(EquationNeuron(equations={"v": "I"}), n_steps=steps)


@pytest.mark.parametrize(
    ("mode", "fraction"),
    [
        ((), 8),
        (("--pipeline", "auto"), 8),
        (("--pipeline", "2"), 8),
        (("--pipeline-points", "_dt_mul_v"), 8),
        (("--adaptive-precision",), 16),
    ],
)
def test_coupled_cli_updates_and_resets(
    tmp_path: Path, mode: tuple[str, ...], fraction: int
) -> None:
    """Step 200 spikes. The second reset must read both integrated states before writeback."""
    model = from_equations(
        "dv/dt = I",
        "du/dt = v - u",
        threshold="v >= 3",
        reset="v = 0; u = u + v",
        init={"v": 1, "u": 0},
        dt=1.0,
    )
    spikes = sum(model.step(1.0) for _ in range(200))
    assert spikes == 67 and model.state == {"v": 0, "u": 5}
    assert (
        run_cli(
            "compile",
            "dv/dt = I; du/dt = v - u",
            "--threshold",
            "v >= 3",
            "--reset",
            "v = 0; u = u + v",
            "--init",
            "v=1,u=0",
            "--module-name",
            "probe",
            "--testbench",
            *mode,
            "-o",
            str(tmp_path),
        )
        == 0
    )
    result = _simulate(tmp_path)
    assert "Simulation complete: 67 spikes in " in result
    for name, value in model.state.items():
        assert f"Final {name} = {int(value * (1 << fraction))} (" in result
