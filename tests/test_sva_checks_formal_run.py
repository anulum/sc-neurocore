# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The generated checks of a neuron, read and decided by formal tools

"""The checks that ``generate_sva`` writes are decided by the tools that read them."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from typing import Literal

import pytest

from sc_neurocore.compiler.equation_compiler import compile_to_verilog
from sc_neurocore.compiler.sby_formal import generate_sby_script
from sc_neurocore.compiler.static_analysis import generate_sva
from sc_neurocore.neurons.equation_builder import EquationNeuron, from_equations
from tools.host_limits import time_limit

needs_solver = pytest.mark.skipif(
    not (shutil.which("sby") and shutil.which("yices-smt2")),
    reason="SymbiYosys or Yices is not installed",
)
needs_verilator = pytest.mark.skipif(
    shutil.which("verilator") is None, reason="Verilator is not installed"
)


def leaky() -> EquationNeuron:
    """Return a leaky neuron that spikes above -50 and restarts at -65."""
    return from_equations(
        "dv/dt = -(v - E_L)/tau_m + I/C",
        threshold="v > -50",
        reset="v = -65",
        params={"E_L": -65, "tau_m": 10, "C": 1},
        init={"v": -65},
    )


def doubling() -> EquationNeuron:
    """Return a discrete map whose next state is twice the state plus the input."""
    return from_equations(
        "dv/dt = v + v + I", threshold="v > 50", reset="v = 0", init={"v": 1}, method="map"
    )


def decide(
    directory: Path,
    neuron: EquationNeuron,
    mode: Literal["bmc", "prove", "cover"],
    bounds: dict[str, tuple[float, float]] | None = None,
    raw_width: int | None = None,
) -> tuple[str, set[str]]:
    """Run the generated job and return its verdict with the checks that it names.

    Parameters
    ----------
    directory : Path
        Folder for the neuron, its checks and the job.
    neuron : EquationNeuron
        Neuron to compile.
    mode : Literal["bmc", "prove", "cover"]
        Mode of the job.
    bounds : dict[str, tuple[float, float]] | None, default=None
        Bounds of the inputs as codes.
    raw_width : int | None, default=None
        Width of the next state before it is fitted to the word.

    Returns
    -------
    tuple[str, set[str]]
        ``PASS``, ``FAIL`` or ``ERROR``, and the names of the failed assertions or, in the
        mode ``cover``, of the statements that were reached.
    """
    checks = generate_sva(
        list(neuron.equations), input_bounds=bounds, module_name="dut", raw_width=raw_width
    )
    circuit = compile_to_verilog(neuron, module_name="dut")
    job = generate_sby_script("dut", depth=20, mode=mode, engine="yices")
    for name, text in (("dut.v", circuit), ("dut_sva.sv", checks), ("dut.sby", job)):
        (directory / name).write_text(text, encoding="utf-8")
    run = subprocess.run(
        ["sby", "-f", "dut.sby"],
        cwd=directory,
        capture_output=True,
        text=True,
        check=False,
        timeout=time_limit(120),
    )
    verdict = re.search(r"DONE \((\w+)", run.stdout)
    assert verdict is not None, run.stdout + run.stderr
    named = re.findall(r"(?:failed assertion|reached cover statement) \S+\.(\w+) at", run.stdout)
    return verdict[1], set(named)


@needs_solver
def test_a_bounded_input_never_overflows_the_state(tmp_path: Path) -> None:
    """With an input from 0 to 20 the update fits the word in every reachable state."""
    assert decide(tmp_path, leaky(), "prove", {"I_t": (0, 5120)}) == ("PASS", set())


@needs_solver
def test_an_unbounded_input_breaks_the_overflow_check(tmp_path: Path) -> None:
    """Without a bound the solver finds inputs that drive the update out of the word."""
    assert decide(tmp_path, leaky(), "bmc") == ("FAIL", {"a_no_overflow_v"})


@needs_solver
def test_the_spike_and_its_absence_are_reached(tmp_path: Path) -> None:
    """The cover statements are reached inside the assumed bounds of the input."""
    verdict, reached = decide(tmp_path, leaky(), "cover", {"I_t": (0, 5120)})
    assert verdict == "PASS"
    assert reached == {"c_spike_reachable", "c_no_spike", "c_v_nonzero"}


@needs_solver
def test_an_input_too_weak_for_a_spike_leaves_the_cover_unreached(tmp_path: Path) -> None:
    """An input of at most one keeps the state below -55, so no spike can be covered."""
    verdict, reached = decide(tmp_path, leaky(), "cover", {"I_t": (0, 256)})
    assert verdict == "FAIL"
    assert reached == {"c_no_spike", "c_v_nonzero"}


@needs_solver
def test_a_discrete_map_is_checked_at_the_width_of_its_update(tmp_path: Path) -> None:
    """Twice a state of at most 50 leaves room for an input of 27 and none for 28."""
    room: dict[str, tuple[float, float]] = {"I_t": (0, 27 * 256)}
    assert decide(tmp_path, doubling(), "bmc", room, raw_width=32) == ("PASS", set())
    more: dict[str, tuple[float, float]] = {"I_t": (0, 28 * 256)}
    failed = decide(tmp_path, doubling(), "bmc", more, raw_width=32)
    assert failed == ("FAIL", {"a_no_overflow_v"})


@needs_verilator
@pytest.mark.parametrize(
    "bounds", [None, {"I_t": (-32768.0, 25600.0)}, {"I_t": (-1000.0, 32767.0)}]
)
def test_a_simulator_reads_the_checks_and_binds_them(
    tmp_path: Path, bounds: dict[str, tuple[float, float]] | None
) -> None:
    """Verilator accepts the file, negative codes included, and attaches the checks."""
    circuit = compile_to_verilog(leaky(), module_name="dut")
    (tmp_path / "dut.v").write_text(circuit, encoding="utf-8")
    checks = generate_sva(["v"], input_bounds=bounds, module_name="dut")
    (tmp_path / "dut_sva.sv").write_text(checks, encoding="utf-8")
    run = subprocess.run(
        [
            *("verilator", "--lint-only", "--assert", "-Wno-fatal", "-Wall"),
            *("--top-module", "dut", "dut.v", "dut_sva.sv"),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        timeout=time_limit(60),
    )
    assert run.returncode == 0, run.stderr
    assert "%Error" not in run.stderr
    assert "WIDTH" not in "".join(re.findall(r"%Warning-(\w+): dut_sva", run.stderr))
    # The neuron resets at once and its checks at the clock: Verilator remarks on the two
    # uses of one net, which it can see only where the checks are attached to the neuron.
    assert re.search(r"Warning-SYNCASYNCNET: dut\.v.*?dut_sva\.sv", run.stderr, re.DOTALL)


def test_every_input_with_bounds_becomes_a_port() -> None:
    """A second input is declared, assumed and connected like the current."""
    checks = generate_sva(["v"], input_bounds={"g_ex": (0, 256), "I_t": (-5, 5)}, module_name="dut")
    assert checks.count("    input wire signed [15:0] g_ex,") == 1
    assert checks.count("    input wire signed [15:0] g_ex\n") == 1
    assert checks.count(".g_ex(g_ex)") == 3
    assert "m_g_ex_bound: assume (g_ex >= 16'sd0 && g_ex <= 16'sd256);" in checks
    assert "m_I_t_bound: assume (I_t >= -16'sd5 && I_t <= 16'sd5);" in checks


def test_an_unsigned_format_is_compared_without_a_sign() -> None:
    """An unsigned update fits when it lies between zero and the largest code."""
    checks = generate_sva(["v"], signed=False, input_bounds={"I_t": (3, 40)}, module_name="dut")
    assert "signed" not in checks.replace("unsigned", "")
    assert "a_no_overflow_v: assert (v_raw <= 17'd65535);" in checks
    assert "m_I_t_bound: assume (I_t >= 16'd3 && I_t <= 16'd40);" in checks


@pytest.mark.parametrize(
    "bounds", [(5, -5), (-32769, 0), (0, 32768), (0.5, 1), (0, 1.5), (float("nan"), 1)]
)
def test_bounds_that_are_no_codes_of_the_word_are_refused(bounds: tuple[float, float]) -> None:
    """Turned, fractional, undefined or oversized bounds would assume something else."""
    with pytest.raises(ValueError, match="bounds of input 'I_t' must be two whole codes"):
        generate_sva(["v"], input_bounds={"I_t": bounds})


@pytest.mark.parametrize(
    ("states", "inputs", "module"),
    [(["v;"], {}, "dut"), (["v"], {"I t": (0, 1)}, "dut"), (["v"], {}, "dut endmodule")],
)
def test_a_name_that_is_no_identifier_is_refused(
    states: list[str], inputs: dict[str, tuple[float, float]], module: str
) -> None:
    """No name can add text of its own to the generated file."""
    with pytest.raises(ValueError, match="A hardware name has"):
        generate_sva(states, input_bounds=inputs, module_name=module)
