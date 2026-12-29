# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — generated drivers on a simulated neuron
"""Every generated driver starts, resets and reads a neuron that Icarus simulates."""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from fractions import Fraction
from functools import partial
from pathlib import Path

import pytest

from sc_neurocore.compiler.deployment import generate_host_driver, generate_riscv_driver
from sc_neurocore.hdl_gen.bus_interface import BusProtocol
from sc_neurocore.neurons.equation_builder import EquationNeuron, from_equations
from tests.bus_rtl_support import WrappedNeuron
from tests.driver_support import needs_cc, python_driver, run_c
from tests.neuron_rtl_support import needs_icarus

WIDTH, FRACTION = 18, 9
Step = tuple[str] | tuple[str, float]
NAMES = ("rest", "tau", "gain")
_HOST = partial(generate_host_driver, base_address=0, data_width=WIDTH, fraction=FRACTION)
_CORE = partial(generate_riscv_driver, base_address=0, data_width=WIDTH, fraction=FRACTION)


def _leaky(rest: float, tau: float, gain: float) -> EquationNeuron:
    """Return a leaky neuron that starts at zero."""
    return from_equations(
        "dv/dt = -(v - rest)/tau + gain*I",
        threshold="v > 1",
        reset="v = rest",
        params={"rest": rest, "tau": tau, "gain": gain},
        init={"v": 0.0},
        dt=0.25,
    )


def _python(directory: Path, cell: WrappedNeuron, steps: list[Step]) -> list[int]:
    """Take the steps in Python: 0 or -1 for each value, then the counts as they are read."""
    driver = python_driver(_HOST("membrane", cell.ports.parameter_widths), cell)
    answers = []
    for name, *values in steps:
        if name == "wait":
            cell.wait(clocks=int(values[0]))
        elif name == "get_spikes":
            answers.append(driver.get_spike_count())
        elif not values:
            getattr(driver, name)()
        else:
            try:
                getattr(driver, name)(*values)
                answers.append(0)
            except ValueError as error:
                assert "does not fit 18 bits with 9 fraction bits" in str(error)
                answers.append(-1)
    return answers


def _program(directory: Path, cell: WrappedNeuron, header: str, steps: list[Step]) -> list[int]:
    """Take the steps in a C program with ``header``."""
    statements = []
    for name, *values in steps:
        if name == "wait":
            statements.append(f"transfer('t', 0, {int(values[0])});")
        elif name == "get_spikes":
            statements.append("SHOW(membrane_get_spikes());")
        elif not values:
            statements.append(f"membrane_{name}();")
        else:
            value = {math.inf: "INFINITY", -math.inf: "-INFINITY"}.get(values[0], repr(values[0]))
            statements.append(f"SHOW(membrane_{name}({value.replace('nan', 'NAN')}));")
    return run_c(directory, cell, header, statements)


def _c(directory: Path, cell: WrappedNeuron, steps: list[Step]) -> list[int]:
    """Take the steps in C with the header of the host driver."""
    header = _HOST("membrane", cell.ports.parameter_widths, language="c")
    return _program(directory, cell, header, steps)


def _riscv(directory: Path, cell: WrappedNeuron, steps: list[Step]) -> list[int]:
    """Take the steps in C with the header for a RISC-V core and a bus of its own."""
    return _program(directory, cell, _CORE("membrane", dict.fromkeys(NAMES, WIDTH)), steps)


Driver = Callable[[Path, WrappedNeuron, list[Step]], list[int]]
_DRIVERS = [pytest.param(_python), pytest.param(_c, marks=needs_cc)]
_DRIVERS.append(pytest.param(_riscv, marks=needs_cc))
_PARAMETERS: list[Step] = [("set_rest", 0.25), ("set_tau", 4.0), ("set_gain", 2.0)]


@needs_icarus
@pytest.mark.parametrize("bus", ["axi_lite", "wishbone"])
@pytest.mark.parametrize("take", _DRIVERS)
def test_the_start_of_the_guide_runs_the_model_with_its_parameters(
    tmp_path: Path, take: Driver, bus: BusProtocol
) -> None:
    """After reset, parameters and enable the neuron fires as the standalone module does."""
    model = _leaky(0.25, 4.0, 2.0)
    steps = [("reset",), *_PARAMETERS, ("enable",), ("set_current", 1.5), ("wait", 200)]
    with WrappedNeuron(tmp_path, model, model, NAMES, WIDTH, FRACTION, bus) as cell:
        *accepted, count = take(tmp_path, cell, [*steps, ("get_spikes",)])
        seen = cell.wait(clocks=0)
    assert seen.steps > 200
    assert (accepted, seen.differences) == ([0, 0, 0, 0], 0)
    assert 20 < count <= seen.spikes <= count + 2


@needs_icarus
@pytest.mark.parametrize("take", _DRIVERS)
def test_a_reset_leaves_the_neuron_at_its_start_until_it_is_enabled(
    tmp_path: Path, take: Driver
) -> None:
    """A running neuron returns to its first state, counts from zero and waits."""
    model = _leaky(0.25, 4.0, 2.0)
    running = [*_PARAMETERS, ("set_current", 1.5), ("enable",), ("wait", 50), ("get_spikes",)]
    with WrappedNeuron(tmp_path, model, model, NAMES, WIDTH, FRACTION) as cell:
        answers = take(tmp_path, cell, [*running, ("reset",), ("wait", 50), ("get_spikes",)])
        stopped = cell.wait(clocks=0)
        assert cell.wait(clocks=20) == stopped
        # Neither held in reset nor enabled: the control register is clear.
        assert cell.read(0) == 0
    assert answers[-2] > 5
    assert (answers[-1], stopped.state, stopped.differences) == (0, 0, 0)


def _word(value: float) -> int:
    """Return the nearest word, the even one of two equally near, as a register keeps it."""
    return round(Fraction(value) * (1 << FRACTION)) % (1 << 32)


@needs_icarus
@pytest.mark.parametrize("take", _DRIVERS)
def test_a_value_reaches_its_register_as_the_nearest_word(tmp_path: Path, take: Driver) -> None:
    """Random values, ties and both ends of the format arrive as the compiler encodes them."""
    draw = random.Random(5)
    step, top = 2.0**-FRACTION, 2.0 ** (WIDTH - 1 - FRACTION)
    values = [draw.uniform(-top, top - step) for _ in range(30)]
    values += [(k + 0.5) * step for k in (-3, -2, -1, 0, 1, 2)]
    values += [top - step, top - 0.6 * step, -top, -top - 0.5 * step, 0.1, -0.1]
    model = _leaky(0.25, 4.0, 2.0)
    with WrappedNeuron(tmp_path, model, model, NAMES, WIDTH, FRACTION) as cell:
        registers = (("set_current", 4), ("set_rest", 12), ("set_tau", 16), ("set_gain", 20))
        for start in range(0, len(values), len(registers)):
            chosen = list(zip(registers, values[start:], strict=False))
            steps: list[Step] = [(name, value) for (name, _), value in chosen]
            assert take(tmp_path, cell, steps) == [0] * len(chosen)
            for (_, address), value in chosen:
                assert cell.read(address) == _word(value)


@needs_icarus
@pytest.mark.parametrize("take", _DRIVERS)
def test_a_value_outside_the_format_is_refused(tmp_path: Path, take: Driver) -> None:
    """Nothing is written for a value that has no word; the register keeps the former one."""
    step, top = 2.0**-FRACTION, 2.0 ** (WIDTH - 1 - FRACTION)
    values = [top, top - 0.5 * step, -top - 0.6 * step, 1e300, math.inf, -math.inf, math.nan]
    model = _leaky(0.25, 4.0, 2.0)
    with WrappedNeuron(tmp_path, model, model, NAMES, WIDTH, FRACTION) as cell:
        for name, address in (("set_current", 4), ("set_tau", 16)):
            refused: list[Step] = [(name, value) for value in values]
            assert take(tmp_path, cell, [(name, 1.5), *refused]) == [0] + [-1] * len(values)
            assert cell.read(address) == _word(1.5)


@pytest.mark.parametrize("value", [-65.0, -0.001953125, 0.0, 255.998046875, -256.0])
def test_the_python_driver_reads_a_register_as_its_value(tmp_path: Path, value: float) -> None:
    """A negative word comes back negative, from its encoding, the register and its bits alone."""
    model = _leaky(0.25, 4.0, 2.0)
    with WrappedNeuron(tmp_path, model, model, NAMES, WIDTH, FRACTION) as cell:
        driver = python_driver(_HOST("membrane", {"rest": WIDTH}), cell)
        driver.set_rest(value)
        assert driver.decode_q(cell.read(12)) == value
        assert driver.decode_q(driver.encode_q(value)) == value
        assert driver.decode_q(cell.read(12) & ((1 << WIDTH) - 1)) == value


@pytest.mark.parametrize("generate", [generate_host_driver, generate_riscv_driver])
@pytest.mark.parametrize(
    ("params", "options", "reason"),
    [
        ({}, {"data_width": 33}, r"data_width 33 is outside the supported range \[1, 32\]"),
        ({}, {"data_width": 0, "fraction": 0}, "data_width 0 is outside"),
        ({}, {"data_width": 16, "fraction": 16}, "0 <= fraction < data_width"),
        ({}, {"fraction": -1}, "0 <= fraction < data_width"),
        ({}, {"base_address": -1}, "base_address -1 must be non-negative"),
        ({"tau": 0}, {}, "parameter 'tau' width 0 is outside"),
        ({"tau": 33}, {}, "parameter 'tau' width 33 is outside"),
    ],
)
def test_a_format_that_no_register_carries_is_refused(
    generate: Callable[..., str], params: dict[str, int], options: dict[str, int], reason: str
) -> None:
    """A driver writes 32-bit registers, so a wider word has none."""
    with pytest.raises(ValueError, match=reason):
        generate("membrane", params, **options)


@needs_icarus
@needs_cc
def test_a_parameter_has_the_range_of_its_own_width(tmp_path: Path) -> None:
    """The width of the parameter decides what fits, not the width of the neuron."""
    model = _leaky(0.25, 4.0, 2.0)
    highest = 4.0 - 2.0**-FRACTION
    with WrappedNeuron(tmp_path, model, model, NAMES, WIDTH, FRACTION) as cell:
        driver = python_driver(_HOST("membrane", {"rest": 12}), cell)
        driver.set_rest(highest)
        with pytest.raises(ValueError, match=r"4\.0 does not fit 12 bits"):
            driver.set_rest(4.0)
        driver.set_current(4.0)
        assert [cell.read(4), cell.read(12)] == [_word(4.0), _word(highest)]
        for header in (
            _HOST("membrane", {"rest": 12}, language="c"),
            _CORE("membrane", {"rest": 12}),
        ):
            cell.write(12, 0)
            body = [f"SHOW(membrane_set_rest({value}));" for value in (highest, 4.0)]
            assert run_c(tmp_path, cell, header, body) == [0, -1]
            assert cell.read(12) == _word(highest)


@needs_icarus
@needs_cc
def test_a_format_without_fraction_bits_takes_whole_numbers(tmp_path: Path) -> None:
    """The nearest whole number is written, the even one of two."""
    model = _leaky(0.25, 4.0, 2.0)
    with WrappedNeuron(tmp_path, model, model, NAMES, WIDTH, FRACTION) as cell:
        driver = python_driver(_HOST("membrane", {"rest": WIDTH}, fraction=0), cell)
        for value, word in ((2.5, 2), (3.5, 4), (6.75, 7)):
            driver.set_rest(value)
            assert cell.read(12) == word
        header = _CORE("membrane", {"rest": WIDTH}, fraction=0)
        assert run_c(tmp_path, cell, header, ["SHOW(membrane_set_rest(3.5));"]) == [0]
        assert cell.read(12) == 4


def test_the_guide_lists_the_header_that_is_generated() -> None:
    """The listing of the RISC-V guide is the text of the generator for its example."""
    guide = Path(__file__).parents[1] / "docs" / "guides" / "riscv_integration.md"
    _, _, example = guide.read_text(encoding="utf-8").partition("### 6.1 Bare-Metal Driver Example")
    listing = example.split("```c\n", 1)[1].split("```", 1)[0]
    assert listing == generate_riscv_driver("sc_lif", {"E_L": 16, "tau_m": 16, "C": 16})


@needs_icarus
@needs_cc
@pytest.mark.parametrize("target", ["python", "c", "riscv"])
@pytest.mark.parametrize(
    "width,fraction", [(1, FRACTION), (2, FRACTION), (3, FRACTION), (4, FRACTION), (32, 31)]
)
def test_register_rounding_at_both_limits(
    tmp_path: Path, target: str, width: int, fraction: int
) -> None:
    """Check quarter steps on small registers and binary64 neighbours at both rounding ties."""
    model = EquationNeuron({"v": "I + rest"}, parameters={"rest": 0.0}, method="map")
    step = 2.0**-fraction
    limit = 1 << (width - 1)
    low, high = (-limit - 0.5) * step, (limit - 0.5) * step
    values = [
        -step,
        low,
        math.nextafter(low, 0.0),
        math.nextafter(low, -math.inf),
        (limit - 1) * step,
        high,
        math.nextafter(high, math.inf),
        math.nextafter(high, 0.0),
        -0.5 * step,
    ]
    if width <= 4:
        edge = 4 * (limit + 1)
        values.extend(quarter * step / 4 for quarter in range(-edge, edge + 1))
    params = {"rest": width}
    data_width = max(WIDTH, width)
    with WrappedNeuron(tmp_path, model, model, ("rest",), data_width, fraction) as cell:
        observed: list[int] = []
        if target == "python":
            source = _HOST("membrane", params, data_width=data_width, fraction=fraction)
            driver = python_driver(source, cell)
            for value in values:
                try:
                    driver.set_rest(value)
                except ValueError:
                    observed.append(-1)
                else:
                    observed.append(0)
                observed.append(cell.read(12))
        else:
            header = (
                _HOST("membrane", params, language="c", data_width=data_width, fraction=fraction)
                if target == "c"
                else _CORE("membrane", params, data_width=data_width, fraction=fraction)
            )
            body = [
                f"SHOW(membrane_set_rest({value.hex()})); SHOW(mmio_read(12));" for value in values
            ]
            observed = run_c(tmp_path, cell, header, body)
        expected: list[int] = []
        register = 0
        for value in values:
            word = round(Fraction(value) * (1 << fraction))
            fits = -limit <= word < limit
            if fits:
                register = word % (1 << 32)
            expected.extend((0 if fits else -1, register))
        assert observed == expected


@needs_icarus
@needs_cc
@pytest.mark.parametrize("width", [25, 26, 32])
def test_riscv_sensor_current_preserves_last_word(tmp_path: Path, width: int) -> None:
    """The sensor sample type must carry the highest legal code to the bus."""
    fraction = 16
    maximum = (1 << (width - 1)) - 1
    model = _leaky(0.25, 4.0, 2.0)
    header = _CORE("membrane", dict.fromkeys(NAMES, width), data_width=width, fraction=fraction)
    high = (maximum / (1 << fraction)).hex()
    reader = "membrane_read_current_wide" if width > 25 else "membrane_read_current"
    sample_type = "double" if width > 25 else "float"
    board = f"{sample_type} {reader}(void) {{ return {high}; }}"
    body = [f"SHOW(membrane_set_current({reader}()));", "SHOW(mmio_read(4));"]
    with WrappedNeuron(tmp_path, model, model, NAMES, width, fraction) as cell:
        assert run_c(tmp_path, cell, header, body, board_source=board) == [0, maximum]
        if width > 25:
            legacy = "float membrane_read_current(void) { return -1.5f; }"
            expected = (-3 << (fraction - 1)) % (1 << 32)
            assert run_c(tmp_path, cell, header, body, board_source=legacy) == [0, expected]


@pytest.mark.parametrize("width", [25, 26, 32])
def test_sensor_current_type_reaches_both_rtos_loops(width: int) -> None:
    """Both task templates must carry the selected sample without narrowing."""
    reader = "membrane_read_current_wide" if width > 25 else "membrane_read_current"
    sample_type = "double" if width > 25 else "float"
    freertos = _CORE("membrane", {}, data_width=width, fraction=16, rtos="freertos")
    zephyr = _CORE("membrane", {}, data_width=width, fraction=16, rtos="zephyr")
    assert f"{sample_type} I = {reader}();" in freertos
    assert "membrane_set_current(I);" in freertos
    assert f"membrane_set_current({reader}());" in zephyr
