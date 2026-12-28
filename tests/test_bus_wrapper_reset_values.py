# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Parameter registers after a bus reset

"""Drive compiled neurons whose bus registers start with the parameters of the model."""

from __future__ import annotations

from pathlib import Path

import pytest

from sc_neurocore.compiler.neuron_ports import neuron_ports
from sc_neurocore.hdl_gen.bus_interface import BusProtocol, generate_bus_wrapper
from sc_neurocore.neurons.equation_builder import EquationNeuron, from_equations
from tests.bus_rtl_support import WrappedNeuron
from tests.neuron_rtl_support import needs_icarus

NAMES = ("rest", "tau", "gain")
CONTROL, CURRENT, COUNT, REST, TAU, GAIN = range(0, 24, 4)
ENABLE, RESET = 1, 2
BUSES = pytest.mark.parametrize("bus", ["axi_lite", "wishbone"])


def _leaky() -> EquationNeuron:
    """Return a leaky neuron with a negative, a whole and a broken parameter."""
    return from_equations(
        "dv/dt = -(v - rest)/tau + gain*I",
        threshold="v > 1",
        reset="v = rest",
        params={"rest": -0.25, "tau": 4.0, "gain": 1.5},
        init={"v": 0.0},
        dt=0.25,
    )


@needs_icarus
@BUSES
@pytest.mark.parametrize(("data_width", "fraction"), [(16, 8), (18, 9), (32, 16)])
def test_a_neuron_runs_its_model_when_software_only_enables_it(
    tmp_path: Path, bus: BusProtocol, data_width: int, fraction: int
) -> None:
    """The registers hold the words of the model after the reset of the bus."""
    model = _leaky()
    with WrappedNeuron(
        tmp_path, model, model, NAMES, data_width, fraction, bus, loaded=True
    ) as cell:
        words = [cell.read(address) for address in (REST, TAU, GAIN)]
        assert words == list(cell.ports.parameters.values())
        cell.write(CURRENT, 3 << (fraction - 1))
        cell.write(CONTROL, ENABLE)
        seen = cell.wait(clocks=200)
    assert (seen.differences, seen.steps > 200, seen.spikes > 20) == (0, True, True)


@needs_icarus
@BUSES
def test_software_changes_a_value_and_only_the_bus_reset_brings_it_back(
    tmp_path: Path, bus: BusProtocol
) -> None:
    """The reset bit of the control register stops the neuron and keeps the parameters."""
    model = _leaky()
    with WrappedNeuron(tmp_path, model, model, NAMES, bus=bus, loaded=True) as cell:
        first = [cell.read(address) for address in (REST, TAU, GAIN)]
        cell.write(TAU, 8 << 9)
        cell.write(CURRENT, 5)
        cell.write(CONTROL, RESET)
        kept = [cell.read(address) for address in (CURRENT, REST, TAU, GAIN)]
        assert kept == [5, first[0], 8 << 9, first[2]]
        cell.reset_bus()
        assert [cell.read(address) for address in (CONTROL, CURRENT, COUNT)] == [0, 0, 0]
        assert [cell.read(address) for address in (REST, TAU, GAIN)] == first


@needs_icarus
@BUSES
def test_a_parameter_that_is_not_named_starts_at_zero(tmp_path: Path, bus: BusProtocol) -> None:
    """Without reset values software has to write every parameter first."""
    model = _leaky()
    with WrappedNeuron(tmp_path, model, model, NAMES, bus=bus) as cell:
        assert [cell.read(address) for address in (REST, TAU, GAIN)] == [0, 0, 0]


@BUSES
def test_only_the_named_registers_differ_from_a_wrapper_without_values(bus: BusProtocol) -> None:
    """Zero is written as before, and no other line of the wrapper changes."""
    widths = {"P_A": 16, "P_B": 12, "P_C": 1}
    plain = generate_bus_wrapper("leaky", widths, bus=bus).splitlines()
    given = {"P_B": (1 << 12) - 1, "P_A": 0, "P_C": 1}
    loaded = generate_bus_wrapper("leaky", widths, bus=bus, reset_values=given).splitlines()
    changed = [new.strip() for old, new in zip(plain, loaded, strict=True) if old != new]
    assert changed == ["reg_p_b <= 12'd4095;", "reg_p_c <= 1'd1;"]


@BUSES
@pytest.mark.parametrize(
    ("given", "reason"),
    [
        ({"P_A": 1, "P_D": 1, "B": 2}, r"names no parameter of the wrapper: \['B', 'P_D'\]"),
        ({"P_A": 1 << 12}, "'P_A' must be a word of 12 bits"),
        ({"P_A": -1}, "'P_A' must be a word of 12 bits"),
        ({"P_A": 1.0}, "'P_A' must be an integer"),
        ({"P_A": True}, "'P_A' must be an integer"),
    ],
)
def test_a_value_that_no_register_can_hold_is_refused(
    bus: BusProtocol, given: dict[str, int], reason: str
) -> None:
    """An unknown name, a wider or negative word and a number that is no word are named."""
    with pytest.raises(ValueError, match=reason):
        generate_bus_wrapper("leaky", {"P_A": 12}, bus=bus, reset_values=given)


def test_the_words_of_the_port_contract_are_reset_values() -> None:
    """What the compiler says about its module goes to the wrapper as it is."""
    ports = neuron_ports(_leaky(), 18, 9, param_ports=NAMES)
    text = generate_bus_wrapper(
        "leaky", ports.parameter_widths, data_width=18, reset_values=ports.parameters
    )
    for name, word in {"rest": (1 << 18) - 128, "tau": 2048, "gain": 768}.items():
        assert f"reg_p_{name} <= 18'd{word};" in text
