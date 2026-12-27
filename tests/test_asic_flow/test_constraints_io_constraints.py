# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of how places for the pins are stated

"""State places for the pins of a design, and refuse what cannot be a place.

``test_pins_with_openroad.py`` runs the script itself.
"""

from __future__ import annotations

import pytest

from sc_neurocore.asic_flow.asic_flow import (
    DesignParams,
    IOConstraintGenerator,
    IOPin,
    PDKConfig,
    PDKType,
)


def test_signals_take_the_sides_in_turn() -> None:
    """Without a design, go 10 um further for each signal, on the layers of SKY130."""
    pins = IOConstraintGenerator.auto_assign(["a", "b", "c", "d", "e"])

    assert pins == [
        IOPin("a", "", "N", 0.0, "met2"),
        IOPin("b", "", "S", 10.0, "met2"),
        IOPin("c", "", "E", 20.0, "met3"),
        IOPin("d", "", "W", 30.0, "met3"),
        IOPin("e", "", "N", 40.0, "met2"),
    ]


def test_signals_share_each_side_of_the_die_evenly() -> None:
    """Leave the same gap between the pins of a side and to its corners."""
    design = DesignParams(die_area_um=(10, 10, 130, 90), core_area_um=(20, 20, 120, 80))
    pdk = PDKConfig.from_pdk_type(PDKType.GF180MCU)

    pins = IOConstraintGenerator.auto_assign(["a", "b", "c", "d", "e"], "NW", design, pdk)

    assert [(pin.side, pin.offset_um, pin.layer) for pin in pins] == [
        ("N", 30.0, "Metal2"),
        ("W", pytest.approx(80 / 3), "Metal3"),
        ("N", 60.0, "Metal2"),
        ("W", pytest.approx(160 / 3), "Metal3"),
        ("N", 90.0, "Metal2"),
    ]


@pytest.mark.parametrize("sides", ["", "NX", "n"])
def test_other_sides_are_refused(sides: str) -> None:
    """Name the letters that a side can have."""
    with pytest.raises(ValueError, match="sides must be letters of NSEW"):
        IOConstraintGenerator.auto_assign(["a"], sides)


def test_a_process_without_layout_rules_names_no_layer() -> None:
    """Take no layer of another process."""
    with pytest.raises(ValueError, match="the process has no physical_rules"):
        IOConstraintGenerator.auto_assign(["a"], pdk=PDKConfig.from_pdk_type(PDKType.TSMC28))


@pytest.mark.parametrize(
    ("pin", "said"),
    [
        (IOPin("a b", ""), "'a b' is not the name of a port or a layer"),
        (IOPin("a}", ""), "'a}' is not the name of a port or a layer"),
        (IOPin("", ""), "'' is not the name of a port or a layer"),
        (IOPin("a", "", layer=""), "'' is not the name of a port or a layer"),
        (IOPin("a", "in"), "pin a has the direction 'in'"),
        (IOPin("a", "", side="T"), "pin a is on side 'T', not N, S, E or W"),
        (IOPin("a", "", offset_um=-1.0), "pin a is -1.0 um from the end of its side"),
        (IOPin("a", "", offset_um=float("nan")), "pin a is nan um from the end of its side"),
        (IOPin("clk", ""), "pin clk is stated twice"),
    ],
)
def test_what_cannot_be_a_place_is_refused(pin: IOPin, said: str) -> None:
    """Refuse the list with the reason, instead of writing a script."""
    with pytest.raises(ValueError) as refused:
        IOConstraintGenerator.generate([IOPin("clk", "input"), pin], DesignParams())

    assert str(refused.value) == said


def test_the_script_lists_every_place() -> None:
    """Give the tool the name, direction, side, layer and distance of each pin."""
    pins = [IOPin("clk", "input", "N", 100.0, "met2"), IOPin("spikes[3]", "", "E", 40.5)]

    script = IOConstraintGenerator.generate(pins, DesignParams(top_module="bridge"))

    assert script.startswith("# SC-NeuroCore pins of bridge — OpenROAD, run by floorplan.tcl\n")
    assert script.endswith(
        "\nplace_stated_pins bridge {\n"
        "    {clk {input} N met2 100}\n"
        "    {spikes[3] {} E met3 40.5}\n"
        "}\n"
    )
