# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — tests for names, words and paths in the scripts of the ASIC flow

"""No name, word or path of a process or a design adds a command to a script of the flow."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import fields, is_dataclass, replace
from typing import Any

import pytest

from sc_neurocore._script_text import ScriptTextRefused
from sc_neurocore.asic_flow.asic_flow import PDKConfig, PDKType, validate_pdk_installation
from sc_neurocore.asic_flow.constraints import (
    CDCCheckGenerator,
    IOConstraintGenerator,
    IRDropGenerator,
    LECGenerator,
)
from sc_neurocore.asic_flow.decks import (
    FloorplanGenerator,
    GDSIIExporter,
    PlaceRouteGenerator,
    SDCGenerator,
    SynthesisGenerator,
)
from sc_neurocore.asic_flow.design import DesignParams
from sc_neurocore.asic_flow.flow import ASICFlowGenerator
from sc_neurocore.asic_flow.hierarchy import BlockConfig, HierarchicalFlow
from sc_neurocore.asic_flow.liberty_corners import CornerType, PVTCorner
from sc_neurocore.asic_flow.physical import (
    GF180MCU_PHYSICAL_RULES,
    SKY130_PHYSICAL_RULES,
    PhysicalRules,
    PowerStraps,
)
from sc_neurocore.asic_flow.signoff import MultiCornerAnalysis, SignoffGenerator

BAD = ["-force", "a b", "a;exec", "$(X)", "[exec id]", "a\nb"]
Generate = Callable[[PDKConfig, DesignParams], object]

#: Every generator of the flow that writes a script from a process and a design.
GENERATORS: dict[str, Generate] = {
    "synthesis": SynthesisGenerator.generate,
    "constraints": SDCGenerator.generate,
    "floorplan": FloorplanGenerator.generate,
    "place and route": PlaceRouteGenerator.generate,
    "masks": GDSIIExporter.generate,
    "timing": SignoffGenerator.generate_sta_script,
    "rules": SignoffGenerator.generate_drc_script,
    "circuit": SignoffGenerator.generate_lvs_script,
    "corners": MultiCornerAnalysis.generate,
    "supply": IRDropGenerator.generate,
    "crossings": lambda pdk, design: CDCCheckGenerator.generate(design, pdk=pdk),
    "equivalence": lambda pdk, design: LECGenerator.generate(design, pdk),
    "whole flow": lambda pdk, design: ASICFlowGenerator().generate(pdk, design),
}
#: Generators that write nothing of the process.
OF_A_DESIGN: dict[str, Generate] = {
    "pins": lambda pdk, design: IOConstraintGenerator.generate([], design),
    "integration": lambda pdk, design: HierarchicalFlow(design).generate_top_integration(pdk),
}


def _process() -> PDKConfig:
    """Return a process with every part of the flow."""
    return PDKConfig.from_pdk_type(PDKType.SKY130)


@pytest.mark.parametrize("bad", BAD)
@pytest.mark.parametrize(
    "make",
    [
        lambda bad: PDKConfig(liberty_file=bad),
        lambda bad: PDKConfig(lef_file=bad),
        lambda bad: PDKConfig(tech_lef=bad),
        lambda bad: PDKConfig(liberty_file=f"$PDK_ROOT/{bad}"),
        lambda bad: PDKConfig(cell_prefix=bad),
        lambda bad: PDKConfig(excluded_cells=("probe*", bad)),
    ],
)
def test_a_process_refuses_a_text_that_is_no_single_word(
    make: Callable[[str], PDKConfig], bad: str
) -> None:
    """A process of one's own has its files and cells written into every script."""
    with pytest.raises(ScriptTextRefused, match="^Invalid "):
        make(bad)


@pytest.mark.parametrize("bad", BAD)
@pytest.mark.parametrize(
    "make",
    [
        lambda bad: replace(SKY130_PHYSICAL_RULES, site=bad),
        lambda bad: replace(SKY130_PHYSICAL_RULES, pin_layers=("met3", bad)),
        lambda bad: replace(SKY130_PHYSICAL_RULES, straps=(PowerStraps(bad, 1.0, 1.0, 1.0, 1.0),)),
        lambda bad: replace(SKY130_PHYSICAL_RULES, ground_pins=("VGND", bad)),
        lambda bad: replace(SKY130_PHYSICAL_RULES, tie_low=bad),
        lambda bad: replace(SKY130_PHYSICAL_RULES, fill_cells=("fill_*", bad)),
        lambda bad: replace(SKY130_PHYSICAL_RULES, well_tap=bad),
        lambda bad: replace(SKY130_PHYSICAL_RULES, extraction_rules=(bad,)),
        lambda bad: replace(SKY130_PHYSICAL_RULES, layer_map=bad),
    ],
)
def test_layout_rules_refuse_a_text_that_is_no_single_word(
    make: Callable[[str], PhysicalRules], bad: str
) -> None:
    """Layers, pins, cells and files of a process go into the scripts too."""
    with pytest.raises(ScriptTextRefused, match="^Invalid "):
        make(bad)


def _texts(value: object, path: tuple[str | int, ...] = ()) -> Iterator[tuple[str | int, ...]]:
    """Name every text in a process by the fields and the places that lead to it."""
    if isinstance(value, str):
        yield path
    elif is_dataclass(value):
        for field in fields(value):
            yield from _texts(getattr(value, field.name), (*path, field.name))
    elif isinstance(value, tuple):
        for index, item in enumerate(value):
            yield from _texts(item, (*path, index))


def _with_text(value: Any, path: tuple[str | int, ...], text: str) -> Any:
    """Return the process with another text in one place."""
    if not path:
        return text
    head, *rest = path
    if isinstance(value, tuple):
        return tuple(
            _with_text(item, tuple(rest), text) if index == head else item
            for index, item in enumerate(value)
        )
    changed = _with_text(getattr(value, str(head)), tuple(rest), text)
    return replace(value, **{str(head): changed})


def _lines(written: object) -> list[str]:
    """Return the lines of one script, or of every script of a flow."""
    scripts = written.values() if isinstance(written, Mapping) else [written]
    return [line for script in scripts for line in str(script).splitlines()]


@pytest.mark.parametrize("kind", [PDKType.SKY130, PDKType.GF180MCU])
def test_no_text_of_a_process_starts_a_line_of_a_script(kind: PDKType) -> None:
    """Walk over every text of both open processes, also over fields that come later."""
    process = PDKConfig.from_pdk_type(kind)
    refused = set()
    written = set()
    for path in _texts(process):
        place = tuple(part for part in path if isinstance(part, str))
        try:
            changed = _with_text(process, path, "a\nplanted")
        except ScriptTextRefused:
            refused.add(place)
            continue
        written.add(place)
        for name, generate in GENERATORS.items():
            try:
                lines = _lines(generate(changed, DesignParams()))
            except ValueError:
                continue  # The generator that uses the text refuses it.
            assert not [line for line in lines if line.startswith("planted")], (place, name)
    assert {place[1] for place in refused if place[0] == "physical_rules"} >= {
        "antenna_diode",
        "clock_buffers",
        "extraction_rules",
        "straps",
        "wires",
    }
    # The settings of the two decks stand as literals in a program of their own.
    assert {place[:2] for place in written if place[0] == "physical_rules"} == {
        ("physical_rules", "rule_deck"),
        ("physical_rules", "comparison_deck"),
    }
    assert {place[0] for place in written} == {
        "corner",
        "nominal_liberty_suffix",
        "physical_rules",
    }


@pytest.mark.parametrize("rules", [SKY130_PHYSICAL_RULES, GF180MCU_PHYSICAL_RULES])
def test_a_process_may_state_few_layout_rules(rules: PhysicalRules) -> None:
    """Parts that a process does not have stay empty."""
    few = replace(rules, end_cap="", well_tap="", cell_masks="", layer_map="")
    few = replace(few, rule_deck=None, comparison_deck=None)
    assert few.site == rules.site


@pytest.mark.parametrize("name", GENERATORS)
def test_a_generator_checks_the_process_again(name: str) -> None:
    """The fields of a process can change after it was made."""
    process = _process()
    assert GENERATORS[name](process, DesignParams())
    process.liberty_file = "/kit/cells.lib\nexec id"
    with pytest.raises(ScriptTextRefused, match="^Invalid Liberty file"):
        GENERATORS[name](process, DesignParams())


@pytest.mark.parametrize("name", [*GENERATORS, *OF_A_DESIGN])
def test_a_generator_checks_the_design_again(name: str) -> None:
    """The lists and names of a design can change after it was made."""
    generate = {**GENERATORS, **OF_A_DESIGN}[name]
    design = DesignParams()
    assert generate(_process(), design)
    design.power_nets.append("VDD; exec id")
    with pytest.raises(ScriptTextRefused, match="^Invalid supply net"):
        generate(_process(), design)


def test_the_integration_checks_its_blocks_again() -> None:
    """A block that was renamed adds no command to the script that joins the blocks."""
    block = BlockConfig("memory", DesignParams(), True, "memory.lef")
    flow = HierarchicalFlow(DesignParams(), [block])
    assert "read_lef memory.lef  ;# macro: memory\n" in flow.generate_top_integration(_process())
    block.name = "memory\nexec id"
    with pytest.raises(ScriptTextRefused, match="^Invalid block name"):
        flow.generate_top_integration(_process())


@pytest.mark.parametrize("folder", ["/opt/my pdks", "/opt/pdks;exec", "/opt/$HOME"])
def test_a_folder_of_a_process_stays_one_word(folder: str) -> None:
    """Tcl would read a path with a blank as two words, so another folder is needed."""
    with pytest.raises(ScriptTextRefused, match="^Invalid file of the process"):
        _process().with_pdk_root(folder)
    result = validate_pdk_installation(_process(), pdk_root=folder)
    assert not result.valid
    assert [error for error in result.errors if folder in error]


def test_an_ordinary_folder_of_a_process_passes() -> None:
    """The path stands in the script as it was given."""
    process = _process().with_pdk_root("/opt/pdks-2026")
    path = "/opt/pdks-2026/sky130A/libs.ref/sky130_fd_sc_hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib"
    assert process.liberty_file == path
    assert f" {path}\n" in LECGenerator.generate(DesignParams(), process)


def test_a_corner_of_an_own_process_names_one_file() -> None:
    """The suffix of a corner becomes a part of a path, so it cannot add a command."""
    process = PDKConfig(
        PDKType.CUSTOM, liberty_file="/kit/cells_tt.lib", nominal_liberty_suffix="_tt"
    )
    slow = PVTCorner(CornerType.SS, 100.0, 1.6, "_ss")
    script = MultiCornerAnalysis.generate(process, DesignParams(), [slow])
    assert "/kit/cells_ss.lib" in script
    planted = replace(slow, liberty_suffix="_ss.lib\nexec id")
    with pytest.raises(ScriptTextRefused, match="^Invalid Liberty file of a corner"):
        MultiCornerAnalysis.generate(process, DesignParams(), [planted])


@pytest.mark.parametrize("bad", ["", "a b", "a}", "{a", "a\\", "a\nb"])
def test_a_pattern_of_the_crossing_check_stays_in_its_list(bad: str) -> None:
    """A brace, a blank or a last backslash would end the word or the list."""
    design = DesignParams()
    with pytest.raises(ValueError, match="clocks: .* is not one pattern"):
        CDCCheckGenerator.generate(design, ["clk", bad], _process())
    with pytest.raises(ValueError, match="held: .* is not one pattern"):
        CDCCheckGenerator.generate(design, ["clk"], _process(), held=[bad])
    with pytest.raises(ValueError, match="gray_coded: .* is not one pattern"):
        CDCCheckGenerator.generate(design, ["clk"], _process(), gray_coded=[bad])
    with pytest.raises(ValueError, match="independent: .* is not one pattern"):
        CDCCheckGenerator.generate(design, ["clk"], _process(), independent=[bad])
    script = CDCCheckGenerator.generate(design, ["clk"], _process(), held=[r"queue\[*\]", "$q"])
    assert "set held [list {queue\\[*\\]} {$q}]\n" in script
