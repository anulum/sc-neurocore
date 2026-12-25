# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the constraint examples in the documentation

"""Run the documented constraint examples and compare them with their circuits."""

from __future__ import annotations

import contextlib
import re
from pathlib import Path
from typing import Any

import pytest

from sc_neurocore.compiler.equation_compiler import compile_to_verilog
from sc_neurocore.neurons.equation_builder import from_equations

DOCS = Path(__file__).resolve().parents[1] / "docs"


def _section(page: str, heading: str) -> str:
    """Return the text of one section, up to the next heading of its level or above."""
    text = (DOCS / page).read_text(encoding="utf-8")
    level = heading.split(" ")[0]
    after = text.split(f"\n{heading}\n")[1]
    return re.split(rf"^#{{2,{len(level)}}} ", after, flags=re.M)[0]


def _code(section: str, language: str) -> list[str]:
    """Return the code blocks of one language."""
    blocks: list[str] = re.findall(rf"^```{language}\n(.*?)^```$", section, re.M | re.S)
    assert blocks
    return blocks


def _run(directory: Path, blocks: list[str], names: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run the blocks one after another in ``directory`` and return their names."""
    session = names or {}
    with contextlib.chdir(directory):
        for block in blocks:
            exec(compile(block, "guide", "exec"), session)
    return session


def _commands(text: str) -> list[str]:
    """Return the lines of a constraint file that are not comments."""
    return [line for line in text.splitlines() if line and not line.startswith("#")]


def _ports(text: str) -> set[str]:
    """Return the names of the ports that a constraint file refers to."""
    return set(re.findall(r"get_ports \{?(\w+)", text))


def _declared(verilog: str) -> set[str]:
    """Return the names of the ports that a generated module declares, one on a line."""
    header = verilog.split("\n);")[0]
    return set(re.findall(r"^\s*(?:input|output)\s.*?(\w+)\s*,?$", header, re.M))


def test_the_guide_prints_the_constraints_that_its_example_writes(tmp_path: Path) -> None:
    """Both formats hold the commands of the listing, each for its own frequency."""
    section = _section("guides/deployment_guide.md", "## Timing Constraints (SDC / XDC)")
    names = _run(tmp_path, _code(section, "python"))
    (listing,) = _code(section, "tcl")
    assert _commands((tmp_path / "sc_lif.xdc").read_text(encoding="utf-8")) == _commands(listing)
    faster = listing.replace("10.000", "2.222").replace("2.000", "0.444")
    assert _commands(names["sdc"]) == _commands(faster)
    declared = _declared(names["verilog"])
    assert _ports(listing) == declared


@pytest.mark.parametrize(
    ("page", "heading"),
    [
        ("guides/deployment_guide.md", "## Complete Deployment Workflow"),
        ("guides/riscv_integration.md", "### 4.4 Full Integration Example"),
    ],
)
def test_the_constraints_of_a_workflow_fit_its_top(tmp_path: Path, page: str, heading: str) -> None:
    """The file names every port of the wrapper and no port of the neuron inside it."""
    _run(tmp_path, _code(_section(page, heading), "python"))
    declared = _declared((tmp_path / "sc_lif_axi_lite.v").read_text(encoding="utf-8"))
    assert {"S_AXI_ACLK", "S_AXI_WSTRB", "irq_spike"} < declared
    assert _ports((tmp_path / "sc_lif.xdc").read_text(encoding="utf-8")) == declared


def test_the_deployment_examples_of_the_compiler_page_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The example works on a compiled neuron, and the self-test reaches its last line."""
    neuron = from_equations(
        "dv/dt = -(v - E_L)/tau_m + I/C",
        threshold="v > -50",
        reset="v = -65",
        params={"E_L": -65, "tau_m": 10, "C": 1},
        init={"v": -65},
    )
    verilog = compile_to_verilog(neuron, module_name="sc_lif")
    example = _section("api/compiler.md", "### 4.7 Deployment")
    names = _run(tmp_path, _code(example, "python"), {"verilog": verilog})
    declared = _declared(verilog)
    assert _ports(names["xdc"]) == declared
    assert capsys.readouterr().out == f"LUTs: {names['res'].luts}, DSPs: {names['res'].dsps}\n"

    (command,) = _code(_section("api/compiler.md", "### 8.7 Deployment Functions Test"), "bash")
    script = command.removeprefix('python -c "\n').removesuffix('"\n')
    _run(tmp_path, [script])
    assert capsys.readouterr().out == "All deployment: PASS\n"
