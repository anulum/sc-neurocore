# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Workflows of the guides from a neuron to its driver

"""Follow the hardware guides and run the circuits and drivers that they write."""

from __future__ import annotations

import contextlib
import re
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from sc_neurocore.hdl_gen.bus_interface import BusProtocol
from tests.bus_rtl_support import BusNeuron
from tests.driver_support import needs_cc, python_driver, run_c
from tests.neuron_rtl_support import needs_icarus

GUIDES = Path(__file__).resolve().parents[1] / "docs" / "guides"
BASE_ADDRESS = 0x4000_0000
BUSES = pytest.mark.parametrize("bus", ["axi_lite", "wishbone"])


def _blocks(page: str, heading: str, language: str = "python") -> list[str]:
    """Return the code blocks of one section of a guide."""
    text = (GUIDES / page).read_text(encoding="utf-8")
    section = text.split(f"\n## {heading}\n")[1].split("\n## ")[0]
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


@contextlib.contextmanager
def _importable(directory: Path, module: str) -> Iterator[None]:
    """Let an example import ``module`` from ``directory``."""
    sys.path.insert(0, str(directory))
    try:
        yield
    finally:
        sys.path.remove(str(directory))
        sys.modules.pop(module, None)


def _written(directory: Path, name: str) -> str:
    """Return the text of a file that a guide wrote."""
    return (directory / name).read_text(encoding="utf-8")


def _integration_guide(directory: Path) -> tuple[dict[str, Any], str]:
    """Follow the integration guide to its driver; return its names and the usage on a board."""
    page = "soc_integration_guide.md"
    *steps, usage, last = _blocks(page, "Host Driver Generation")
    names = _run(directory, [*_blocks(page, "Bus Interface Generation"), *steps, last])
    return names, usage


def _cell(directory: Path, names: dict[str, Any], bus: BusProtocol) -> BusNeuron:
    """Simulate the module and the wrapper of the integration guide."""
    wrapper = _written(directory, f"sc_lif_{'axi_lite' if bus == 'axi_lite' else 'wb'}.v")
    module = _written(directory, "sc_lif.v")
    return BusNeuron(
        directory, "sc_lif", names["ports"], wrapper, module, names["neuron"], bus, BASE_ADDRESS
    )


@needs_icarus
@BUSES
def test_the_registers_of_the_guide_start_with_its_model(tmp_path: Path, bus: BusProtocol) -> None:
    """The register map names the word of every parameter, and enabling is enough to run."""
    names, _ = _integration_guide(tmp_path)
    with _cell(tmp_path, names, bus) as cell:
        read = {name: cell.read(names["rmap"][name]) for name in names["ports"].parameters}
        assert read == {
            "P_V_REST": 65536 - 65 * 256,
            "P_V_THRESH": 65536 - 50 * 256,
            "P_TAU_M": 2560,
        }
        driver = python_driver(_written(tmp_path, "sc_lif_driver.py"), cell)
        driver.set_current(2.0)
        driver.enable()
        cell.wait(clocks=200)
        driver.disable()
        count, seen = driver.get_spike_count(), cell.seen
    assert (seen.differences, seen.spikes) == (0, count)
    assert count > 10


@needs_icarus
@BUSES
def test_the_python_usage_of_the_guide_runs(
    tmp_path: Path, bus: BusProtocol, capsys: pytest.CaptureFixture[str]
) -> None:
    """The example for a board runs as printed, on the simulated bus."""
    names, usage = _integration_guide(tmp_path)
    with _cell(tmp_path, names, bus) as cell, _importable(tmp_path, "sc_lif_driver"):
        _run(tmp_path, [usage], {"read": cell.read, "write": cell.write})
        seen = cell.wait(clocks=20)
    assert capsys.readouterr().out.startswith("Spikes: ")
    assert (seen.differences, seen.spikes > 10) == (0, True)


@needs_icarus
@needs_cc
@BUSES
def test_the_c_usage_of_the_guide_runs(tmp_path: Path, bus: BusProtocol) -> None:
    """The C example builds against the header that the guide writes and starts the neuron."""
    names, _ = _integration_guide(tmp_path)
    (usage,) = _blocks("soc_integration_guide.md", "Host Driver Generation", "c")
    include, *statements = usage.splitlines()
    assert include == '#include "sc_lif_driver.h"'
    with _cell(tmp_path, names, bus) as cell:
        shown = run_c(
            tmp_path, cell, _written(tmp_path, "sc_lif_driver.h"), [*statements, "SHOW(spikes);"]
        )
        seen = cell.wait(clocks=20)
    assert len(shown) == 1
    assert (seen.differences, seen.spikes > 10) == (0, True)


@needs_icarus
def test_the_deployment_workflow_writes_files_that_work_together(tmp_path: Path) -> None:
    """The project lists files of the workflow, and its driver runs its circuit."""
    names = _run(tmp_path, _blocks("deployment_guide.md", "Complete Deployment Workflow"))
    listed = re.findall(
        r"^add_files (?:-fileset \S+ )?(\S+)$", _written(tmp_path, "build.tcl"), re.M
    )
    assert listed == ["sc_lif.v", "sc_lif_axi_lite.v", "sc_lif.xdc"]
    module, wrapper, _ = (_written(tmp_path, name) for name in listed)
    model = names["neuron"].to_equation_neuron()
    with BusNeuron(
        tmp_path, "sc_lif", names["ports"], wrapper, module, model, base_address=BASE_ADDRESS
    ) as cell:
        driver = python_driver(_written(tmp_path, "sc_lif_driver.py"), cell)
        driver.reset()
        driver.set_current(2.0)
        driver.enable()
        cell.wait(clocks=200)
        driver.disable()
        count, seen = driver.get_spike_count(), cell.seen
    assert (seen.differences, seen.spikes) == (0, count)
    assert count > 10


@needs_icarus
@BUSES
def test_the_wrappers_of_the_profile_guide_fit_its_neuron(tmp_path: Path, bus: BusProtocol) -> None:
    """Both wrappers drive the module that the same example compiles."""
    (block,) = _blocks("hardware_profiles.md", "Bus Interface Generation")
    names = _run(tmp_path, [block])
    model = names["neuron"].to_equation_neuron()
    wrapper = names["axi" if bus == "axi_lite" else "wb"]
    with BusNeuron(
        tmp_path, "sc_lif", names["ports"], wrapper, names["verilog"], model, bus
    ) as cell:
        cell.write(4, 2 << 8)
        cell.write(0, 1)
        seen = cell.wait(clocks=200)
    assert (seen.differences, seen.spikes > 10) == (0, True)


@needs_icarus
@needs_cc
def test_the_full_example_for_a_risc_v_core_writes_files_that_work_together(
    tmp_path: Path,
) -> None:
    """The header moves the same registers that the wrapper of the example gives its neuron."""
    text = (GUIDES / "riscv_integration.md").read_text(encoding="utf-8")
    section = text.split("\n### 4.4 Full Integration Example\n")[1].split("\n## ")[0]
    names = _run(tmp_path, re.findall(r"^```python\n(.*?)^```$", section, re.M | re.S))
    assert "create_clock -period 4.000" in _written(tmp_path, "sc_lif.xdc")
    # The task below this line needs the headers of the operating system.
    header = _written(tmp_path, "sc_lif_riscv.h").split("/* ── FreeRTOS")[0] + "#endif\n"
    statements = [
        "SHOW(sc_lif_set_tau_m(20.0));",
        "SHOW(sc_lif_set_current(20.0));",
        "sc_lif_enable();",
        "transfer('t', 0, 400);",
        "sc_lif_disable();",
        "SHOW(sc_lif_get_spikes());",
    ]
    wrapper, module = (_written(tmp_path, name) for name in ("sc_lif_axi_lite.v", "sc_lif.v"))
    slower = names["from_equations"](
        "dv/dt = -(v - E_L)/tau_m + I/C",
        threshold="v > -50",
        reset="v = -65",
        params={"E_L": -65, "tau_m": 20, "C": 1},
        init={"v": -65},
    )
    with BusNeuron(
        tmp_path, "sc_lif", names["ports"], wrapper, module, slower, base_address=BASE_ADDRESS
    ) as cell:
        *accepted, count = run_c(tmp_path, cell, header, statements)
        assert [cell.read(BASE_ADDRESS + 12 + 4 * index) for index in range(3)] == [
            names["ports"].parameters["P_E_L"],
            20 << 8,
            names["ports"].parameters["P_C"],
        ]
        seen = cell.wait(clocks=0)
    assert (accepted, seen.differences, seen.spikes) == ([0, 0], 0, count)
    assert count > 10
