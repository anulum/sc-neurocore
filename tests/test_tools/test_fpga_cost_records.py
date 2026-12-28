# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The resource estimates follow from measured records

"""The costs of the dense and of the folded estimate are the fit of two committed records.

Every measured design is estimated again here and set beside its synthesis: flip-flops and
multipliers have to agree, look-up tables within the error that the pages state.
"""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from sc_neurocore.energy import estimate, estimate_folded_area
from sc_neurocore.energy.fpga_costs import FOLDED_COSTS, clock_text, costs_of
from sc_neurocore.energy.fpga_models import TARGETS
from sc_neurocore.nir_bridge import compile_network_to_fpga
from tools import dense_layer_resources as dense
from tools import folded_network_resources as folded

TOOLS = {"dense": dense, "folded": folded}
#: A target of the estimate for each measured family.
TARGET = {"ice40": "ice40", "ecp5": "ecp5", "xc7": "artix7"}
#: Largest share by which an estimate may lie beside a synthesis.
DENSE_ERROR = {"ice40": 0.10, "ecp5": 0.10, "xc7": 0.10}
FOLDED_ERROR = {"ice40": 0.15, "ecp5": 0.20, "xc7": 0.32}


def _record(name: str) -> dict[str, Any]:
    """Return a committed record as a value of its own."""
    record: dict[str, Any] = json.loads(TOOLS[name].RECORD.read_text(encoding="utf-8"))
    return record


@pytest.mark.parametrize("name", TOOLS)
def test_the_costs_follow_from_the_record(name: str, capsys: pytest.CaptureFixture[str]) -> None:
    """The check passes and names the error of the fit for each family, held-out designs too."""
    assert TOOLS[name].main(["--check"]) == 0
    printed = capsys.readouterr().out
    assert printed.endswith("the estimate follows from the record\n")
    for family in TARGET:
        assert f"{family}, fitted: at most" in printed
        assert f"{family}, held out: at most" in printed


@pytest.mark.parametrize("family", TARGET)
def test_a_measured_layer_is_estimated_with_its_resources(family: str) -> None:
    """All eleven layers, those that the fit has not seen included."""
    rows = [row for row in _record("dense")["layers"] if row["family"] == family]
    assert len(rows) == len(dense.FITTED) + len(dense.HELD_OUT)
    for row in rows:
        size = row["n_inputs"], row["n_neurons"]
        layer = estimate([size], target=TARGET[family], include_infra=False)
        measured = dense.look_up_tables(family, row["cells"])
        assert layer.total_luts == pytest.approx(measured, rel=DENSE_ERROR[family]), size
        assert layer.total_ffs == dense.flip_flops(row["cells"]), size
        assert layer.total_multipliers == dense.multipliers(row["cells"]), size


@pytest.mark.parametrize("family", TARGET)
def test_a_measured_folded_network_is_estimated_with_its_resources(family: str) -> None:
    """The estimate takes the summary of the compiler, not the size that the tool counts."""
    rows = [row for row in _record("folded")["networks"] if row["family"] == family]
    assert len(rows) == len(folded.FITTED[family]) + len(folded.HELD_OUT[family])
    for row in rows:
        size = tuple(row["size"])
        metrics = compile_network_to_fpga(folded.network(size), interconnect="folded")
        assert metrics.folded_metrics is not None
        area = estimate_folded_area(
            metrics.folded_metrics, target=TARGET[family], include_infra=False
        )
        measured = dense.look_up_tables(family, row["cells"])
        assert area.total_luts == pytest.approx(measured, rel=FOLDED_ERROR[family]), size
        assert area.dsps == dense.multipliers(row["cells"]), size


@pytest.mark.parametrize("name", TOOLS)
def test_a_cost_or_a_design_that_was_not_measured_is_named(name: str) -> None:
    """A changed count of cells and a changed digest each give their own sentence."""
    tool, record = TOOLS[name], _record(name)
    assert tool.problems(record) == []

    changed = copy.deepcopy(record)
    row = changed["layers" if name == "dense" else "networks"][-1]
    row["cells"] = {cell: 2 * count for cell, count in row["cells"].items()}
    assert any("in the estimate" in line for line in tool.problems(changed))

    changed = copy.deepcopy(record)
    if name == "dense":
        changed["sources"] = dict.fromkeys(changed["sources"], "0" * 64)
        expected = [f"{source} is not the file that was measured" for source in changed["sources"]]
    else:
        for row in changed["circuits"]:
            row["sha256"] = "0" * 64
        expected = [
            f"the circuit of {row['size']} is not the one that was measured"
            for row in changed["circuits"]
        ]
    assert sorted(tool.problems(changed)) == sorted(expected)


def test_multipliers_that_the_estimate_does_not_have_are_named() -> None:
    """A layer and a product with one multiplier more than the estimate says."""
    layers = _record("dense")
    row = next(r for r in layers["layers"] if r["family"] == "ecp5" and r["n_neurons"] == 4)
    row["cells"]["MULT18X18D"] += 1
    assert [line for line in dense.problems(layers) if "multipliers" in line] == [
        f"ecp5, {row['n_inputs']} by 4: the estimate does not have its multipliers"
    ]
    products = _record("folded")
    row = next(r for r in products["products"] if (r["family"], r["width"]) == ("xc7", 24))
    row["cells"]["DSP48E1"] += 1
    assert folded.problems(products) == [
        "xc7, a product of 24 bits: the estimate does not have its multipliers"
    ]


def test_a_finished_run_is_not_repeated_for_the_same_design(tmp_path: Path) -> None:
    """Another design or another argument runs again."""
    runs: list[int] = []

    def run(width: int) -> dict[str, object]:
        runs.append(width)
        return {"width": width, "run": len(runs)}

    first = folded.finished_once(tmp_path, run, 8, of="module a")
    assert folded.finished_once(tmp_path, run, 8, of="module a") == first
    assert folded.finished_once(tmp_path, run, 8, of="module b")["run"] == 2
    assert folded.finished_once(tmp_path, run, 9, of="module a")["run"] == 3
    assert runs == [8, 8, 9]


def test_every_target_has_measured_costs() -> None:
    """Both Xilinx parts have the logic of one family."""
    assert costs_of(TARGETS["artix7"]) is costs_of(TARGETS["zynq"])
    assert len({id(costs_of(target)) for target in TARGETS.values()}) == len(FOLDED_COSTS) == 3


def test_a_clock_is_set_beside_the_routed_one() -> None:
    """Only a clock above the routed one is remarked on, and only where something was routed."""
    assert clock_text(100.0, 38.17, "layer") == "100 MHz (no routed layer reached more than 38 MHz)"
    assert clock_text(38.17, 38.17, "layer") == "38 MHz"
    assert clock_text(100.0, None, "layer") == "100 MHz"


@pytest.mark.skipif(shutil.which("yosys") is None, reason="needs Yosys")
def test_a_design_is_synthesised_into_cells_and_a_netlist(tmp_path: Path) -> None:
    """One product takes a multiplier of an ECP5 and the look-up tables of an iCE40."""
    source = tmp_path / "product.v"
    source.write_text(folded.PRODUCT, encoding="utf-8")
    cells = {
        family: dense.synthesise(family, "signed_product", [source], {"WIDTH": 8}, tmp_path)
        for family in ("ice40", "ecp5")
    }
    assert dense.multipliers(cells["ecp5"]) == 1
    assert dense.look_up_tables("ecp5", cells["ecp5"]) == 0
    assert dense.look_up_tables("ice40", cells["ice40"]) > 100
    netlist = json.loads((tmp_path / "netlist.json").read_text(encoding="utf-8"))
    assert "signed_product" in netlist["modules"]


@pytest.mark.skipif(shutil.which("yosys") is None, reason="needs Yosys")
def test_a_design_that_yosys_refuses_ends_the_measurement(tmp_path: Path) -> None:
    """The message carries the command and what the tool said."""
    source = tmp_path / "product.v"
    source.write_text("module signed_product(; endmodule", encoding="utf-8")
    with pytest.raises(SystemExit, match=r"(?s)yosys.*failed.*syntax error"):
        dense.synthesise("ecp5", "signed_product", [source], {}, tmp_path)
