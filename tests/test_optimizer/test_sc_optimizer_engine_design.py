# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The design that the annealing search reports

"""Hold the annealing report to a design that can be built, with the engine and without it."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path

import pytest

from sc_neurocore.optimizer.sc_optimizer import HardwareBudget, LayerProfile, SCOptimizer
from tests.engine_requirement import require_engine
from tests.studio_reduced_interpreter import reduced_interpreter, run_in_reduced_interpreter

# LUTs for each multiplication and for the whole layer, and the error at length N.
DECORRELATORS: dict[str, tuple[int, int, Callable[[int], float]]] = {
    "None": (0, 0, lambda n: 2.0 / math.sqrt(n)),
    "LFSR": (0, 16, lambda n: 1.0 / math.sqrt(n)),
    "Sobol": (15, 0, lambda n: 1.0 / n),
    "Halton": (12, 0, lambda n: 1.2 / n),
    "SCC_Decorrelator": (8, 0, lambda n: 1.5 / n),
}


@pytest.mark.parametrize("macs", [10, 200])
def test_the_engine_reports_the_design_of_its_figures(macs: int) -> None:
    """Length, decorrelator and mode of each layer give the LUTs and the accuracy beside them.

    Parameters
    ----------
    macs : int
        Multiplications of each layer.
    """
    require_engine()
    modes, lengths, sources = set(), set(), set()
    for seed in range(40):
        budget = HardwareBudget(max_luts=macs * (4 + seed) + 200, max_power_mw=1e6)
        network = [LayerProfile("first", macs), LayerProfile("second", macs)]
        report = SCOptimizer(budget).optimize_annealing(network, max_iter=60, seed=seed)
        assert report is not None
        for layer in report.config.values():
            modes.add(layer.mode)
            lengths.add(layer.bitstream_length)
            sources.add(layer.decorrelator)
            each, once, error = DECORRELATORS[layer.decorrelator]
            address = 5 * int(math.log2(layer.bitstream_length))
            assert layer.luts_used == macs * (2 + each) + once + address
            assert layer.accuracy_score == pytest.approx(1.0 - error(layer.bitstream_length))
            assert layer.latency_cycles == layer.bitstream_length
        assert report.total_latency_cycles == max(
            layer.latency_cycles for layer in report.config.values()
        )
    assert modes == {"SC"}
    assert len(lengths) > 3 and len(sources) > 3


def test_a_budget_without_a_limit_gives_the_exact_design() -> None:
    """The exact mode has no bitstream: 120 LUTs and half a unit of power for a multiplication."""
    require_engine()
    layer = [LayerProfile("only", 100)]
    report = SCOptimizer(HardwareBudget(10**9, 1e9)).optimize_annealing(layer, max_iter=2000)
    assert report is not None
    design = report.config["only"]
    assert (design.mode, design.bitstream_length, design.decorrelator) == (
        "Deterministic",
        1,
        "None",
    )
    assert (design.luts_used, design.power_used, design.latency_cycles) == (12_000, 50.0, 1)


def test_the_engine_reports_the_mixed_design_of_its_figures() -> None:
    """Of 100 multiplications 70 use bitstreams and 30 are exact, with a price for two decorrelators."""
    require_engine()
    extra = {"None": (0, 0.95), "LFSR": (16, 0.96), "Sobol": (70 * 15, 0.97)}
    found = set()
    for seed in range(60):
        optimizer = SCOptimizer(HardwareBudget(10**6, 1e6))
        report = optimizer.optimize_annealing([LayerProfile("only", 100)], max_iter=2, seed=seed)
        assert report is not None
        design = report.config["only"]
        if design.mode != "Hybrid":
            continue
        found.add(design.decorrelator)
        length = design.bitstream_length
        more, accuracy = extra.get(design.decorrelator, extra["None"])
        assert design.luts_used == 70 * 2 + 30 * 120 + 5 * int(math.log2(length)) + more
        assert design.power_used == pytest.approx(70 * 0.01 * length / 256 + 30 * 0.5)
        assert (design.accuracy_score, design.latency_cycles) == (accuracy, length)
    assert found == set(DECORRELATORS)


def test_a_latency_limit_shows_in_the_report() -> None:
    """The longest bitstream fits a limit of 256 cycles and is not reported as zero."""
    require_engine()
    budget = HardwareBudget(max_luts=5_000, max_power_mw=1e6, max_latency_cycles=256)
    report = SCOptimizer(budget).optimize_annealing([LayerProfile("only", 100)], seed=3)
    assert report is not None
    assert report.total_latency_cycles == report.config["only"].bitstream_length
    assert report.total_latency_cycles in (64, 128, 256)


@pytest.mark.parametrize(
    ("name", "choice"),
    [("bitstream_options", [128]), ("decorrelators", ["Halton"]), ("modes", ["SC"])],
)
def test_options_of_the_caller_are_kept(name: str, choice: list[object]) -> None:
    """The engine has a fixed list of designs; another list is searched without it.

    Parameters
    ----------
    name : str
        Attribute of the optimiser that the caller changes.
    choice : list[object]
        What is left to choose from.
    """
    optimizer = SCOptimizer(HardwareBudget(max_luts=3_000, max_power_mw=1e6))
    setattr(optimizer, name, choice)
    report = optimizer.optimize_annealing([LayerProfile("only", 100)], seed=5)
    assert report is not None
    design = report.config["only"]
    field = {
        "bitstream_options": design.bitstream_length,
        "decorrelators": design.decorrelator,
        "modes": design.mode,
    }
    assert field[name] == choice[0]


def test_the_search_without_the_engine_names_a_design(tmp_path: Path) -> None:
    """Where the engine is not installed, the search in Python answers in the same terms.

    Parameters
    ----------
    tmp_path : Path
        Folder of the test, for an interpreter in which the engine is not installed.
    """
    python = reduced_interpreter(tmp_path / "plain", withheld=["sc-neurocore-engine"])
    answer = run_in_reduced_interpreter(
        python,
        "import json\n"
        "from importlib.util import find_spec\n"
        "from sc_neurocore.optimizer.sc_optimizer import HardwareBudget, LayerProfile, SCOptimizer\n"
        "optimizer = SCOptimizer(HardwareBudget(max_luts=2_000, max_power_mw=1e6))\n"
        "design = optimizer.optimize_annealing([LayerProfile('only', 100)], seed=2).config['only']\n"
        "none = SCOptimizer(HardwareBudget(0, 0.0)).optimize_annealing([LayerProfile('only', 100)])\n"
        "print(json.dumps({'engine': find_spec('sc_neurocore_engine') is not None, 'none': none,\n"
        "    'design': [design.mode, design.bitstream_length, design.decorrelator, design.luts_used]}))",
    )
    assert answer["engine"] is False
    assert answer["none"] is None
    mode, length, source, luts = answer["design"]
    each, once, _ = DECORRELATORS[source]
    assert mode == "SC"
    assert luts == 100 * (2 + each) + once + 5 * int(math.log2(length))
