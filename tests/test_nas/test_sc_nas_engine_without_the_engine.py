# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Architecture search in an installation without the engine

"""Search for an architecture where the engine is not installed."""

from __future__ import annotations

from pathlib import Path

from tests.studio_reduced_interpreter import reduced_interpreter, run_in_reduced_interpreter

SEARCH = """
import json
from importlib.util import find_spec
from sc_neurocore.nas.sc_nas_engine import FPGAResourceBudget, run_nas
def search(seed):
    report = run_nas(budget=FPGAResourceBudget(max_luts=400_000),
        population_size=24, num_generations=4, seed=seed)
    return {
        "front": [[c.total_luts, c.total_power_mw, -c.accuracy] for c in report.pareto_front],
        "best": [entry["best_fitness"] for entry in report.search_history],
    }
print(json.dumps({"engine": find_spec("sc_neurocore_engine") is not None,
    "first": search(3), "again": search(3), "other": search(4)}))
"""


def test_the_search_selects_parents_without_the_engine(tmp_path: Path) -> None:
    """More than twenty candidates would go to the engine; Python selects them by the seed instead.

    Parameters
    ----------
    tmp_path : Path
        Folder of the test, for an interpreter in which the engine is not installed.
    """
    python = reduced_interpreter(tmp_path / "plain", withheld=["sc-neurocore-engine"])
    answer = run_in_reduced_interpreter(python, SEARCH)
    assert answer["engine"] is False
    first = answer["first"]
    assert first == answer["again"] != answer["other"]
    assert len(first["best"]) == 4
    front = first["front"]
    assert front and all(luts <= 400_000 for luts, _, _ in front)
    # No network of the front is as good as another one in all three values and better in one.
    assert not any(
        one != other and all(x <= y for x, y in zip(one, other, strict=True))
        for one in front
        for other in front
    )
