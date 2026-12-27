# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Julia sources of the threshold neuron models
"""Run the Julia test sets of the threshold models, and give the models a source that is damaged."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import sc_neurocore.accel.julia
from tests.julia_requirement import require_julia
from tests.studio_linked_installation import linked_installation, run_in_installation
from tests.threshold_model_batches import BATCHES

_TEST_SETS = (
    "sc_non_resetting_adaptive_lif_configuration",
    "mat_configuration",
    "sc_resetting_mat_configuration",
)


@pytest.mark.parametrize("name", _TEST_SETS)
def test_the_julia_test_set_passes(name: str) -> None:
    """Every check of the file holds; Julia raises at the end of a set in which one does not."""
    require_julia()
    from juliacall import Main

    folder = Path(sc_neurocore.accel.julia.__file__).parent / "tests"
    Main.seval(f'module {name}\ninclude(raw"{folder / name}.jl")\nend')


_REFUSALS = """
import importlib, json, sys
from sc_neurocore.accel.julia import neurons
answers = {}
for name in json.loads(sys.argv[1]):
    dispatcher = importlib.import_module("sc_neurocore.accel." + name)
    try:
        getattr(neurons, "simulate_" + name)([])
        refusal = None
    except Exception as error:
        refusal = f"{type(error).__name__}: {error}"
    answers[name] = [refusal, dispatcher.backend_available("julia")]
print(json.dumps(answers))
"""


@pytest.mark.parametrize(
    ("content", "refusal"),
    [
        (None, "FileNotFoundError: {name}.jl is missing at {folder}"),
        ("module Unfinished\n", "ImportError: {name}.jl does not load in this Julia"),
    ],
    ids=["missing", "damaged"],
)
def test_a_source_that_julia_cannot_take_is_an_absent_lane(
    tmp_path: Path, content: str | None, refusal: str
) -> None:
    """A direct call says what is wrong with the source; the choice of a backend goes on."""
    require_julia()
    neurons = "accel/julia/neurons"
    sources = [f"{neurons}/{name}.jl" for name in BATCHES]
    installation = linked_installation(
        tmp_path / "installed", real_files=[f"{neurons}/_runtime.py"], withheld=sources
    )
    folder = installation / "sc_neurocore" / neurons
    if content is not None:
        for name in BATCHES:
            (folder / f"{name}.jl").write_text(content, encoding="utf-8")
    answer = run_in_installation(installation, _REFUSALS, json.dumps(list(BATCHES)))
    assert answer == {name: [refusal.format(name=name, folder=folder), False] for name in BATCHES}
