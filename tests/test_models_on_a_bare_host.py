# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Neuron models on a host without any accelerated lane

"""A model whose lanes are all absent computes in Python and refuses each lane that is asked for by name.

The interpreter lacks the engine and ``juliacall``, and the installation lacks the libraries of the model.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

import pytest

from tests.studio_linked_installation import linked_installation, run_in_installation
from tests.studio_reduced_interpreter import reduced_interpreter


class _Model(NamedTuple):
    """A model, the libraries it would open and how it refuses each lane."""

    neuron: str
    libraries: tuple[str, ...]
    refusals: dict[str, str]


def _named(wording: str) -> dict[str, str]:
    """Return one wording for the four lanes, each under its own name."""
    return {lane: wording.format(lane=lane) for lane in ("rust", "julia", "go", "mojo")}


_MODELS = {
    "rulkov_map": _Model(
        "RulkovMapNeuron",
        ("go/neurons/rulkov_map/librulkov.so", "mojo/neurons/librulkov.so"),
        _named("{lane} Rulkov backend is unavailable"),
    ),
    "sc_upward_crossing_rulkov_map": _Model(
        "SCUpwardCrossingRulkovMapNeuron",
        (
            "go/neurons/sc_upward_crossing_rulkov_map/libsc_upward_crossing_rulkov_map.so",
            "mojo/neurons/libsc_upward_crossing_rulkov_map.so",
        ),
        _named("{lane} SC upward-crossing Rulkov backend is unavailable"),
    ),
    "glif": _Model(
        "GLIFNeuron",
        ("go/neurons/glif/libglif.so", "mojo/neurons/libglif.so"),
        _named("{lane} GLIF5 backend is unavailable"),
    ),
    "connor_stevens": _Model(
        "ConnorStevensNeuron",
        ("mojo/kernels/libconnor_stevens.so",),
        {"mojo": "Mojo ConnorStevens backend requested but libconnor_stevens.so is not built"},
    ),
    "hodgkin_huxley": _Model(
        "HodgkinHuxleyNeuron",
        ("mojo/kernels/libhodgkin_huxley.so",),
        {
            "rust": "Rust HodgkinHuxley backend requested but sc_neurocore_engine is unavailable",
            "mojo": "Mojo HodgkinHuxley backend requested but libhodgkin_huxley.so is not built",
        },
    ),
    "morris_lecar": _Model(
        "MorrisLecarNeuron",
        (),
        {"rust": "Rust MorrisLecar backend requested but sc_neurocore_engine is unavailable"},
    ),
}
_REPORT = """
import importlib, json, sys
name, neuron, lanes = json.loads(sys.argv[1])
unit_class = getattr(importlib.import_module("sc_neurocore.neurons.models." + name), neuron)
report = {}
for backend in ("auto", "python", *lanes):
    unit = unit_class()
    before = repr(vars(unit))
    try:
        trace, spikes = unit.simulate(50, 0.5, backend=backend)
    except RuntimeError as error:
        report[backend] = {"refused": str(error), "unchanged": repr(vars(unit)) == before}
    else:
        report[backend] = {"trace": trace.tolist(), "spikes": int(spikes)}
print(json.dumps(report))
"""


@pytest.mark.parametrize("name", _MODELS)
def test_a_model_without_its_lanes_computes_in_python_and_refuses_them(
    tmp_path: Path, name: str
) -> None:
    """No lane is replaced by another one without a word, and a refusal changes nothing."""
    model = _MODELS[name]
    source = linked_installation(
        tmp_path / "installed",
        real_files=[f"neurons/models/{name}.py"],
        withheld=[f"accel/{library}" for library in model.libraries],
    )
    interpreter = reduced_interpreter(
        tmp_path / "environment", withheld=["sc-neurocore-engine", "juliacall"]
    )
    request = json.dumps([name, model.neuron, list(model.refusals)])
    report = run_in_installation(source, _REPORT, request, interpreter=interpreter)
    assert report["auto"] == report["python"]
    assert len(report["python"]["trace"]) == 50
    for lane, wording in model.refusals.items():
        assert report[lane]["refused"].startswith(wording)
        assert report[lane]["unchanged"] is True
