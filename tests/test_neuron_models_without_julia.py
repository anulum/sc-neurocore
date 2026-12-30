# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the neuron models on a host whose Julia does not work

"""A neuron model goes on without Julia when nobody asked for it by name.

``juliacall`` can be installed on a host where Julia does not start. Each model that chooses a
backend by itself then takes its next one, and a request for Julia is refused by name.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.julia_requirement import require_julia_package
from tests.studio_linked_installation import (
    REPOSITORY,
    linked_installation,
    run_in_installation,
)

#: Runs every neuron model that has a Julia lane, by its own choice and with Julia by name.
MODELS = """
import importlib, inspect, json, pkgutil
import numpy as np
import sc_neurocore.neurons.models as models

report = {}
for name in sorted(entry.name for entry in pkgutil.iter_modules(models.__path__)):
    module = importlib.import_module(models.__name__ + "." + name)
    if not hasattr(module, "_ensure_julia_loaded"):
        continue
    (neuron,) = (
        kind for kind in vars(module).values()
        if inspect.isclass(kind) and kind.__module__ == module.__name__ and hasattr(kind, "simulate")
    )
    chosen, _ = neuron().simulate(5)
    floor, _ = neuron().simulate(5, backend="python")
    try:
        neuron().simulate(5, backend="julia")
    except RuntimeError as refusal:
        named = str(refusal)
    report[name] = {"agrees": bool(np.allclose(chosen, floor, atol=1e-6)), "named": named}
print(json.dumps(report))
"""

#: Runs one model by its own choice and with Julia by name.
EXPIF = """
import json
from sc_neurocore.neurons.models.expif import ExpIFNeuron
trace, _ = ExpIFNeuron().simulate(5)
try:
    ExpIFNeuron().simulate(5, backend="julia")
except RuntimeError as refusal:
    print(json.dumps({"steps": len(trace), "named": str(refusal)}))
"""


def test_every_model_goes_on_when_julia_does_not_start(tmp_path: Path) -> None:
    """The executable that the settings name is not there; each model computes on another backend."""
    require_julia_package()
    report = run_in_installation(
        REPOSITORY / "src",
        MODELS,
        environment={
            "PYTHON_JULIACALL_INIT": "yes",
            "PYTHON_JULIACALL_EXE": str(tmp_path / "absent-julia"),
            "PYTHON_JULIACALL_PROJECT": str(tmp_path),
        },
    )
    assert {"adex", "expif", "glif", "wilson_hr"} <= report.keys()
    assert [name for name, answer in report.items() if not answer["agrees"]] == []
    assert [name for name, answer in report.items() if "julia" not in answer["named"].lower()] == []


@pytest.mark.parametrize("source", [None, "module AnotherAccel\nend\n"])
def test_a_model_goes_on_without_a_source_that_julia_takes(
    tmp_path: Path, source: str | None
) -> None:
    """The kernel of the model is missing, or it is one of another name."""
    kernel = "accel/julia/neurons/expif.jl"
    installed = linked_installation(
        tmp_path / "installed", real_files=["neurons/models/expif.py"], withheld=[kernel]
    )
    if source is not None:
        require_julia_package()
        (installed / "sc_neurocore" / kernel).write_text(source, encoding="utf-8")
    answer = run_in_installation(installed, EXPIF)
    assert answer["steps"] == 5
    assert "Julia ExpIF backend" in answer["named"]
