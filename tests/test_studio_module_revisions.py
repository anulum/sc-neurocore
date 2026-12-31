# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — tests for model files that changed without another computation
"""Compare the models that a pack of release 4.3.0 may name with their files of that release."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import pytest

import sc_neurocore.neurons.models as models
from sc_neurocore.studio.module_revisions import FILES_OF_4_3_0, computes_the_same
from tests.studio_linked_installation import linked_installation, run_in_installation

RECORD = json.loads(
    (Path(__file__).parent / "fixtures" / "studio_module_revisions.json").read_text("utf-8")
)
FOLDER = Path(str(models.__file__)).parent


def _without_the_loader(source: str) -> str:
    """Return a file without its imports, its search for Julia and its empty lines."""
    left_out: set[int] = set()
    for node in ast.parse(source).body:
        if isinstance(node, ast.Import | ast.ImportFrom) or (
            isinstance(node, ast.FunctionDef) and node.name == "_ensure_julia_loaded"
        ):
            left_out.update(range(node.lineno, (node.end_lineno or node.lineno) + 1))
    lines = enumerate(source.split("\n"), start=1)
    return "\n".join(line for number, line in lines if number not in left_out and line.strip())


def _as_released(name: str) -> str:
    """Return the installed file with every recorded place as it was in the release."""
    lines = (FOLDER / f"{name}.py").read_text(encoding="utf-8").split("\n")
    for place in reversed(RECORD["passages"][name]):
        start = place["line"] - 1
        assert lines[start : start + len(place["now"])] == place["now"], place["line"]
        lines[start : start + len(place["now"])] = place["then"]
    return "\n".join(lines)


@pytest.mark.parametrize("name", RECORD["passages"])
def test_the_recorded_places_are_all_that_changed(name: str) -> None:
    """Undoing them gives the file of the release, byte for byte."""
    released = hashlib.sha256(_as_released(name).encode("utf-8")).hexdigest()
    assert released == FILES_OF_4_3_0[name]


#: Runs that both files accept: the model, its settings, the input and the steps of a batch, or 0 for single steps.
_ACCEPTED = [
    *[
        ["coba_lif", "COBALIFNeuron", {}, inputs, 400]
        for inputs in ([0.0], [250.0], [600.0], [0.0, 1.5, 0.0], [300.0, 0.5, 2.0], [-400.0])
    ],
    *[
        ["hodgkin_huxley", "HodgkinHuxleyNeuron", {"integrator": integrator}, [current], 40]
        for integrator in ("baseline_euler", "rk4", "rosenbrock")
        for current in (-5.0, 0.0, 10.0, 120.0)
    ],
    *[
        ["morris_lecar", "MorrisLecarNeuron", {"integrator": integrator}, [current], 400]
        for integrator in ("baseline_euler", "rk4", "rosenbrock")
        for current in (-50.0, 0.0, 80.0, 300.0)
    ],
    *[
        [module, neuron, settings, [current], 0]
        for module, neuron in (
            ("ih_neuron", "IhNeuron"),
            ("persistent_na_neuron", "PersistentNaNeuron"),
            ("sk_neuron", "SKNeuron"),
            ("ttype_ca_neuron", "TTypeCaNeuron"),
        )
        for settings in ({}, {"gain": 3.0, "dt": 0.25})
        for current in (-3.0, 0.0, 5.0, 40.0, 1.0e6)
    ],
]
_RUN = """
import importlib, json, sys
results = []
for module, neuron, settings, inputs, steps in json.loads(sys.argv[1]):
    unit = getattr(importlib.import_module("sc_neurocore.neurons.models." + module), neuron)(**settings)
    if steps:
        trace, spikes = unit.simulate(steps, *inputs, backend="python")
        values = [float(value).hex() for value in trace]
    else:
        values, spikes = [], 0
        for _ in range(200):
            spikes += unit.step(*inputs)
            values.append(float(unit.v).hex())
    state = {name: float(value).hex() for name, value in vars(unit).items() if isinstance(value, float)}
    results.append([module, inputs, values, int(spikes), state])
print(json.dumps(results))
"""


def test_every_accepted_run_gives_the_bits_of_the_release(tmp_path: Path) -> None:
    """The files of the release and the installed ones give the same traces, spikes and states.

    The files of the release lie beside the installation and are linked into it: their lines are not
    those of the repository, and a measurement of the coverage must not count them.
    """
    names = list(RECORD["passages"])
    assert {run[0] for run in _ACCEPTED} == set(names)
    present = linked_installation(tmp_path / "present", real_files=[])
    installed = run_in_installation(present, _RUN, json.dumps(_ACCEPTED))
    former = linked_installation(
        tmp_path / "former",
        real_files=[],
        withheld=[f"neurons/models/{name}.py" for name in names],
    )
    for name in names:
        file = tmp_path / f"{name}.py"
        file.write_text(_as_released(name), encoding="utf-8")
        (former / "sc_neurocore/neurons/models" / file.name).symlink_to(file)
    released = run_in_installation(former, _RUN, json.dumps(_ACCEPTED))
    assert installed == released
    assert all(any(run[3] for run in installed if run[0] == name) for name in names)


@pytest.mark.parametrize("name", RECORD["files"])
def test_only_the_search_for_julia_changed(name: str) -> None:
    """Where this fails, the model computes something else: take its row out of the table."""
    content = (FOLDER / f"{name}.py").read_bytes()
    rest = _without_the_loader(content.decode("utf-8"))
    assert hashlib.sha256(rest.encode("utf-8")).hexdigest() == RECORD["files"][name]
    assert hashlib.sha256(content).hexdigest() != FILES_OF_4_3_0[name]


def test_the_table_and_its_record_name_the_same_models() -> None:
    """Every row has the digest of the unchanged rest or the places that changed, and not both."""
    assert len(RECORD["files"]) == 25
    assert len(RECORD["passages"]) == 7
    assert sorted(FILES_OF_4_3_0) == sorted([*RECORD["files"], *RECORD["passages"]])


def test_a_file_counts_for_its_own_model_only() -> None:
    """The digest of another model, of another file or of nothing is refused."""
    adex = FILES_OF_4_3_0["adex"]
    assert computes_the_same("sc_neurocore.neurons.models.adex", adex)
    assert not computes_the_same("sc_neurocore.neurons.models.expif", adex)
    assert not computes_the_same("sc_neurocore.neurons.models.adex", "0" * 64)
    assert not computes_the_same("sc_neurocore.neurons.models.lapicque", None)
