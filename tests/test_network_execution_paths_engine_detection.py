# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — A network finds the engine, or goes on without it

"""A network finds the engine as a package or as one module, and runs in Python without one.

Each host is a real one: an interpreter in which the engine is not installed, or an installation
with an engine file in front of the installed engine. The run happens there in an interpreter of
its own.
"""

from __future__ import annotations

from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
from typing import Any

import pytest

from sc_neurocore.network import Network, Population
from tests.engine_requirement import require_engine
from tests.network_loop_choice import loop_of_a_run
from tests.studio_linked_installation import linked_installation, run_in_installation
from tests.studio_reduced_interpreter import reduced_interpreter, run_in_reduced_interpreter

#: Run the same network once for each backend named; report the refusal, whether the Python loop
#: printed its progress, the voltages, and the file of the engine that was imported.
RUN = """
import contextlib
import io
import json
import sys

from sc_neurocore.network import Network, Population

runs = []
for backend in sys.argv[1:]:
    population = Population("SCLapicqueLIFNeuron", 2)
    shown, refusal = io.StringIO(), ""
    with contextlib.redirect_stdout(shown):
        try:
            Network(population).run(0.005, dt=0.001, backend=backend, progress=True)
        except RuntimeError as error:
            refusal = str(error)
    runs.append([refusal, bool(shown.getvalue()), population.voltages.tolist()])
engine = getattr(sys.modules.get("sc_neurocore_engine"), "__file__", None)
print(json.dumps({"runs": runs, "engine": engine}))
"""
#: What a host without a usable engine answers to the backends rust, auto and rust: it refuses the
#: engine by name every time and computes the automatic choice in Python.
WITHOUT_AN_ENGINE: dict[str, Any] = {
    "runs": [
        ["Rust engine not available", False, [0.0, 0.0]],
        ["", True, [0.0, 0.0]],
        ["Rust engine not available", False, [0.0, 0.0]],
    ],
    "engine": None,
}


def test_without_the_engine_rust_is_refused_and_auto_runs_in_python(tmp_path: Path) -> None:
    """Where the engine is not installed, nothing but the forced backend fails.

    Parameters
    ----------
    tmp_path : Path
        Folder of the test, for an interpreter in which the engine is not installed.
    """
    python = reduced_interpreter(tmp_path / "plain", withheld=["sc-neurocore-engine"])
    assert run_in_reduced_interpreter(python, RUN, "rust", "auto", "rust") == WITHOUT_AN_ENGINE


def test_a_damaged_engine_is_no_engine(tmp_path: Path) -> None:
    """An engine file that does not load leaves the network as it is without one.

    Parameters
    ----------
    tmp_path : Path
        Folder of the test, for an installation with the damaged file.
    """
    source = linked_installation(tmp_path, real_files=())
    (source / f"sc_neurocore_engine{EXTENSION_SUFFIXES[0]}").write_bytes(b"not a library")
    assert run_in_installation(source, RUN, "rust", "auto", "rust") == WITHOUT_AN_ENGINE


def test_an_engine_built_as_one_module_runs_the_network(tmp_path: Path) -> None:
    """The runner is also found where the compiled engine is itself the top-level module.

    Parameters
    ----------
    tmp_path : Path
        Folder of the test, for an installation with the engine as one file.
    """
    compiled = Path(str(require_engine().__file__))
    source = linked_installation(tmp_path, real_files=())
    flat = source / compiled.name
    flat.symlink_to(compiled)
    answer = run_in_installation(source, RUN, "rust", "auto")
    assert answer == {"runs": [["", False, [0.0, 0.0]]] * 2, "engine": str(flat)}


@pytest.mark.parametrize("model", ["SCLapicqueLIFNeuron", "McCullochPittsNeuron"])
def test_auto_takes_the_engine_for_a_model_that_it_lists(model: str) -> None:
    """The engine lists its models with or without the ending ``Neuron``.

    Parameters
    ----------
    model : str
        A model; the engine calls the first one ``SCLapicqueLIF``.
    """
    listed = require_engine().NetworkRunner.supported_models()
    assert (model in listed) is (model == "McCullochPittsNeuron")
    assert loop_of_a_run(Network(Population(model, 2))) == "native"


@pytest.mark.parametrize("model", ["SCSymmetricQuadraticIFNeuron", "SiegertTransferFunction"])
def test_auto_runs_a_model_that_the_engine_does_not_list_in_python(model: str) -> None:
    """Nothing else speaks against the engine for these two, but it does not list them.

    Parameters
    ----------
    model : str
        A model with no state besides its voltage.
    """
    listed = require_engine().NetworkRunner.supported_models()
    assert not {model, model.removesuffix("Neuron")} & set(listed)
    assert loop_of_a_run(Network(Population(model, 2))) == "python"


def test_a_forced_engine_names_the_model_that_it_does_not_know() -> None:
    """The refusal of the engine itself reaches the caller."""
    require_engine()
    network = Network(Population("SiegertTransferFunction", 2))
    with pytest.raises(ValueError, match="Unsupported model: 'SiegertTransferFunction'"):
        network.run(0.005, dt=0.001, backend="rust")
