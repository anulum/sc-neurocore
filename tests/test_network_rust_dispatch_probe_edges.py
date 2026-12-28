# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Models that the native run cannot build, step or repeat

"""What the dispatch finds out about a model by building and stepping one.

The models come from the published catalogue, or are added to the catalogue of an installation
(:mod:`tests.network_added_models_installation`) where it has none of the kind. An answer is
remembered for the length of a process, so each question goes to an interpreter in which nobody has
asked before.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sc_neurocore.network.rust_dispatch import draws_process_random, evolving_state, neuron_vector
from tests.network_added_models_installation import MODULE, added_models_installation
from tests.studio_linked_installation import run_in_installation

#: Ask about models, and about slotted neurons before and after a change, and report whether the
#: process-wide generators stand where they stood.
ASK = """
import json
import random
import weakref

import numpy as np

from sc_neurocore.network import Population
from sc_neurocore.network.rust_dispatch import (
    draws_process_random,
    evolving_state,
    population_divergence,
)


def streams():
    return np.random.get_state()[1].tobytes(), np.random.get_state()[2], random.getstate()


before = streams()
models = {
    name: [
        evolving_state(name),
        draws_process_random(name),
        population_divergence(Population(name, 2, params=parameters)),
    ]
    for name, parameters in {
        "BatchOnlyNeuron": None,
        "CazellesMap": None,
        "CazellesMapNeuron": None,
        "FractionalLIFNeuron": None,
        "GalvesLocherbachNeuron": None,
        "McCullochPittsNeuron": None,
        "NeedsThreshold": {"threshold": 2.0},
        "SlottedNeuron": None,
    }.items()
}
slotted = {}
for name in ("v", "spare"):
    population = Population("SlottedNeuron", 2)
    setattr(population.neurons[1], name, 1.0)
    slotted[name] = population_divergence(population)
population = Population("SlottedNeuron", 2)
reference = weakref.ref(population.neurons[1])
slotted["referenced"] = population_divergence(population)
print(json.dumps({"models": models, "slotted": slotted, "still": streams() == before}))
"""

#: Ask about a model, change its file so that a step moves one more attribute, load the file again
#: and ask again.
EDIT = """
import importlib
import json
from pathlib import Path

from sc_neurocore.network import Population
from sc_neurocore.network.rust_dispatch import evolving_state, population_divergence
from sc_neurocore.neurons import models


def ask():
    return [evolving_state("CazellesMap"), population_divergence(Population("CazellesMap", 2))]


first = ask()
module = importlib.import_module("sc_neurocore.neurons.models.{module}")
file = Path(module.__file__)
text = file.read_text(encoding="utf-8")
assert text.count("self.v = after") == 1
file.write_text(text.replace("self.v = after", "self.v = self.last = after"), encoding="utf-8")
models.CazellesMap = importlib.reload(module).CazellesMap
print(json.dumps({"first": first, "second": ask()}))
""".replace("{module}", MODULE)


@pytest.fixture(scope="module")
def answers(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Ask about the models in an installation with the added ones.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        Maker of folders for the module.

    Returns
    -------
    dict[str, Any]
        For each model the state that moves besides ``v``, whether it draws from a process-wide
        generator and the reason against the native run; the reasons for changed slotted neurons;
        and whether the generators were left alone.
    """
    installation = added_models_installation(tmp_path_factory.mktemp("added"))
    return run_in_installation(installation, ASK)


def test_a_model_without_a_descriptor_has_no_known_state() -> None:
    """A name the catalogue does not describe has no evolving-state answer and no draws."""
    assert evolving_state("NoSuchCatalogueModel") is None
    assert draws_process_random("NoSuchCatalogueModel") is False


def test_a_model_without_a_step_cannot_be_probed(answers: dict[str, Any]) -> None:
    """A model that computes only whole traces has no evolving-state answer.

    Parameters
    ----------
    answers : dict[str, Any]
        Answers of the installation.
    """
    state, draws, reason = answers["models"]["BatchOnlyNeuron"]
    assert (state, draws) == (None, False)
    assert "model 'BatchOnlyNeuron' cannot be stepped" in reason


def test_a_model_that_needs_arguments_is_refused(answers: dict[str, Any]) -> None:
    """A model the bridge cannot build without arguments is not one it can stand in for.

    Parameters
    ----------
    answers : dict[str, Any]
        Answers of the installation.
    """
    state, draws, reason = answers["models"]["NeedsThreshold"]
    assert (state, draws) == (None, False)
    assert "cannot build from its name alone" in reason


def test_a_model_refusing_the_probe_drive_is_not_dispatched(answers: dict[str, Any]) -> None:
    """The catalogue's Cazelles map raises where a drive takes it out of its interval.

    The added map of the same equations stays where it is instead, and is accepted.

    Parameters
    ----------
    answers : dict[str, Any]
        Answers of the installation.
    """
    state, draws, reason = answers["models"]["CazellesMapNeuron"]
    assert (state, draws) == (None, False)
    assert "cannot be stepped" in reason
    assert answers["models"]["CazellesMap"] == [[], False, ""]


def test_process_randomness_without_hidden_state_is_a_divergence(answers: dict[str, Any]) -> None:
    """A model that only draws global noise is refused, and the probe leaves the streams intact.

    Parameters
    ----------
    answers : dict[str, Any]
        Answers of the installation.
    """
    state, draws, reason = answers["models"]["GalvesLocherbachNeuron"]
    assert (state, draws) == ([], True)
    assert "process-wide random generators" in reason
    assert answers["still"] is True


def test_a_memory_that_only_a_weak_drive_fills_is_found(answers: dict[str, Any]) -> None:
    """The fractional neuron remembers its voltages; firing in every step leaves only zeros.

    Parameters
    ----------
    answers : dict[str, Any]
        Answers of the installation.
    """
    state, _, reason = answers["models"]["FractionalLIFNeuron"]
    assert state == ["_history"]
    assert "evolves _history besides v" in reason


def test_a_model_that_takes_only_counts_is_accepted(answers: dict[str, Any]) -> None:
    """The McCulloch-Pitts neuron refuses a fractional input, which says nothing of its state.

    Parameters
    ----------
    answers : dict[str, Any]
        Answers of the installation.
    """
    assert answers["models"]["McCullochPittsNeuron"] == [[], False, ""]


def test_a_model_without_an_instance_dictionary_is_compared_by_its_slots(
    answers: dict[str, Any],
) -> None:
    """A slotted model carries no ``__dict__``, and must not read as carrying nothing.

    Reading only ``vars`` would make every slotted population compare empty against empty and
    dispatch: a wrong "yes", the one direction this check may never take. A slot that nobody filled
    is absent on both sides, and filling it is a difference. A weak reference that somebody holds to
    a neuron stands in a slot too, and is no difference.

    Parameters
    ----------
    answers : dict[str, Any]
        Answers of the installation.
    """
    assert answers["models"]["SlottedNeuron"] == [[], False, ""]
    assert "carries v," in answers["slotted"]["v"]
    assert "carries spare," in answers["slotted"]["spare"]
    assert answers["slotted"]["referenced"] == ""


def test_the_state_probe_answers_for_the_model_the_name_resolves_to_now(tmp_path: Path) -> None:
    """A remembered answer belongs to the model that gave it, not only to its name.

    Somebody who edits a model and loads it again asks about another class under the same name.

    Parameters
    ----------
    tmp_path : Path
        Folder of the test, for an installation whose model file may change.
    """
    answer = run_in_installation(added_models_installation(tmp_path), EDIT)
    assert answer["first"] == [[], ""]
    state, reason = answer["second"]
    assert state == ["last"]
    assert "evolves last besides v" in reason


@pytest.mark.parametrize("values", [[1.0, 2.0], np.array([1, 0], dtype=np.uint8)])
def test_a_vector_with_a_value_per_neuron_keeps_its_values_and_type(values: Any) -> None:
    """The array is contiguous, as the engine wants it.

    Parameters
    ----------
    values : Any
        One value for each of two neurons.
    """
    vector = neuron_vector(np.repeat(values, 2)[::2], 2, "the currents")
    assert vector.tolist() == list(values)
    assert vector.dtype == np.asarray(values).dtype
    assert vector.flags["C_CONTIGUOUS"]


@pytest.mark.parametrize("values", [[], [1.0], [1.0, 2.0, 3.0], [[1.0, 2.0]], 4.0])
def test_a_vector_with_another_count_is_refused(values: Any) -> None:
    """The refusal says which values and how many there should be.

    Parameters
    ----------
    values : Any
        Anything but one value for each of two neurons.
    """
    with pytest.raises(ValueError, match=r"the voltages have shape .*, expected \(2,\)"):
        neuron_vector(values, 2, "the voltages")
