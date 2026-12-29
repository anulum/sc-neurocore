# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the hardware name that a model gives itself

"""Compile models under the name that is made from their own."""

from __future__ import annotations

import re

import pytest

from sc_neurocore.neurons.equation_refusals import EquationRefusal
from sc_neurocore.neurons.universal_dsl import UniversalNeuron, list_bundled_schemas


def _module(neuron: UniversalNeuron) -> str:
    """Return the name of the module that a model compiles to without a stated name.

    The words are wide enough for every constant of the bundled models, up to a million.
    """
    found = re.search(r"^module (\S+)", neuron.to_verilog(data_width=48, fraction=16), re.M)
    assert found is not None
    return found[1]


def _named(name: str) -> UniversalNeuron:
    """Describe a decay to zero under a name."""
    return UniversalNeuron.from_dict(
        {
            "metadata": {"schema_version": 1, "name": name},
            "state": {"v": 1.0},
            "parameters": {"rate": 0.5},
            "dynamics": {"v": "-rate * v"},
            "integration": {"dt": 0.5, "method": "euler"},
        }
    )


def test_every_bundled_model_that_runs_compiles_under_its_own_name() -> None:
    """No bundled model needs a module name from the caller."""
    names = {}
    for schema in list_bundled_schemas():
        try:
            neuron = UniversalNeuron.from_schema(schema)
        except EquationRefusal:
            continue
        names[schema] = _module(neuron)
    assert names["wang_buzsaki"] == "sc_wang_buzsaki"
    assert names["lif"] == "sc_lif"
    assert len(names) > 60 and len(set(names.values())) == len(names)


@pytest.mark.parametrize(
    ("name", "module"),
    [
        ("Hodgkin-Huxley Type 2", "sc_hodgkin_huxley_type_2"),
        ("Wang-Buzsáki", "sc_wang_buzsaki"),
        ("Šotek (2026)", "sc_sotek_2026"),
        ("Ca²⁺ gate", "sc_ca2_gate"),
        ("Łukasz Straße", "sc_lukasz_strasse"),
        ("Sørensen-Æther", "sc_sorensen_aether"),
    ],
)
def test_a_name_keeps_its_letters_in_their_plain_form(name: str, module: str) -> None:
    """A letter with an accent becomes the letter, and a sign outside ASCII is left out."""
    assert _module(_named(name)) == module


@pytest.mark.parametrize("name", ["нейрон", "神経", "Ca²⁺ β gate"])
def test_a_name_in_other_letters_asks_for_a_module_name(name: str) -> None:
    """No letter is dropped, and the model compiles under the name that is stated."""
    neuron = _named(name)
    with pytest.raises(EquationRefusal, match=f"model name '{re.escape(name)}' has letters that"):
        neuron.to_verilog()
    assert "module sc_gate" in neuron.to_verilog("sc_gate", data_width=32, fraction=16)
