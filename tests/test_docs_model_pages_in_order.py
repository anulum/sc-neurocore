# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Pages of the model catalogue run from their first example to their last

"""Run the examples of every model page in order, each page in a Python process of its own."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.test_docs_printed_examples import PAGES as PRINTED
from tests.test_docs_tutorials_in_order import MODELS, check_page, pages_with_examples

#: Model pages whose examples do not run from top to bottom yet. The work on the catalogue goes
#: through these pages one by one; the table only gets shorter.
LEFT_OUT = (
    "api/models/arcane_neuron.md",
    "api/models/astrocyte_adapter.md",
    "api/models/astrocyte_lif.md",
    "api/models/bk_neuron.md",
    "api/models/brunel_network.md",
    "api/models/chay.md",
    "api/models/connor_stevens.md",
    "api/models/ermentrout_kopell.md",
    "api/models/fitzhugh_nagumo.md",
    "api/models/fitzhugh_rinzel.md",
    "api/models/hindmarsh_rose.md",
    "api/models/hodgkin_huxley.md",
    "api/models/hybrid_fisher_posner_lif.md",
    "api/models/inhomogeneous_poisson.md",
    "api/models/inner_hair_cell.md",
    "api/models/izhikevich.md",
    "api/models/izhikevich2007.md",
    "api/models/klif.md",
    "api/models/leaky_compete_fire.md",
    "api/models/lnm.md",
    "api/models/loihi_cuba.md",
    "api/models/merkel_cell.md",
    "api/models/morris_lecar.md",
    "api/models/olfactory_receptor.md",
    "api/models/outer_hair_cell.md",
    "api/models/retinal_ganglion.md",
    "api/models/rod_photoreceptor.md",
    "api/models/siegert.md",
    "api/models/superspike_neuron.md",
    "api/models/truenorth.md",
    "api/models/ttype_ca_neuron.md",
    "api/models/wendling.md",
)
PAGES = [
    name
    for name in pages_with_examples()
    if name.startswith(MODELS) and name not in LEFT_OUT and name not in PRINTED
]


@pytest.mark.parametrize("name", PAGES)
def test_a_model_page_runs_from_top_to_bottom(name: str, tmp_path: Path) -> None:
    """Every example runs after the ones above it and prints the output the page states.

    Parameters
    ----------
    name : str
        Path of the page below the folder of the documents.
    tmp_path : Path
        Empty folder in which the examples run.
    """
    check_page(name, tmp_path)


def test_only_model_pages_with_examples_are_left_out() -> None:
    """A page that is gone, or whose last example is gone, leaves the table too."""
    assert {name for name in pages_with_examples() if name.startswith(MODELS)} >= set(LEFT_OUT)
    assert not set(LEFT_OUT) & set(PRINTED)
