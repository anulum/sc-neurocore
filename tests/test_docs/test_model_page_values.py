# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Values on the model reference pages

"""Hold the default values printed on the model reference pages to the models.

A page states the defaults of a model in tables with a column "Default". The descriptor of
the model holds the same values, and other tests hold the descriptor to the code. A page
that keeps an old value after a model was corrected therefore fails here.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

from sc_neurocore.neurons.model_catalogue import load_descriptor
from sc_neurocore.neurons.model_descriptor import ModelDescriptor
from sc_neurocore.neurons.model_registry import MODEL_MODULES

DOCS = Path(__file__).resolve().parents[2] / "docs" / "api"
_NAME = re.compile(r"`(\w+)`")
_NUMBER = re.compile(r"`?([-−]?\d[\d_]*\.?\d*(?:[eE][-+]?\d+)?)`?(?=\s|$)")


def _descriptors() -> dict[str, ModelDescriptor]:
    """Return the descriptor of every registered model."""
    found = {name: load_descriptor(name) for name in MODEL_MODULES}
    return {name: descriptor for name, descriptor in found.items() if descriptor is not None}


def _printed_defaults(markdown: str) -> Iterator[tuple[str, float]]:
    """Yield each name and number of the tables that have a column "Default"."""
    column = None
    in_table = False
    for line in markdown.splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if not line.startswith("|"):
            in_table = False
        elif not in_table:
            in_table = True
            heads = [index for index, cell in enumerate(cells) if "default" in cell.lower()]
            column = heads[0] if heads else None
        elif column is not None and len(cells) > column:
            name, number = _NAME.fullmatch(cells[0]), _NUMBER.match(cells[column])
            if name and number:
                yield name[1], float(number[1].replace("−", "-"))


def _section_of(name: str, markdown: str) -> str:
    """Return the section of a shared page whose heading ends with the name of the model."""
    parts = re.split(r"^## ", markdown, flags=re.MULTILINE)
    return next(part for part in parts if part.partition("\n")[0].endswith(name))


def test_every_printed_default_is_the_default_of_the_model() -> None:
    """No page prints a default that differs from the one its model declares."""
    descriptors = _descriptors()
    models_of = Counter(descriptor.documentation_slug for descriptor in descriptors.values())
    compared = 0
    differing = {}
    for name, descriptor in descriptors.items():
        slug = descriptor.documentation_slug
        markdown = (DOCS / f"{slug}.md").read_text(encoding="utf-8")
        if models_of[slug] > 1:
            markdown = _section_of(name, markdown)
        declared = {state.name: state.init for state in descriptor.state}
        declared |= {parameter.name: parameter.default for parameter in descriptor.parameters}
        for field, printed in _printed_defaults(markdown):
            value = declared.get(field)
            if isinstance(value, (int, float)):
                compared += 1
                if not math.isclose(printed, value, rel_tol=1e-9, abs_tol=1e-12):
                    differing[f"{name}.{field}"] = (printed, value)
    assert differing == {}
    assert compared > 900


def test_the_tables_are_read_as_they_are_printed() -> None:
    """Units, signs and other columns do not hide or invent a value."""
    page = (
        "| Parameter | Type | Default | Unit |\n"
        "|---|---|---:|---|\n"
        "| `tau` | float | 10.0 ms | ms |\n"
        "| `rest` | float | `−65` | mV |\n"
        "| `mode` | str | `rk4` | |\n"
        "| speed | float | 3.0 | |\n"
        "| `short` |\n"
        "\n"
        "| Symbol | Value |\n"
        "|---|---|\n"
        "| `tau` | 99.0 |\n"
    )
    assert list(_printed_defaults(page)) == [("tau", 10.0), ("rest", -65.0)]
    shared = "# All\n## 1. FirstNeuron\nfirst\n## 2. SecondNeuron\nsecond\n"
    assert _section_of("SecondNeuron", shared) == "2. SecondNeuron\nsecond\n"
