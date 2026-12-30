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


@pytest.mark.parametrize("name", FILES_OF_4_3_0)
def test_only_the_search_for_julia_changed(name: str) -> None:
    """Where this fails, the model computes something else: take its row out of the table."""
    content = (FOLDER / f"{name}.py").read_bytes()
    rest = _without_the_loader(content.decode("utf-8"))
    assert hashlib.sha256(rest.encode("utf-8")).hexdigest() == RECORD["files"][name]
    assert hashlib.sha256(content).hexdigest() != FILES_OF_4_3_0[name]


def test_the_table_and_its_record_name_the_same_models() -> None:
    """Every row has the digest of the unchanged rest."""
    assert set(FILES_OF_4_3_0) == set(RECORD["files"])
    assert len(FILES_OF_4_3_0) == 25


def test_a_file_counts_for_its_own_model_only() -> None:
    """The digest of another model, of another file or of nothing is refused."""
    adex = FILES_OF_4_3_0["adex"]
    assert computes_the_same("sc_neurocore.neurons.models.adex", adex)
    assert not computes_the_same("sc_neurocore.neurons.models.expif", adex)
    assert not computes_the_same("sc_neurocore.neurons.models.adex", "0" * 64)
    assert not computes_the_same("sc_neurocore.neurons.models.lapicque", None)
