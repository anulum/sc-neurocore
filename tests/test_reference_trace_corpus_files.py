# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of foreign files among the reference traces

"""An installation whose folder of reference traces has one file more."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sc_neurocore.neurons.reference_trace_contracts import REFERENCE_TRACE_SCHEMA_VERSION
from sc_neurocore.neurons.reference_trace_io import list_reference_trace_specs
from tests.studio_linked_installation import linked_installation, run_in_installation

ADDED = "neurons/reference_trace_data/added_by_a_test.json"
PROGRAM = """
import json
from sc_neurocore.neurons.reference_trace_io import list_reference_trace_specs
try:
    print(json.dumps({"names": list_reference_trace_specs()}))
except ValueError as error:
    print(json.dumps({"refused": str(error)}))
"""


def _listed_with(root: Path, payload: dict[str, object]) -> dict[str, object]:
    """List the traces of an installation that has one file more.

    Parameters
    ----------
    root : Path
        An empty directory of the test.
    payload : dict[str, object]
        Content of the file.

    Returns
    -------
    dict[str, object]
        ``names`` of the traces, or ``refused`` with the reason.
    """
    installed = linked_installation(root, real_files=[], withheld=[ADDED])
    (installed / "sc_neurocore" / ADDED).write_text(json.dumps(payload), encoding="utf-8")
    return run_in_installation(installed, PROGRAM)


@pytest.mark.parametrize(
    "payload",
    [
        {"schema_version": REFERENCE_TRACE_SCHEMA_VERSION},
        {"schema_version": "another-schema.v1", "model": {"name": "map"}},
        {"schema_version": REFERENCE_TRACE_SCHEMA_VERSION, "model": {"runner": "hand_model"}},
    ],
    ids=["no-model", "another-schema", "validated-elsewhere"],
)
def test_a_file_that_is_no_trace_of_this_kind_is_left_out(
    tmp_path: Path, payload: dict[str, object]
) -> None:
    """The folder also holds records with a check of their own; they are not listed."""
    assert _listed_with(tmp_path, payload) == {"names": list(list_reference_trace_specs())}


def test_a_trace_for_an_unknown_runner_is_refused(tmp_path: Path) -> None:
    """Nobody would run such a trace, so it does not pass in silence."""
    seen = _listed_with(tmp_path, {"model": {"runner": "unknown"}})
    assert seen == {"refused": "reference trace runner 'unknown' is not supported"}
