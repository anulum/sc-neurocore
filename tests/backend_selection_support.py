# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — An installation with a table of measured orders, for the tests of its selection

"""Ask the backend selection of an installation that ships a table of the test."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tests.studio_linked_installation import linked_installation, run_in_installation

HOST = "Fixture CPU 9000 @ 3.00GHz"
DCLS = "dcls_max_forward_batch_q88"
ADC = "adc_to_spike_windows_q"
MIXED = "mixed_dense_forward_batch_q88_q1616"

#: A fixture table in the packaged form: three unrecorded kernels on one host, and one kernel measured at two levels.
TABLE = {
    "schema_version": "sc-neurocore.measured-backend-orders.v1",
    "entries": [
        {
            "kernel": DCLS,
            "cpu_model": HOST,
            "isa_level": "unrecorded",
            "order": ["rust", "julia", "mojo", "go"],
        },
        {
            "kernel": ADC,
            "cpu_model": HOST,
            "isa_level": "unrecorded",
            "order": ["mojo", "rust", "python"],
        },
        {
            "kernel": MIXED,
            "cpu_model": HOST,
            "isa_level": "unrecorded",
            "order": ["julia", "rust", "go"],
        },
        {
            "kernel": "levelled",
            "cpu_model": HOST,
            "isa_level": "x86-64-v2",
            "order": ["go", "rust"],
        },
        {
            "kernel": "levelled",
            "cpu_model": HOST,
            "isa_level": "x86-64-v4",
            "order": ["mojo", "go"],
        },
    ],
    "left_out": [],
}

_TABLE_FILE = "accel/measured_backend_orders.json"

_ASK = """
import json, sys
from sc_neurocore.accel import backend_selection
answers = []
for name, arguments, options in json.loads(sys.argv[1]):
    options = {key: tuple(value) if key == "static" else value for key, value in options.items()}
    try:
        answers.append(getattr(backend_selection, name)(*arguments, **options))
    except ValueError as error:
        answers.append(str(error))
print(json.dumps({"answers": answers}))
"""

#: One call: the name of a public function, its arguments and its options.
Question = tuple[str, list[str], dict[str, Any]]


def ask(root: Path, table: str | None, questions: list[Question]) -> list[Any]:
    """Ask an installation whose table of measured orders has the given text.

    Parameters
    ----------
    root : Path
        An empty directory of the test.
    table : str or None
        Text of the packaged table, or ``None`` for an installation without one.
    questions : list of tuple
        The calls, all made in one interpreter.

    Returns
    -------
    list
        The answer of each call, or the text of its refusal.
    """
    source = linked_installation(root, real_files=[], withheld=[_TABLE_FILE])
    if table is not None:
        (source / "sc_neurocore" / _TABLE_FILE).write_text(table, encoding="utf-8")
    answers = run_in_installation(source, _ASK, json.dumps(questions))["answers"]
    assert isinstance(answers, list) and len(answers) == len(questions)
    return answers


def select(kernel: str, **options: Any) -> Question:
    """Ask for the dispatch order of a kernel, on the host of the table unless told otherwise."""
    return ("select_backend_order", [kernel], {"cpu": HOST, **options})


__all__ = ["ADC", "DCLS", "HOST", "MIXED", "TABLE", "Question", "ask", "select"]
