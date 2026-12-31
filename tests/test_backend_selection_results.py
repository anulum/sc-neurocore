# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Reading the packaged measured backend order

"""The selector reads the packaged order table, and nothing else."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sc_neurocore.accel import backend_selection as bs
from sc_neurocore.accel.backend_order import FASTEST_FIRST_BACKENDS
from tests.backend_selection_support import ADC, DCLS, HOST, MIXED, TABLE, Question, ask, select

_ORDERS: Question = ("measured_orders", [], {})


def test_the_committed_table_gives_orders() -> None:
    """The table beside the module is well formed, and every entry of it becomes an order."""
    table = Path(bs.__file__).with_name(bs.TABLE_RESOURCE).read_text(encoding="utf-8")
    packaged = json.loads(table)
    assert packaged["schema_version"] == "sc-neurocore.measured-backend-orders.v1"
    entries = bs.measured_orders()
    assert len(entries) == len(packaged["entries"]) > 0
    assert all(entry.order for entry in entries)


def test_the_table_of_an_installation_gives_its_entries(tmp_path: Path) -> None:
    """Each well-formed entry becomes one measured order."""
    (entries,) = ask(tmp_path, json.dumps(TABLE), [_ORDERS])
    assert [(kernel, level) for kernel, _, level, _ in entries] == [
        (DCLS, "unrecorded"),
        (ADC, "unrecorded"),
        (MIXED, "unrecorded"),
        ("levelled", "x86-64-v2"),
        ("levelled", "x86-64-v4"),
    ]


@pytest.mark.parametrize(
    "table",
    [None, "{not-json", "[]", '{"entries": {}}'],
    ids=["absent", "no-json", "a-list", "entries-of-another-type"],
)
def test_an_absent_or_malformed_table_gives_no_entries(tmp_path: Path, table: str | None) -> None:
    """Dispatch keeps the static order when the table cannot be read; it never raises."""
    entries, order = ask(tmp_path, table, [_ORDERS, select(DCLS, isa_level="x86-64-v4")])
    assert entries == []
    assert order == list(FASTEST_FIRST_BACKENDS)


def test_malformed_entries_are_skipped_and_wellformed_ones_kept(tmp_path: Path) -> None:
    """An entry with a wrong type, an unknown level or an empty order is not an order."""
    good = {"kernel": "k", "cpu_model": HOST, "isa_level": "unrecorded", "order": ["go"]}
    bad = [
        "not-a-mapping",
        {**good, "kernel": 1},
        {**good, "isa_level": "v3"},
        {**good, "order": []},
        {**good, "order": ["go", 2]},
    ]
    (entries,) = ask(tmp_path, json.dumps({"entries": [*bad, good]}), [_ORDERS])
    assert entries == [["k", HOST, "unrecorded", ["go"]]]
