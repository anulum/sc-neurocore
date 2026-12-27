# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Netlists the Studio cannot read safely

"""Netlists that place and route refuses while it reads them."""

from __future__ import annotations

from pathlib import Path

import pytest

from sc_neurocore.studio.synthesis import run_pnr


@pytest.mark.parametrize(
    "content",
    ["[" * 200_000, '{"modules": ' * 200_000, '{"modules": ' + "9" * 5000 + "}"],
    ids=["nested-lists", "nested-objects", "long-number"],
)
def test_a_netlist_beyond_the_reader_is_refused(tmp_path: Path, content: str) -> None:
    """A netlist small enough to read, but not to decode, ends in an answer.

    Parameters
    ----------
    tmp_path : Path
        Folder for the netlist.
    content : str
        Text the JSON reader gives up on.
    """
    netlist = tmp_path / "design.json"
    netlist.write_text(content, encoding="utf-8")
    assert run_pnr(str(netlist), "ice40") == {
        "success": False,
        "error": "PnR input JSON nests too deeply or holds a number with too many digits",
    }
