# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — SC-NIR handoff audit input and source row tests

"""Reject external inputs with gaps and source rows that differ from their stream."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import pytest

from sc_neurocore.ir import SCNIRHDLHandoffAuditError, audit_scnir_hdl_handoff
from tests.scnir_handoff_audit_support import edit_manifest, write_mixed_handoff

_THRESHOLD = {
    "kind": "threshold",
    "position": "source",
    "comparison": "greater_than",
    "values": [0.25],
}


@pytest.mark.parametrize(
    ("index", "values", "message"),
    [
        (0, {"extra": 1}, r"scnir_external_inputs\[0\] keys mismatch"),
        (1, {"source": "sensor_a"}, "duplicate source 'sensor_a'"),
        (1, {"offset": 3}, r"\[1\].offset 3 does not match contiguous offset 2"),
        (1, {"width": 0}, r"\[1\].width must be positive"),
    ],
)
def test_audit_rejects_a_changed_external_input(
    tmp_path: Path, index: int, values: dict[str, object], message: str
) -> None:
    """External inputs are distinct and cover the input vector without a gap."""
    handoff = write_mixed_handoff(tmp_path / "handoff")
    edit_manifest(handoff, lambda m: m["scnir_external_inputs"][index].update(values))
    with pytest.raises(SCNIRHDLHandoffAuditError, match=message):
        audit_scnir_hdl_handoff(handoff)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda rows: rows[0].update(unexpected=1), r"sources\[0\] keys mismatch"),
        (lambda rows: rows[0].pop("layer"), r"sources\[0\] keys mismatch"),
        (
            lambda rows: rows[1].update(stream_id="pop.li.state"),
            "duplicate source row for stream_id 'pop.li.state'",
        ),
        (
            lambda rows: rows[0].update(stream_id="pop.ghost.spike"),
            "unknown stream_id 'pop.ghost.spike'",
        ),
        (lambda rows: rows[0].update(layer="lif"), r"sources\[0\].layer 'lif'"),
        (lambda rows: rows[0].update(sobol_dimension=99), "sobol_dimension 99"),
        (lambda rows: rows[1].update(seed=91), r"sources\[1\].seed 91"),
        (lambda rows: rows[2].update(transforms=[_THRESHOLD]), r"sources\[2\].transforms"),
        (lambda rows: rows[0].update(tap_mask=0xB400), "tap_mask 46080"),
        (
            lambda rows: rows[0].update(module_name="scnir_src_001_pop_lif_spike"),
            "module_name 'scnir_src_001_pop_lif_spike' does not match stream 'pop.li.state'",
        ),
    ],
)
def test_audit_rejects_a_changed_source_row(
    tmp_path: Path, change: Callable[[list[dict[str, Any]]], object], message: str
) -> None:
    """Every value of a source row is the one the document generates."""
    handoff = write_mixed_handoff(tmp_path / "handoff")
    edit_manifest(handoff, lambda m: change(m["sources"]))
    with pytest.raises(SCNIRHDLHandoffAuditError, match=message):
        audit_scnir_hdl_handoff(handoff)
