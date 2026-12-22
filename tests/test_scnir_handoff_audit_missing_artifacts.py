# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — SC-NIR handoff audit missing file tests

"""Reject a handoff directory that lacks one of its files."""

from __future__ import annotations

from pathlib import Path

import pytest

from sc_neurocore.ir import SCNIRHDLHandoffAuditError, audit_scnir_hdl_handoff
from tests.scnir_handoff_audit_support import write_mixed_handoff


@pytest.mark.parametrize(
    ("name", "label"),
    [
        ("scnir_document.json", "SC-NIR document"),
        ("scnir_source_manifest.json", "SC-NIR source manifest"),
        ("mixed_audit_net.v", "top module"),
        ("sc_nir_weight_rom.v", "weight ROM"),
        (
            "scnir_src_002_conn_li_to_lif_weight.v",
            "source module file for conn.li_to_lif.weight",
        ),
        ("mixed_audit_net_core.v", "hierarchy module file mixed_audit_net_core.v"),
    ],
)
def test_audit_rejects_a_missing_file(tmp_path: Path, name: str, label: str) -> None:
    """Each file of the handoff is required and named when it is absent."""
    handoff = write_mixed_handoff(tmp_path / "handoff")
    (handoff / name).unlink()
    with pytest.raises(SCNIRHDLHandoffAuditError, match=f"missing {label}: .*{name}"):
        audit_scnir_hdl_handoff(handoff)
