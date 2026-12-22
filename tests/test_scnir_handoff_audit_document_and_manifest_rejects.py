# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — SC-NIR handoff audit document and manifest tests

"""Reject absent, unreadable or inconsistent documents and manifests."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import pytest

from sc_neurocore.ir import SCNIRHDLHandoffAuditError, audit_scnir_hdl_handoff
from tests.scnir_handoff_audit_support import edit_manifest, write_manifest, write_mixed_handoff


def test_audit_rejects_missing_directory(tmp_path: Path) -> None:
    """A path without a directory is named."""
    with pytest.raises(SCNIRHDLHandoffAuditError, match="handoff directory does not exist"):
        audit_scnir_hdl_handoff(tmp_path / "absent")


@pytest.mark.parametrize("name", ["scnir_document.json", "scnir_source_manifest.json"])
def test_audit_rejects_unparsable_json(tmp_path: Path, name: str) -> None:
    """The document and the manifest must be JSON."""
    handoff = write_mixed_handoff(tmp_path / "handoff")
    (handoff / name).write_text("{not json", encoding="utf-8")
    with pytest.raises(SCNIRHDLHandoffAuditError, match=f"invalid {name}"):
        audit_scnir_hdl_handoff(handoff)


def test_audit_rejects_non_object_manifest(tmp_path: Path) -> None:
    """A JSON array is no manifest."""
    handoff = write_mixed_handoff(tmp_path / "handoff")
    write_manifest(handoff, [])
    with pytest.raises(SCNIRHDLHandoffAuditError, match="must be a JSON object"):
        audit_scnir_hdl_handoff(handoff)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda m: m.update(unexpected=1), r"missing=\[\], unknown=\['unexpected'\]"),
        (lambda m: m.pop("q_format"), r"missing=\['q_format'\], unknown=\[\]"),
        (
            lambda m: m.update(schema_version="sc-neurocore.scnir.hdl-sources.v0.1"),
            "schema_version must be",
        ),
        (lambda m: m.update(module_name=""), "module_name must be a non-empty string"),
        (lambda m: m.update(q_format=88), "q_format must be a non-empty string"),
        (lambda m: m.update(bitstream_length="512"), "bitstream_length must be an integer"),
        (lambda m: m.update(bitstream_length=0), "bitstream_length must be positive"),
        (lambda m: m.update(total_neurons=True), "total_neurons must be an integer"),
        (lambda m: m.update(total_synapses=-1), "total_synapses must be non-negative"),
        (lambda m: m.update(scnir_stream_count=99), "99 does not match document stream count 3"),
        (lambda m: m.update(sources="none"), "sources must be a sequence"),
        (lambda m: m.update(sources=[1, 2, 3]), r"sources\[0\] must be a JSON object"),
        (lambda m: m["sources"].pop(), "sources length 2 does not match"),
        (lambda m: m["scnir_signal_kinds"].update(spike=2), "scnir_signal_kinds"),
        (
            lambda m: m["scnir_signal_routes"].update(analogue_state="weighted_event_aer"),
            "scnir_signal_routes",
        ),
        (lambda m: m.update(interconnect="aer"), "scnir_signal_routes"),
        (lambda m: m.update(scnir_hierarchy_instance_count=2), "scnir_hierarchy_instance_count"),
        (lambda m: m.update(scnir_hierarchy_port_count=2), "scnir_hierarchy_port_count"),
        (lambda m: m.update(bitstream_length=256), "SCNIR_BITSTREAM_LENGTH = 256"),
    ],
)
def test_audit_rejects_a_changed_manifest(
    tmp_path: Path, change: Callable[[dict[str, Any]], object], message: str
) -> None:
    """Each header value must have its type and agree with the document."""
    handoff = write_mixed_handoff(tmp_path / "handoff")
    edit_manifest(handoff, change)
    with pytest.raises(SCNIRHDLHandoffAuditError, match=message):
        audit_scnir_hdl_handoff(handoff)
