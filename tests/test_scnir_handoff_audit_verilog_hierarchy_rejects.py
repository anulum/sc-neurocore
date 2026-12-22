# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — SC-NIR handoff audit Verilog tests

"""Reject Verilog files that do not hold the modules the manifest promises."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from sc_neurocore.ir import (
    SCNIRHDLHandoffAuditError,
    SCNIRHierarchyInstance,
    SCNIRHierarchyPort,
    SCNIRSource,
    audit_scnir_hdl_handoff,
    write_scnir,
)
from tests.scnir_handoff_audit_support import (
    HIERARCHY_MODULE,
    TOP_MODULE,
    edit_file,
    mixed_document,
    write_handoff,
    write_mixed_handoff,
)

_SOURCE = "scnir_src_001_pop_lif_spike.v"


@pytest.mark.parametrize(
    "verilog",
    ["", "module scnir_src_001_pop_lif_spike;\nendmodule\n"],
    ids=["empty file", "empty module"],
)
def test_audit_rejects_an_empty_source_module(tmp_path: Path, verilog: str) -> None:
    """A source module without its generator is not the source of the document."""
    handoff = write_mixed_handoff(tmp_path / "handoff")
    (handoff / _SOURCE).write_text(verilog, encoding="utf-8")
    with pytest.raises(SCNIRHDLHandoffAuditError, match=f"{_SOURCE} does not hold the source"):
        audit_scnir_hdl_handoff(handoff)


def test_audit_rejects_a_source_module_with_another_seed(tmp_path: Path) -> None:
    """A source module that starts elsewhere gives other bits than the document says."""
    handoff = write_mixed_handoff(tmp_path / "handoff")
    edit_file(handoff / _SOURCE, "SEED = 16'h005C", "SEED = 16'h005D")
    with pytest.raises(SCNIRHDLHandoffAuditError, match="generates for 'pop.lif.spike'"):
        audit_scnir_hdl_handoff(handoff)


def test_audit_rejects_a_stream_without_a_generated_source(tmp_path: Path) -> None:
    """A replayed stream has no module that a handoff could hold."""
    handoff = write_mixed_handoff(tmp_path / "handoff")
    document = mixed_document()
    replayed = replace(
        document.streams[0], source=SCNIRSource(kind="replay", replay_uri="states.json")
    )
    write_scnir(
        handoff / "scnir_document.json",
        replace(document, streams=(replayed, *document.streams[1:])),
    )
    with pytest.raises(SCNIRHDLHandoffAuditError, match="without a generated source: .*'replay'"):
        audit_scnir_hdl_handoff(handoff)


@pytest.mark.parametrize(
    ("verilog", "message"),
    [
        ("module sc_nir_weight_rom; endmodule\n", "weight ROM is missing port 'addr'"),
        ("module sc_nir_weight_rom (input wire addr);\n", "weight ROM is missing port 'data'"),
        (
            "// module sc_nir_weight_rom (input wire addr, output wire data);\n",
            "weight ROM does not declare module 'sc_nir_weight_rom'",
        ),
        (
            "module sc_nir_weight_rom (input wire addr /* , output wire\ndata */);\n",
            "weight ROM is missing port 'data'",
        ),
    ],
)
def test_audit_rejects_a_weight_rom_without_its_ports(
    tmp_path: Path, verilog: str, message: str
) -> None:
    """The ROM must declare address and data outside of comments."""
    handoff = write_mixed_handoff(tmp_path / "handoff")
    (handoff / "sc_nir_weight_rom.v").write_text(verilog, encoding="utf-8")
    with pytest.raises(SCNIRHDLHandoffAuditError, match=message):
        audit_scnir_hdl_handoff(handoff)


@pytest.mark.parametrize(
    ("verilog", "message"),
    [
        ("// empty\n", "does not declare module 'mixed_audit_net_core'"),
        (
            HIERARCHY_MODULE.replace("mixed_audit_net_core", "mixed_audit_net_core_b"),
            "does not declare module 'mixed_audit_net_core'",
        ),
        ("module mixed_audit_net_core;\nendmodule\n", "is missing port 'li_state_i'"),
        (
            HIERARCHY_MODULE.replace("[15:0] weight_i", "[15:0] bias_i // was weight_i"),
            "is missing port 'weight_i'",
        ),
    ],
    ids=["no module", "longer name", "no ports", "port only in comment and body"],
)
def test_audit_rejects_a_hierarchy_module_without_its_ports(
    tmp_path: Path, verilog: str, message: str
) -> None:
    """A hierarchy module must declare its own name and every port of the document."""
    handoff = write_mixed_handoff(tmp_path / "handoff")
    (handoff / "mixed_audit_net_core.v").write_text(verilog, encoding="utf-8")
    with pytest.raises(SCNIRHDLHandoffAuditError, match=message):
        audit_scnir_hdl_handoff(handoff)


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("module mixed_audit_net;", "module other_net;", "top module does not declare module"),
        (
            "    mixed_audit_net_core mixed_audit_net_core_hierarchy_inst (",
            "    mixed_audit_net_core another_inst (",
            "missing hierarchy instance 'mixed_audit_net_core_hierarchy_inst'",
        ),
        (
            "        .li_state_i(mixed_audit_net_core__li_state_i),\n",
            "",
            "hierarchy_inst' missing port 'li_state_i'",
        ),
        (
            "        .li_state_i(mixed_audit_net_core__li_state_i),\n",
            "        // .li_state_i(mixed_audit_net_core__li_state_i),\n",
            "hierarchy_inst' missing port 'li_state_i'",
        ),
        (
            "    localparam integer SCNIR_STREAM_COUNT = 3;\n",
            "",
            "top module missing 'localparam integer SCNIR_STREAM_COUNT = 3;'",
        ),
    ],
)
def test_audit_rejects_a_changed_top_module(
    tmp_path: Path, old: str, new: str, message: str
) -> None:
    """The top module declares its name and counts and connects each hierarchy port."""
    handoff = write_mixed_handoff(tmp_path / "handoff")
    edit_file(handoff / "mixed_audit_net.v", old, new)
    with pytest.raises(SCNIRHDLHandoffAuditError, match=message):
        audit_scnir_hdl_handoff(handoff)


def test_audit_reads_the_ports_of_each_instance_on_its_own(tmp_path: Path) -> None:
    """A port that only another instance connects is missing."""
    document = mixed_document()
    port = SCNIRHierarchyPort(
        port_name="weight_i",
        direction="input",
        stream_id="conn.li_to_lif.weight",
        signal_kind="weight",
        bit_width=16,
    )
    second = SCNIRHierarchyInstance(instance_id="top.second", module_name="second", ports=(port,))
    top_module = TOP_MODULE.replace(
        "endmodule",
        "    second second_hierarchy_inst (\n        .bias_i(16'sd0)\n    );\nendmodule",
    )
    handoff = write_handoff(
        tmp_path / "handoff",
        replace(document, hierarchy=(*document.hierarchy, second)),
        top_module=top_module,
    )
    (handoff / "mixed_audit_net_core.v").write_text(HIERARCHY_MODULE, encoding="utf-8")
    (handoff / "second.v").write_text(
        "module second (input wire signed [15:0] weight_i);\nendmodule\n", encoding="utf-8"
    )

    with pytest.raises(
        SCNIRHDLHandoffAuditError, match="'second_hierarchy_inst' missing port 'weight_i'"
    ):
        audit_scnir_hdl_handoff(handoff)

    edit_file(handoff / "mixed_audit_net.v", ".bias_i(", ".weight_i(")
    assert audit_scnir_hdl_handoff(handoff).hierarchy_instance_count == 2
