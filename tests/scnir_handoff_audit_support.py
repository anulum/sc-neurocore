# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — SC-NIR handoff directory for the audit tests

"""Write a small SC-NIR handoff directory that the audit accepts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, cast

from sc_neurocore.compiler.intelligence.weight_rom import generate_weight_rom
from sc_neurocore.ir import (
    SCNIRDocument,
    SCNIRHierarchyInstance,
    SCNIRHierarchyPort,
    SCNIRPrecision,
    SCNIRSource,
    SCNIRStream,
    write_scnir,
)
from sc_neurocore.ir.scnir_hdl import build_scnir_source_bundle

PRECISION = SCNIRPrecision(
    signed=True,
    total_bits=16,
    fractional_bits=8,
    accumulator_bits=34,
    rounding="nearest_even",
    overflow="saturate",
)

TOP_MODULE = """\
module mixed_audit_net;
    localparam integer SCNIR_BITSTREAM_LENGTH = 512;
    localparam integer SCNIR_STREAM_COUNT = 3;
    localparam integer SCNIR_SOURCE_MODULE_COUNT = 3;
    wire signed [15:0] mixed_audit_net_core__li_state_i = 16'sd0;
    wire mixed_audit_net_core__lif_spike_o;
    wire signed [15:0] mixed_audit_net_core__weight_i = 16'sd0;
    mixed_audit_net_core mixed_audit_net_core_hierarchy_inst (
        .li_state_i(mixed_audit_net_core__li_state_i),
        .lif_spike_o(mixed_audit_net_core__lif_spike_o),
        .weight_i(mixed_audit_net_core__weight_i)
    );
endmodule
"""

HIERARCHY_MODULE = """\
module mixed_audit_net_core (
    input wire signed [15:0] li_state_i,
    output wire lif_spike_o,
    input wire signed [15:0] weight_i
);
    assign lif_spike_o = li_state_i > weight_i;
endmodule
"""


def mixed_document() -> SCNIRDocument:
    """Return a state, a spike and a weight stream behind one hierarchy instance."""
    return SCNIRDocument(
        producer="sc-neurocore-test",
        streams=(
            SCNIRStream(
                stream_id="pop.li.state",
                layer="li",
                bitstream_length=512,
                encoding="bipolar",
                signal_kind="analogue_state",
                precision=PRECISION,
                source=SCNIRSource(kind="sobol", seed=91, sobol_dimension=1),
            ),
            SCNIRStream(
                stream_id="pop.lif.spike",
                layer="lif",
                bitstream_length=512,
                encoding="unipolar",
                signal_kind="spike",
                precision=PRECISION,
                source=SCNIRSource(kind="sobol", seed=92, sobol_dimension=2),
            ),
            SCNIRStream(
                stream_id="conn.li_to_lif.weight",
                layer="lif",
                bitstream_length=512,
                encoding="bipolar",
                signal_kind="weight",
                precision=PRECISION,
                source=SCNIRSource(kind="sobol", seed=93, sobol_dimension=3),
            ),
        ),
        hierarchy=(
            SCNIRHierarchyInstance(
                instance_id="top.mixed",
                module_name="mixed_audit_net_core",
                ports=(
                    SCNIRHierarchyPort(
                        port_name="li_state_i",
                        direction="input",
                        stream_id="pop.li.state",
                        signal_kind="analogue_state",
                        bit_width=16,
                    ),
                    SCNIRHierarchyPort(
                        port_name="lif_spike_o",
                        direction="output",
                        stream_id="pop.lif.spike",
                        signal_kind="spike",
                        bit_width=1,
                    ),
                    SCNIRHierarchyPort(
                        port_name="weight_i",
                        direction="input",
                        stream_id="conn.li_to_lif.weight",
                        signal_kind="weight",
                        bit_width=16,
                    ),
                ),
            ),
        ),
    )


def write_mixed_handoff(root: Path) -> Path:
    """Write the handoff of :func:`mixed_document` with its hierarchy module."""
    write_handoff(root, mixed_document(), top_module=TOP_MODULE)
    (root / "mixed_audit_net_core.v").write_text(HIERARCHY_MODULE, encoding="utf-8")
    return root


def write_handoff(root: Path, document: SCNIRDocument, *, top_module: str) -> Path:
    """Write the document, its generated sources, a weight ROM and the manifest."""
    root.mkdir()
    write_scnir(root / "scnir_document.json", document)
    bundle = build_scnir_source_bundle(document)
    for module_name, verilog in bundle.modules.items():
        (root / f"{module_name}.v").write_text(verilog, encoding="utf-8")
    (root / "sc_nir_weight_rom.v").write_text(
        generate_weight_rom([[64, -128], [192, 32]], module_name="sc_nir_weight_rom"),
        encoding="utf-8",
    )
    (root / "mixed_audit_net.v").write_text(top_module, encoding="utf-8")
    kinds = [stream.signal_kind for stream in document.streams]
    routes = {
        "analogue_state": "direct_mac",
        "spike": "direct_wire",
        "weight": "stochastic_source_module",
    }
    write_manifest(
        root,
        {
            "schema_version": "sc-neurocore.scnir.hdl-sources.v0.2",
            "module_name": "mixed_audit_net",
            "bitstream_length": 512,
            "source_kind": document.streams[0].source.kind,
            "interconnect": "direct",
            "q_format": "Q8.8",
            "total_neurons": 3,
            "total_synapses": 6,
            "scnir_stream_count": len(kinds),
            "scnir_signal_kinds": {kind: kinds.count(kind) for kind in kinds},
            "scnir_signal_routes": {kind: routes[kind] for kind in kinds},
            "scnir_external_inputs": [
                {"source": "sensor_a", "offset": 0, "width": 2},
                {"source": "sensor_b", "offset": 2, "width": 1},
            ],
            "scnir_hierarchy_instance_count": len(document.hierarchy),
            "scnir_hierarchy_port_count": sum(len(item.ports) for item in document.hierarchy),
            "sources": list(bundle.manifest_dicts()),
        },
    )
    return root


def read_manifest(root: Path) -> dict[str, Any]:
    """Return the source manifest of a handoff directory."""
    text = (root / "scnir_source_manifest.json").read_text(encoding="utf-8")
    return cast(dict[str, Any], json.loads(text))


def write_manifest(root: Path, manifest: object) -> None:
    """Replace the source manifest of a handoff directory."""
    (root / "scnir_source_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def edit_manifest(root: Path, change: Callable[[dict[str, Any]], object]) -> None:
    """Apply one change to the source manifest of a handoff directory."""
    manifest = read_manifest(root)
    change(manifest)
    write_manifest(root, manifest)


def edit_file(path: Path, old: str, new: str) -> None:
    """Replace a text that occurs once in a file."""
    text = path.read_text(encoding="utf-8")
    assert text.count(old) == 1
    path.write_text(text.replace(old, new), encoding="utf-8")
