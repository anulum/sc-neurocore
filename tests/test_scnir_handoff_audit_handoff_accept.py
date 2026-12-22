# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — SC-NIR handoffs the audit accepts

"""Accept complete handoff directories and summarise them."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from sc_neurocore.cli import main
from sc_neurocore.ir import (
    SCNIRDocument,
    SCNIRHDLHandoffAuditError,
    SCNIRSource,
    SCNIRStream,
    SCNIRStreamTransform,
    audit_scnir_hdl_handoff,
    write_scnir_hdl_handoff_audit,
)
from tests.scnir_handoff_audit_support import (
    PRECISION,
    edit_manifest,
    read_manifest,
    write_handoff,
    write_mixed_handoff,
)

_LFSR_TOP = """\
module mixed_audit_net;
    localparam integer SCNIR_BITSTREAM_LENGTH = 512;
    localparam integer SCNIR_STREAM_COUNT = 1;
    localparam integer SCNIR_SOURCE_MODULE_COUNT = 1;
endmodule
"""


def _write_lfsr_handoff(root: Path) -> Path:
    document = SCNIRDocument(
        producer="sc-neurocore-test",
        streams=(
            SCNIRStream(
                stream_id="conn.a_to_b.weight",
                layer="b",
                bitstream_length=512,
                encoding="bipolar",
                signal_kind="weight",
                precision=PRECISION,
                source=SCNIRSource(
                    kind="lfsr",
                    seed=0x1_0005,
                    lfsr_polynomial="x^16+x^14+x^13+x^11+1",
                    tap_mask=0xB400,
                ),
                delay_steps=(1, 2, 3),
                transforms=(
                    SCNIRStreamTransform(
                        kind="threshold",
                        position="source",
                        comparison="greater_than",
                        values=(0.25, 1.0),
                    ),
                ),
            ),
        ),
    )
    return write_handoff(root, document, top_module=_LFSR_TOP)


def test_audit_scnir_hdl_handoff_accepts_complete_compile_output(tmp_path: Path) -> None:
    """The report counts streams, modules, ports and inputs of a complete directory."""
    handoff = write_mixed_handoff(tmp_path / "handoff")

    report = audit_scnir_hdl_handoff(handoff)

    assert report.module_name == "mixed_audit_net"
    assert report.stream_count == 3
    assert report.source_module_count == 3
    assert report.hierarchy_instance_count == 1
    assert report.hierarchy_port_count == 3
    assert report.hierarchy_instances == {
        "top.mixed": {
            "module_name": "mixed_audit_net_core",
            "ports": [
                {
                    "port_name": "li_state_i",
                    "direction": "input",
                    "stream_id": "pop.li.state",
                    "signal_kind": "analogue_state",
                    "bit_width": 16,
                },
                {
                    "port_name": "lif_spike_o",
                    "direction": "output",
                    "stream_id": "pop.lif.spike",
                    "signal_kind": "spike",
                    "bit_width": 1,
                },
                {
                    "port_name": "weight_i",
                    "direction": "input",
                    "stream_id": "conn.li_to_lif.weight",
                    "signal_kind": "weight",
                    "bit_width": 16,
                },
            ],
        }
    }
    assert report.signal_routes["analogue_state"] == "direct_mac"
    assert report.external_input_count == 2
    assert report.external_inputs == (
        {"source": "sensor_a", "offset": 0, "width": 2},
        {"source": "sensor_b", "offset": 2, "width": 1},
    )
    assert report.artefacts == (
        "mixed_audit_net.v",
        "mixed_audit_net_core.v",
        "sc_nir_weight_rom.v",
        "scnir_document.json",
        "scnir_source_manifest.json",
        "scnir_src_000_pop_li_state.v",
        "scnir_src_001_pop_lif_spike.v",
        "scnir_src_002_conn_li_to_lif_weight.v",
    )
    assert report.as_dict()["external_inputs"] == [
        {"source": "sensor_a", "offset": 0, "width": 2},
        {"source": "sensor_b", "offset": 2, "width": 1},
    ]
    assert report.as_dict()["hierarchy_port_count"] == 3
    assert report.as_dict()["status"] == "valid"


def test_audit_accepts_a_register_source_with_delays_and_a_threshold(tmp_path: Path) -> None:
    """The row carries the sixteen-bit seed, the taps, each delay and the transform."""
    handoff = _write_lfsr_handoff(tmp_path / "handoff")

    assert read_manifest(handoff)["sources"] == [
        {
            "stream_id": "conn.a_to_b.weight",
            "layer": "b",
            "module_name": "scnir_src_000_conn_a_to_b_weight",
            "source_kind": "lfsr16",
            "seed": 5,
            "bitstream_length": 512,
            "encoding": "bipolar",
            "signal_kind": "weight",
            "delay_steps": [1, 2, 3],
            "total_bits": 16,
            "fractional_bits": 8,
            "transforms": [
                {
                    "kind": "threshold",
                    "position": "source",
                    "comparison": "greater_than",
                    "values": [0.25, 1.0],
                }
            ],
            "online_learning": None,
            "lfsr_polynomial": "x^16 + x^14 + x^13 + x^11 + 1",
            "tap_mask": 0xB400,
            "sobol_dimension": None,
        }
    ]
    assert audit_scnir_hdl_handoff(handoff).source_module_count == 1


def test_audit_rejects_other_taps_of_a_register_source(tmp_path: Path) -> None:
    """A row with another tap mask describes another register."""
    handoff = _write_lfsr_handoff(tmp_path / "handoff")
    edit_manifest(handoff, lambda m: m["sources"][0].update(tap_mask=0x1234))
    with pytest.raises(SCNIRHDLHandoffAuditError, match=r"sources\[0\].tap_mask 4660"):
        audit_scnir_hdl_handoff(handoff)


def test_write_audit_report_emits_valid_json(tmp_path: Path) -> None:
    """The written report holds the returned summary."""
    handoff = write_mixed_handoff(tmp_path / "handoff")
    output = tmp_path / "audit.json"

    report = write_scnir_hdl_handoff_audit(handoff, output)

    written = json.loads(output.read_text(encoding="utf-8"))
    assert written["status"] == "valid"
    assert written["module_name"] == report.module_name
    assert written == report.as_dict()


@pytest.mark.parametrize("source_kind", ["sobol", "lfsr"])
def test_audit_scnir_hdl_handoff_accepts_real_compile_nir_output(
    tmp_path: Path, source_kind: str
) -> None:
    """A compiled network passes, and fails once a source module is emptied."""
    nir = pytest.importorskip("nir")
    model_path = tmp_path / "model.nir"
    out_dir = tmp_path / "compiled"
    graph = nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([2])}),
            "aff": nir.Affine(
                weight=np.array([[0.25, -0.5], [0.75, 0.125]], dtype=np.float32),
                bias=np.zeros(2, dtype=np.float32),
            ),
            "lif": nir.LIF(
                tau=np.full(2, 20.0),
                r=np.ones(2),
                v_leak=np.zeros(2),
                v_threshold=np.ones(2),
            ),
            "output": nir.Output(output_type={"output": np.array([2])}),
        },
        edges=[("input", "aff"), ("aff", "lif"), ("lif", "output")],
    )
    nir.write(str(model_path), graph)

    status = main(
        [
            "compile-nir",
            str(model_path),
            "--module-name",
            "real_handoff_net",
            "--T",
            "512",
            "--source-kind",
            source_kind,
            "--base-seed",
            "101",
            "--output",
            str(out_dir),
        ]
    )

    assert status == 0
    report = audit_scnir_hdl_handoff(out_dir)
    assert report.module_name == "real_handoff_net"
    assert report.stream_count == 2
    assert report.source_module_count == 2
    assert report.hierarchy_instance_count == 0
    assert report.hierarchy_port_count == 0

    source = out_dir / "scnir_src_000_pop_lif_spike.v"
    source.write_text("module scnir_src_000_pop_lif_spike;\nendmodule\n", encoding="utf-8")
    with pytest.raises(SCNIRHDLHandoffAuditError, match="does not hold the source"):
        audit_scnir_hdl_handoff(out_dir)
