# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Native RTL replay tests

"""Exercise device selection where generic and targeted logic look identical."""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path
from dataclasses import replace
from hashlib import sha256

import pytest

from tests.engine_requirement import require_engine
from tests.studio_linked_installation import REPOSITORY, run_in_installation

require_engine()

from sc_neurocore_engine.ir import parse_ir
from sc_neurocore.hdl.assembly import ICE40_TARGET, assemble
from sc_neurocore.hdl.binding import (
    RtlReplay,
    emit_rtl_bundle,
    replay_rtl_bundle,
    verification_source,
)
from sc_neurocore.compiler.ir_equivalence import prepare_graph_reference, check_graph_equivalence
from sc_neurocore.safety_cert.graph_cosim import cosimulate_graph

_IR = """sc.graph @dense_python {
  %0 = sc.input "inputs" : vec<rate,2>
  %1 = sc.constant [0.0, 0.0, 1.0, 1.0] : vec<rate,4>
  %2 = sc.constant 16 : fixed<16,8>
  %3 = sc.constant 256 : fixed<16,8>
  %4 = sc.dense_forward %0, weights=%1, leak=%2, gain=%3, ni=2, nn=2, len=7, dw=16, input_seed=4660, weight_seed=4661, y_min=0, y_max=300 : vec<bool,2>
  sc.output "spikes" %4
}
"""


def test_bound_device_cosimulation() -> None:
    """The same fallback geometry uses the installed device implementation."""
    graph = parse_ir(_IR)
    bundle = emit_rtl_bundle(graph, target=ICE40_TARGET, clock_mhz=12)
    record = json.loads(bundle.manifest)
    assert record["device_part"] == "iCE40UP5K-SG48"
    assert record["report"]["clock_mhz"] == 12
    assert record["providers"][0]["path"] == "ice40/sc_dense_matrix_layer.v"
    assert record["assembled_sha256"] == sha256(bundle.assembled).hexdigest()
    source = bundle.source.decode()
    replay = RtlReplay(bundle, bundle.sha256, graph.to_text(), ICE40_TARGET, 12)
    reference = prepare_graph_reference(graph.name, replay.ir, source)
    result = cosimulate_graph(graph.name, reference, source, cycles=64, replay=replay)
    assert result.first_difference is None
    assert result.simulation_source.encode() == bundle.assembled
    with pytest.raises(ValueError, match="requires a replayed"):
        verification_source(source)
    with pytest.raises(ValueError, match="bound source"):
        check_graph_equivalence(graph.name, replay.ir, source + "\n", depth=10, replay=replay)


def test_replay_rejects_substitution_even_with_rehashed_metadata() -> None:
    """A compilable generic replacement must fail independent device replay."""
    graph = parse_ir(_IR)
    bundle = emit_rtl_bundle(graph, target=ICE40_TARGET, clock_mhz=12)
    source = bundle.source.decode()
    generic = assemble(source, ice40=False)
    assert generic != bundle.assembled
    record = json.loads(bundle.manifest)
    record["assembled_sha256"] = sha256(generic).hexdigest()
    forged = json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
    header = next(
        line for line in bundle.source.splitlines(keepends=True) if line.startswith(b"// Target:")
    )
    for candidate in (
        replace(bundle, assembled=generic, manifest=forged),
        replace(bundle, source=bundle.source.replace(b"\n", b"\r\n")),
        replace(bundle, source=bundle.source.replace(header, b"")),
        replace(bundle, source=bundle.source + header),
        replace(bundle, manifest=bundle.manifest.replace(b'"clock_mhz":12', b'"clock_mhz":13')),
    ):
        with pytest.raises(ValueError, match="independent emission"):
            replay_rtl_bundle(
                candidate,
                expected_sha256=candidate.sha256,
                ir=graph.to_text(),
                target=ICE40_TARGET,
                clock_mhz=12,
            )
    with pytest.raises(ValueError, match="manifest digest"):
        replay_rtl_bundle(
            bundle, expected_sha256="0" * 64, ir=graph.to_text(), target=ICE40_TARGET, clock_mhz=12
        )
    for ir, target, clock in (
        (graph.to_text(), "generic", None),
        (graph.to_text(), ICE40_TARGET, 13),
        (graph.to_text().replace("y_max=300", "y_max=301"), ICE40_TARGET, 12),
    ):
        with pytest.raises(ValueError, match="independent emission"):
            replay_rtl_bundle(
                bundle, expected_sha256=bundle.sha256, ir=ir, target=target, clock_mhz=clock
            )


@pytest.mark.parametrize(
    "target,clock", [("generic", 12), ("unknown", None), (ICE40_TARGET, True), (ICE40_TARGET, 0)]
)
def test_invalid_requests(target: str, clock: int | None) -> None:
    """Do not infer a missing device or accept a boolean frequency."""
    with pytest.raises(ValueError, match="target or clock"):
        emit_rtl_bundle(parse_ir(_IR), target=target, clock_mhz=clock)


def test_replay_requires_canonical_ir_and_a_real_elaborator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Refuse a changed graph encoding and missing tools before qualification."""
    from sc_neurocore_engine.ir import ScGraphBuilder

    builder = ScGraphBuilder("invalid-top")
    builder.output("spike", builder.input("input_bit", "bool"))
    with pytest.raises(ValueError, match="verified native graph"):
        emit_rtl_bundle(builder.build(), target="generic", clock_mhz=None)
    graph = parse_ir(_IR)
    bundle = emit_rtl_bundle(graph, target="generic", clock_mhz=None)
    assert verification_source(bundle.source.decode()).encode() == bundle.assembled
    with pytest.raises(ValueError, match="noncanonical"):
        replay_rtl_bundle(
            bundle,
            expected_sha256=bundle.sha256,
            ir=graph.to_text() + "\n",
            target="generic",
            clock_mhz=None,
        )
    monkeypatch.setenv("PATH", "")
    with pytest.raises(RuntimeError, match="requires iverilog"):
        replay_rtl_bundle(
            bundle,
            expected_sha256=bundle.sha256,
            ir=graph.to_text(),
            target="generic",
            clock_mhz=None,
        )


def test_bound_graph_must_match_both_references() -> None:
    """Refuse a second valid graph with the same top and port shapes."""
    graph = parse_ir(_IR)
    other = parse_ir(_IR.replace("y_max=300", "y_max=301"))
    bundle = emit_rtl_bundle(graph, target=ICE40_TARGET, clock_mhz=12)
    replay = RtlReplay(bundle, bundle.sha256, graph.to_text(), ICE40_TARGET, 12)
    source = bundle.source.decode()
    with pytest.raises(ValueError, match="proof graph differs"):
        check_graph_equivalence(graph.name, other.to_text(), source, depth=6, replay=replay)
    reference = prepare_graph_reference(graph.name, other.to_text(), source)
    with pytest.raises(ValueError, match="simulation reference differs"):
        cosimulate_graph(graph.name, reference, source, cycles=16, replay=replay)


def test_native_metadata_must_match_verified_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject divergent wrapper metadata even when native graph verification succeeds.

    Exception to the real-test rule (CEO_DIRECTIVES section 8), stated here and in
    the review record: the released engine names its graph, reports the clock it
    was asked for and is loaded from a file, so a wrapper whose top name, report
    or file disagrees with the verified graph is a damaged or replaced engine. One
    attribute of the real engine objects is changed at a time; every other call is
    the real engine. Real bundles that bind correctly are emitted and replayed in
    the other tests of this file.
    """
    graph = parse_ir(_IR)
    with monkeypatch.context() as patch:
        patch.setattr(type(graph), "name", "bad-top")
        with pytest.raises(ValueError, match="invalid RTL top"):
            emit_rtl_bundle(graph, target="generic", clock_mhz=None)
    with monkeypatch.context() as patch:
        emit = graph.emit_sv_with_report
        patch.setattr(graph, "emit_sv_with_report", lambda target, clock: emit(target, clock + 1))
        with pytest.raises(ValueError, match="native report differs"):
            emit_rtl_bundle(graph, target=ICE40_TARGET, clock_mhz=12)
    monkeypatch.setattr(require_engine(), "__file__", None)
    with pytest.raises(ValueError, match="native emitter file unavailable"):
        emit_rtl_bundle(graph, target="generic", clock_mhz=None)


def test_replay_rejects_wrong_elaborated_top(tmp_path: Path) -> None:
    """An Icarus that ends well and records another top is refused.

    A released Icarus records the top it was given. The one on the path of this case starts the
    real one, and after its success writes another name over the top in the result.
    """
    installed = shutil.which("iverilog")
    assert installed is not None
    graph = parse_ir(_IR)
    tool = tmp_path / "iverilog"
    tool.write_text(
        f"""#!{sys.executable}
import subprocess, sys
from pathlib import Path
ended = subprocess.run([{installed!r}, *sys.argv[1:]]).returncode
if ended == 0 and "-o" in sys.argv:
    output = Path(sys.argv[sys.argv.index("-o") + 1])
    output.write_bytes(output.read_bytes().replace({graph.name.encode()!r}, b"other_top"))
sys.exit(ended)
""",
        encoding="utf-8",
    )
    tool.chmod(0o755)
    answer = run_in_installation(
        REPOSITORY / "src",
        """
import json, sys
from sc_neurocore_engine.ir import parse_ir
from sc_neurocore.hdl.binding import emit_rtl_bundle, replay_rtl_bundle
graph = parse_ir(sys.argv[1])
bundle = emit_rtl_bundle(graph, target="generic", clock_mhz=None)
try:
    replay_rtl_bundle(
        bundle,
        expected_sha256=bundle.sha256,
        ir=graph.to_text(),
        target="generic",
        clock_mhz=None,
    )
    told = "replayed"
except ValueError as error:
    told = str(error)
print(json.dumps({"told": told}))
""",
        _IR,
        environment={"PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}"},
    )
    assert answer == {"told": "Icarus did not elaborate the requested top"}
