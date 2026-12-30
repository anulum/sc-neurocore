# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio selected-RTL synthesis and PnR terminal

"""The selected-RTL terminal binds its netlist and routed design to the RTL's evidence, or refuses a broken chain."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from sc_neurocore.hdl.yosys import run_yosys
from sc_neurocore.studio.compile_traceability import build_model_compile_traceability
from sc_neurocore.studio.model_compile_configuration import (
    resolve_model_compile_configuration,
)
from sc_neurocore.studio.hardware_path import HardwarePathRefusal, require_bit_exact
from sc_neurocore.studio.model_cosim import run_model_cosim
from sc_neurocore.studio.synthesis import run_pnr, run_synthesis_terminal
from sc_neurocore.studio.synthesis_netlist import read_resources
from tests.toolchain_support import require_executable
from tools.host_limits import time_limit


def selected_request(current: float = 10.0) -> dict[str, Any]:
    """Compile and co-simulate a model with an integral floating-point override.

    Parameters
    ----------
    current : float
        Stimulus for the requested run.

    Returns
    -------
    dict
        Terminal inputs, including the generated RTL and both evidence records.
    """
    configuration = resolve_model_compile_configuration(
        dict(
            model_name="AdaptiveThresholdIFNeuron",
            integrator="map",
            q_format="Q8.8",
            params={"delta_theta": 2.0},
        )
    )
    verilog = configuration.to_verilog()
    return dict(
        verilog=verilog,
        target="ecp5",
        compile_traceability=configuration.to_traceability(verilog).to_public_dict(),
        cosim_parity=run_model_cosim(configuration, current=current, n_steps=4).report,
    )


@pytest.fixture(scope="module")
def selected() -> dict[str, Any]:
    """Return real co-simulation evidence shared read-only by terminal tests."""
    return selected_request()


@pytest.mark.parametrize("browser_round_trip", [False, True])
def test_terminal_binds_netlist_and_routed_artifact_digests(
    selected: dict[str, Any],
    browser_round_trip: bool,
) -> None:
    """Verify both artifact hashes before and after JavaScript number normalization."""
    request = selected
    if browser_round_trip:
        request = json.loads(
            subprocess.run(
                [
                    "node",
                    "-e",
                    "process.stdout.write(JSON.stringify(JSON.parse(require('fs').readFileSync(0,'utf8'))))",
                ],
                input=json.dumps(selected),
                text=True,
                capture_output=True,
                check=True,
                timeout=time_limit(600),
            ).stdout
        )
        assert isinstance(
            request["compile_traceability"]["source_payload"]["params"]["delta_theta"], int
        )
    parity = request["cosim_parity"]
    execution = run_synthesis_terminal(
        request["verilog"],
        "ecp5",
        compile_traceability=request["compile_traceability"],
        cosim_parity=parity,
    )
    assert execution.report["schema_version"] == "studio.silicon-terminal.v1"
    assert execution.report["success"] is True
    assert execution.report["status"] == "completed"
    chain = execution.report["source_chain"]
    assert chain["rtl_sha256"] == request["compile_traceability"]["output"]["rtl_sha256"]
    assert (
        chain["cosim_reference_trace_sha256"]
        == chain["cosim_rtl_trace_sha256"]
        == parity["rtl"]["trace_sha256"]
    )
    assert execution.netlist_json and execution.routed_design
    assert execution.report["artifacts"] == {
        "netlist_sha256": hashlib.sha256(execution.netlist_json).hexdigest(),
        "routed_design_sha256": hashlib.sha256(execution.routed_design).hexdigest(),
    }


def test_mixed_runs_stop_before_routing(selected: dict[str, Any]) -> None:
    """Both hardware consumers must reject traces from different currents."""
    parity = dict(selected["cosim_parity"], rtl=selected_request(1.0)["cosim_parity"]["rtl"])
    assert parity["reference"]["trace_sha256"] != parity["rtl"]["trace_sha256"]
    with pytest.raises(HardwarePathRefusal) as caught:
        require_bit_exact(parity, model_name=parity["configuration"]["model_name"])
    assert caught.value.stage == "cosimulation"
    assert caught.value.code == "cosim-not-bit-exact"
    with pytest.raises(ValueError, match="trace digests disagree"):
        run_synthesis_terminal(
            selected["verilog"],
            "ecp5",
            compile_traceability=selected["compile_traceability"],
            cosim_parity=parity,
        )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("schema_version", "unknown", "schema"),
        ("status", "pending", "not bit-exact"),
        ("first_mismatch", {"cycle": 1}, "not bit-exact"),
        ("stress", None, "stress"),
        ("stress.bit_exact", False, "stress"),
        ("stress.first_mismatch", {"cycle": 2}, "stress"),
        ("stress.reference_trace_sha256", None, "evidence digest"),
        ("stress.rtl_trace_sha256", "a" * 64, "trace digests disagree"),
        ("rtl.trace_sha256", "bad", "evidence digest"),
        ("reference", None, "evidence digest"),
    ],
)
def test_contradictory_success(
    selected: dict[str, Any], field: str, value: object, message: str
) -> None:
    """Reject a success flag contradicted by requested or stress evidence."""
    parity = deepcopy(selected["cosim_parity"])
    parent, _, key = field.rpartition(".")
    (parity[parent] if parent else parity)[key] = value
    with pytest.raises(ValueError, match=message):
        run_synthesis_terminal(
            selected["verilog"],
            "ecp5",
            compile_traceability=selected["compile_traceability"],
            cosim_parity=parity,
        )


def test_requested_only_report(selected: dict[str, Any]) -> None:
    """Legacy reports without stress data still establish requested agreement."""
    parity = selected["cosim_parity"].copy()
    del parity["stress"]
    assert require_bit_exact(parity, model_name=parity["configuration"]["model_name"]) is parity


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("compile_rtl", "compile output digest"),
        ("compile_trace", "traceability digest"),
        ("cosim_rtl", "co-simulated source digest"),
        ("cosim_parity", "not bit-exact"),
        ("configuration", "field 'q_format'"),
        ("seed", "field 'rng_seed'"),
        ("trace_digest", "evidence digest"),
    ],
)
def test_terminal_rejects_broken_selected_rtl_chain(
    selected: dict[str, Any], mutation: str, message: str
) -> None:
    """Each break of the compile or co-simulation evidence, the seed among them, is refused by name.

    Parameters
    ----------
    selected : dict
        Real compile and simulation output.
    mutation : str
        Which part of the evidence chain is broken.
    message : str
        A pattern the refusal must match.
    """
    verilog = selected["verilog"]
    compile_traceability, cosim_parity = (
        deepcopy(selected["compile_traceability"]),
        deepcopy(selected["cosim_parity"]),
    )
    if mutation == "compile_rtl":
        compile_traceability["output"]["rtl_sha256"] = "0" * 64
    elif mutation == "compile_trace":
        compile_traceability["traceability_sha256"] = "0" * 64
    elif mutation == "cosim_rtl":
        cosim_parity["rtl"]["source_sha256"] = "0" * 64
    elif mutation == "cosim_parity":
        cosim_parity["bit_exact"] = False
    elif mutation == "configuration":
        cosim_parity["configuration"]["q_format"] = "Q16.16"
    elif mutation == "seed":
        # The co-simulated RTL started its LFSR from a seed the compile did not record.
        cosim_parity["configuration"]["rng_seed"] = 7
    else:
        cosim_parity["reference"]["trace_sha256"] = "z" * 64

    with pytest.raises(ValueError, match=message):
        run_synthesis_terminal(
            verilog,
            "ecp5",
            compile_traceability=compile_traceability,
            cosim_parity=cosim_parity,
        )


def test_terminal_rejects_target_without_pnr(selected: dict[str, Any]) -> None:
    """A target with no place-and-route terminal is refused before any tool runs."""
    verilog = selected["verilog"]
    compile_traceability, cosim_parity = (
        deepcopy(selected["compile_traceability"]),
        deepcopy(selected["cosim_parity"]),
    )

    with pytest.raises(ValueError, match="no place-and-route terminal"):
        run_synthesis_terminal(
            verilog,
            "gowin",
            compile_traceability=compile_traceability,
            cosim_parity=cosim_parity,
        )


def test_portable_router_input_preserves_cells_and_rejects_damaged_locations(
    tmp_path: Path,
) -> None:
    """Export a real netlist and refuse malformed source records before writing any output.

    Parameters
    ----------
    tmp_path : Path
        Holds the source directory, tool output and portable copy.
    """
    rtl = tmp_path / "rtl"
    rtl.mkdir()
    shutil.copyfile(Path(__file__).resolve().parents[1] / "hdl/sc_mux_add.v", rtl / "mux.v")
    run_yosys(
        [
            require_executable("yosys"),
            "-p",
            'read_verilog rtl/mux.v; setattr -mod -set note "ref/board" sc_mux_add; '
            "write_json raw.json; setattr -mod -unset src sc_mux_add; write_json stripped.json",
        ],
        cwd=tmp_path,
        timeout=time_limit(60),
        check=True,
    )
    raw = tmp_path / "raw.json"
    portable = tmp_path / "portable.json"
    before = raw.read_bytes()
    counts = read_resources(str(raw), "ice40", require_design=True, portable_path=portable)
    assert raw.read_bytes() == before
    assert counts == read_resources(str(portable), "ice40", require_design=True)
    original = json.loads(before)["modules"]["sc_mux_add"]
    result = json.loads(portable.read_bytes())["modules"]["sc_mux_add"]
    assert result["attributes"]["note"] == original["attributes"]["note"] == "ref/board"
    assert original["attributes"]["src"].startswith("rtl/mux.v:")
    assert result["attributes"]["src"] == original["attributes"]["src"].removeprefix("rtl/")
    assert result["ports"] == original["ports"]
    assert result["cells"].keys() == original["cells"].keys()
    with pytest.raises(FileExistsError):
        read_resources(str(raw), "ice40", portable_path=portable)

    stripped = tmp_path / "stripped.json"
    compact = tmp_path / "compact.json"
    assert read_resources(str(stripped), "ice40", portable_path=compact) == counts
    attributes = json.loads(compact.read_bytes())["modules"]["sc_mux_add"]["attributes"]
    assert "src" not in attributes
    assert attributes["note"] == "ref/board"

    broken = tmp_path / "damaged.json"
    refused = tmp_path / "refused.json"
    for field, damage in (
        ("memories", []),
        ("netnames", {"sel": None}),
        ("attributes", []),
        ("attributes", {"src": ["rtl/mux.v"]}),
    ):
        design = json.loads(before)
        design["modules"]["sc_mux_add"][field] = damage
        broken.write_text(json.dumps(design), encoding="utf-8")
        with pytest.raises(ValueError, match="for export"):
            read_resources(str(broken), "ice40", portable_path=refused)
        assert not refused.exists()


def test_real_ecp5_terminal_routes_selected_model_rtl() -> None:
    """With the EDA tools present, a selected model's RTL is synthesised and routed for ECP5."""
    configuration = resolve_model_compile_configuration(
        {
            "integrator": "map",
            "model_name": "AdaptiveThresholdIFNeuron",
            "q_format": "Q8.8",
        }
    )
    verilog = configuration.to_verilog()
    compile_traceability = build_model_compile_traceability(
        model_name=configuration.model_name,
        schema_name=configuration.schema_name,
        schema_sha256=configuration.schema_sha256,
        params=configuration.params,
        dt=configuration.dt,
        integrator=configuration.integrator,
        q_format=configuration.q_format.q_label,
        module_name=configuration.module_name,
        verilog=verilog,
    ).to_public_dict()
    cosim_parity = run_model_cosim(configuration, current=10.0, n_steps=4).report

    execution = run_synthesis_terminal(
        verilog,
        "ecp5",
        compile_traceability=compile_traceability,
        cosim_parity=cosim_parity,
    )

    assert execution.report["success"] is True
    assert execution.report["place_and_route"]["max_freq_mhz"] > 0
    assert execution.netlist_json
    assert execution.routed_design
    assert b"design.v" in execution.netlist_json
    assert b"/tmp/" not in execution.netlist_json
    locations: list[str] = []
    for module in json.loads(execution.netlist_json)["modules"].values():
        locations.extend(module.get("attributes", {}).get("src", "").split("|"))
        for kind in ("cells", "netnames", "memories"):
            for record in module.get(kind, {}).values():
                locations.extend(record.get("attributes", {}).get("src", "").split("|"))
    assert any(location.startswith("design.v:") for location in locations)
    assert all("/" not in location and "\\" not in location for location in locations)
    assert (
        execution.report["artifacts"]["netlist_sha256"]
        == hashlib.sha256(execution.netlist_json).hexdigest()
    )


@pytest.mark.parametrize("outcome", ["failed", "empty", "absent"])
def test_unusable_route_never_reaches_the_terminal(
    selected: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    """Reject lost output and late failures after real ECP5 routing, retaining the netlist.

    Exception to the real-test rule (CEO_DIRECTIVES section 8), stated here and in
    the review record: a released router that finishes its output exits with
    success, so a failure after the output, an empty output and a missing output
    are a faulty or replaced tool. The wrapper runs the real router and only then
    changes its exit status or its output. Real routes that succeed, refuse a
    missing folder and keep a blocking destination are in
    ``test_place_and_route_refuses_a_missing_folder_and_keeps_a_blocking_destination``.
    """
    router = shutil.which("nextpnr-ecp5")
    assert router is not None
    monkeypatch.setenv("REAL_ROUTER", router)
    monkeypatch.setenv("ROUTE_OUTCOME", outcome)
    wrapper = tmp_path / "nextpnr-ecp5"
    wrapper.write_text(
        """#!/bin/sh
set -eu
"$REAL_ROUTER" "$@"
while [ "$#" -gt 0 ]; do
    if [ "$1" = "--textcfg" ]; then
        test -s "$2"
        echo routed >> "$ROUTE_RECEIPT"
        case "$ROUTE_OUTCOME" in
            failed) exit 23 ;;
            empty) : > "$2" ;;
            absent) rm -- "$2" ;;
        esac
        break
    fi
    shift
done
""",
        encoding="utf-8",
    )
    wrapper.chmod(0o700)
    receipt = tmp_path / "receipt"
    monkeypatch.setenv("ROUTE_RECEIPT", str(receipt))
    monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)
    execution = run_synthesis_terminal(
        selected["verilog"],
        "ecp5",
        compile_traceability=selected["compile_traceability"],
        cosim_parity=selected["cosim_parity"],
    )
    assert execution.netlist_json
    assert receipt.read_text().splitlines() == ["routed"]
    assert execution.report["status"] == "failed"
    assert execution.report["artifacts"]["routed_design_sha256"] is None
    assert execution.routed_design is None

    netlist = tmp_path / "netlist.json"
    netlist.write_bytes(execution.netlist_json)
    previous = tmp_path / "design.config"
    previous.write_bytes(b"previous")
    result = run_pnr(str(netlist), "ecp5", output_dir=tmp_path)
    assert receipt.read_text().splitlines() == ["routed", "routed"]
    assert result["success"] is False
    assert previous.read_bytes() == b"previous"
