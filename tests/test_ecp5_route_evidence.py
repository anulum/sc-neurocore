# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — ECP5 route evidence refusals

"""Drive every ECP5 route evidence refusal with real tools, compiler output and a recorded route.

``tests/fixtures/ecp5_route/routed_50mhz/route.json`` is the router report of a real out-of-context
route of the composed Dense graph on LFE5U-25F at 50 MHz, recorded with the module's own ``_route``;
its ``capture.json`` names the Yosys and nextpnr-ecp5 builds. The packed-resource, clock and
calibration checks read that report, or one recorded field of it read against another part or
another clock. The router and version refusals run the real tools: a compiled graph with four Dense
layers needs more MULT18X18D than the part has, and a limit no process can meet stops the version
query. Where the tools are not installed, the same tests check the not-installed record instead.
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any

import pytest

from sc_neurocore.cli import main
from sc_neurocore.safety_cert._ecp5_route_evidence import (
    _DEVICE,
    _packed_resources,
    _resource_estimate_check,
    _routed_clocks,
    run_ecp5_feedback,
)
from sc_neurocore.studio.resource_feedback import PASS, UNDETERMINED, VIOLATION
from sc_neurocore.studio.synthesis import _resolve_eda_tool
from tests.engine_requirement import require_engine
from tests.test_evidence_packet import TOOL_TIMEOUT_S

ROUTED = Path(__file__).parent / "fixtures" / "ecp5_route" / "routed_50mhz"
_DSP_HEAVY = (
    "sc.graph @dsp_heavy_dense {\n"
    '  %0 = sc.input "features" : vec<fixed<5,3>,3>\n'
    '  %1 = sc.input "weight_words" : vec<fixed<6,4>,6>\n'
    '  %2 = sc.input "leak_word" : i10\n'
    '  %3 = sc.input "gain_word" : fixed<10,8>\n'
    + "".join(
        f"  %{5 + k} = sc.dense_forward %0, weights=%1, leak=%2, gain=%3, ni=3, nn=2, len=7, dw=10, "
        f"input_seed={2 * k + 1}, weight_seed={2 * k + 2}, y_min=-128, y_max=499 : vec<bool,2>\n"
        for k in range(4)
    )
    + "".join(f'  sc.output "spikes_{k}" %{5 + k}\n' for k in range(4))
    + "}\n"
)


def _tools_installed() -> bool:
    """Return whether both the synthesis tool and the ECP5 router are installed."""
    return _resolve_eda_tool("yosys") is not None and _resolve_eda_tool("nextpnr-ecp5") is not None


def _graph(text: str) -> Any:
    """Compile an IR graph with the native engine."""
    require_engine()
    from sc_neurocore_engine import parse_ir

    return parse_ir(text)


def _recorded() -> tuple[dict[str, Any], dict[str, Any]]:
    """Return the recorded router report and its capture record."""
    report = json.loads((ROUTED / "route.json").read_text(encoding="utf-8"))
    capture = json.loads((ROUTED / "capture.json").read_text(encoding="utf-8"))
    return report, capture


def _budgets() -> dict[str, Any]:
    """Return the emitter's LFE5U-25F budgets for the composed Dense graph at 50 MHz."""
    from tests.test_ir_equivalence import _COMPOSED_DENSE

    _, estimate = _graph(_COMPOSED_DENSE).emit_sv_with_report(f"ecp5:{_DEVICE}", 50)
    return dict(estimate)


def test_a_graph_that_needs_more_multipliers_than_the_part_is_refused_by_the_router(
    tmp_path: Path,
) -> None:
    """Four Dense layers do not fit the part's MULT18X18D blocks, and nextpnr's own refusal is kept.

    Parameters
    ----------
    tmp_path : Path
        Receives the routed RTL.
    """
    result = run_ecp5_feedback(
        _graph(_DSP_HEAVY), tmp_path / "target.sv", clock_mhz=50, timeout_seconds=TOOL_TIMEOUT_S
    )
    if not _tools_installed():
        assert result["checks"][0]["name"] == "toolchain"
        return
    (check,) = result["checks"]
    assert check["name"] == "place_and_route" and check["verdict"] == UNDETERMINED
    assert check["detail"].startswith("nextpnr-ecp5 exited 255: ")
    assert "MULT18X18D" in check["detail"] and "place_and_route" not in result
    assert result["verdict"] == UNDETERMINED and (tmp_path / "target.sv").is_file()


def test_the_packet_states_an_ecp5_route_that_did_not_complete(tmp_path: Path) -> None:
    """A packet for the same graph lists the incomplete route among what it does not establish.

    Parameters
    ----------
    tmp_path : Path
        Owns the IR source and the packet.
    """
    require_engine()
    assert shutil.which("iverilog") and shutil.which("vvp"), "a packet export needs Icarus Verilog"
    source, packet = tmp_path / "graph.sc", tmp_path / "packet"
    source.write_text(_DSP_HEAVY, encoding="utf-8")
    arguments = ["evidence-packet", "export", str(source), "-o", str(packet), "--cycles", "20"]
    arguments += ["--target", "ecp5", "--clock-mhz", "50"]
    arguments += ["--pnr-timeout-seconds", str(int(TOOL_TIMEOUT_S))]
    assert main(arguments) == 0
    boundary = (packet / "evidence.txt").read_text(encoding="utf-8")
    if not _tools_installed():
        assert "No place and route" in boundary
        return
    assert "Out-of-context ECP5 routing produced no completed route" in boundary


def test_tool_versions_that_cannot_answer_in_time_leave_the_toolchain_undetermined(
    tmp_path: Path,
) -> None:
    """A limit no process can meet stops the version query before any route is attempted.

    Parameters
    ----------
    tmp_path : Path
        Would receive the routed RTL, which is never written.
    """
    from tests.test_ir_equivalence import _COMPOSED_DENSE

    target = tmp_path / "target.sv"
    result = run_ecp5_feedback(_graph(_COMPOSED_DENSE), target, clock_mhz=50, timeout_seconds=1e-9)
    (check,) = result["checks"]
    assert check["name"] == "toolchain" and check["verdict"] == UNDETERMINED
    if _tools_installed():
        assert "exceeded 1e-09 s" in check["detail"]
    else:
        assert check["detail"].startswith("not installed: ")
    assert "toolchain" not in result and not target.exists()


@pytest.mark.parametrize(
    ("clock", "timeout"), [(0, 60.0), (-5, 60.0), (50, 0.0), (50, math.inf), (50, math.nan)]
)
def test_route_arguments_must_be_positive_and_finite(
    clock: int, timeout: float, tmp_path: Path
) -> None:
    """A clock or a time limit that is not positive and finite is refused before any tool runs.

    Parameters
    ----------
    clock : int
        Requested router clock.
    timeout : float
        Requested time limit.
    tmp_path : Path
        Would receive the routed RTL.
    """
    from tests.test_ir_equivalence import _COMPOSED_DENSE

    with pytest.raises(ValueError, match="positive and finite"):
        run_ecp5_feedback(
            _graph(_COMPOSED_DENSE),
            tmp_path / "target.sv",
            clock_mhz=clock,
            timeout_seconds=timeout,
        )


def test_packed_resources_are_read_only_for_the_selected_part() -> None:
    """The recorded utilisation fits LFE5U-25F; against another part's budget it is incomplete."""
    report, _ = _recorded()
    budgets = _budgets()
    resources, capacity = _packed_resources(report["utilization"], budgets)
    assert capacity["verdict"] == PASS
    assert resources["MULT18X18D"] == {"used": 19, "available": 28}
    larger = {**budgets, "dsp_budget": 156}
    partial, check = _packed_resources(report["utilization"], larger)
    assert "MULT18X18D" not in partial and check["verdict"] == UNDETERMINED
    assert check["detail"] == "incomplete ECP5 utilization"
    _, absent = _packed_resources(report["critical_paths"], budgets)
    assert absent["detail"] == "incomplete ECP5 utilization"


def test_routed_clocks_accept_only_complete_measurements_at_the_requested_clock() -> None:
    """The recorded clock holds at its 50 MHz constraint; another clock or a bad value is refused."""
    report, _ = _recorded()
    fmax = report["fmax"]
    assert _routed_clocks(fmax, 50) == fmax
    assert _routed_clocks(fmax, 25) == {}
    assert _routed_clocks(report["critical_paths"], 50) == {}
    (name,) = fmax
    for achieved in (0, -1.0, math.inf, True, "20"):
        assert _routed_clocks({name: {**fmax[name], "achieved": achieved}}, 50) == {}


def test_calibrated_bounds_need_the_calibrated_tools_units_and_every_resource() -> None:
    """Packed counts are compared only with calibrated tools and units and complete utilisation."""
    report, capture = _recorded()
    resources, _ = _packed_resources(report["utilization"], _budgets())
    versions = capture["versions"]
    bounds = {
        "logic_unit": "TRELLIS_COMB",
        "memory_unit": "DP16KD",
        "logic_upper_bound": 2000,
        "register_upper_bound": 500,
        "memory_upper_bound": 0,
        "dsp_upper_bound": 19,
    }
    assert _resource_estimate_check(bounds, versions, resources)["verdict"] == PASS
    tight = _resource_estimate_check({**bounds, "dsp_upper_bound": 18}, versions, resources)
    assert tight["verdict"] == VIOLATION and tight["detail"] == ["MULT18X18D: 19 > 18"]
    older = {**versions, "nextpnr-ecp5": "nextpnr-ecp5 -- (Version 0.5)"}
    for estimate, tools in (({**bounds, "logic_unit": "LUT4"}, versions), (bounds, older)):
        refused = _resource_estimate_check(estimate, tools, resources)
        assert refused["verdict"] == UNDETERMINED
        assert refused["detail"] == "calibration toolchain or resource units differ"
    incomplete = _resource_estimate_check(bounds, versions, {})
    assert incomplete["detail"] == "incomplete packed core utilization"
