# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Studio pipeline process-task contracts

"""Contract tests for the importable Studio pipeline process task."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest

from sc_neurocore.studio.network_graph import create_population, create_projection
from sc_neurocore.studio.platform.jobs import StudioJobContext
from sc_neurocore.studio.platform.pipeline_process import run_pipeline_process_task


def _context(tmp_path: Path) -> StudioJobContext:
    """Return a confined job context for direct process-task tests."""
    work_dir = tmp_path / "job"
    work_dir.mkdir()
    return StudioJobContext(
        job_id="sj_pipeline_test",
        work_dir=work_dir,
        cancel_event=threading.Event(),
        max_artifact_bytes=1024 * 1024,
    )


def test_pipeline_process_task_writes_result_and_action_evidence(tmp_path: Path) -> None:
    """Pipeline task writes the route-compatible result and evidence artifacts."""
    context = _context(tmp_path)

    result = run_pipeline_process_task(
        context,
        {
            "eda_process_cpu_seconds": 30.0,
            "eda_process_memory_bytes": 268435456,
            "graph": {"populations": [], "projections": []},
            "target": "ice40",
        },
    )

    assert result == {
        "errors": ["Network has no populations"],
        "step": "validate",
        "success": False,
    }
    assert [artifact.relative_path for artifact in context.artifacts] == [
        "pipeline/result.json",
        "pipeline/evidence.json",
    ]
    result_payload = json.loads((tmp_path / "job" / "pipeline" / "result.json").read_text())
    evidence_payload = json.loads((tmp_path / "job" / "pipeline" / "evidence.json").read_text())
    assert result_payload == result
    assert evidence_payload["schema_version"] == "studio.action-evidence.v1"
    assert evidence_payload["action_kind"] == "studio.pipeline.run"
    assert evidence_payload["evidence_classification"] == "compile"
    assert evidence_payload["replay_route"] == "POST /api/pipeline/run"
    assert evidence_payload["job_id"] == "sj_pipeline_test"


def test_pipeline_process_task_runs_without_process_limits(tmp_path: Path) -> None:
    """A request that names no EDA limits runs without them and returns the same verdict."""
    context = _context(tmp_path)

    result = run_pipeline_process_task(
        context,
        {"graph": {"populations": [], "projections": []}, "target": "ice40"},
    )

    assert result == {
        "errors": ["Network has no populations"],
        "step": "validate",
        "success": False,
    }
    assert [written.relative_path for written in context.artifacts] == [
        "pipeline/result.json",
        "pipeline/evidence.json",
    ]


def _integrator_network(count: int, *, rule: str, duration: float) -> dict[str, object]:
    """Return one driven population of integrators with exact values, projecting onto itself."""
    population = create_population(
        count=count,
        model="PerfectIntegratorNeuron",
        params={"c_m": 1.0, "v_threshold": 1.0},
        drive={"kind": "constant", "current": 0.375},
    )
    projection = create_projection(population["id"], population["id"], weight=0.5, rule=rule)
    return {
        "populations": [population],
        "projections": [projection],
        "duration": duration,
        "dt": 1.0,
    }


def _network_without_hardware_form() -> dict[str, object]:
    """Return a network of a model that has no hardware lowering."""
    population = create_population(count=2, model="AdExNeuron")
    return {"populations": [population], "projections": [], "duration": 5.0}


@pytest.mark.parametrize(
    ("graph", "success", "step"),
    [
        pytest.param({"populations": [], "projections": []}, False, "validate", id="refused"),
        pytest.param(_network_without_hardware_form(), False, "lower", id="no-hardware-form"),
        pytest.param(
            _integrator_network(1050, rule="all_to_all", duration=2.0),
            False,
            "compile",
            id="beyond-the-compiler",
        ),
        pytest.param(
            _integrator_network(2, rule="all_to_all", duration=12.0),
            True,
            "synthesise",
            id="synthesised",
        ),
    ],
)
def test_a_run_ends_in_a_mapping_written_as_the_result(
    tmp_path: Path, graph: dict[str, object], success: bool, step: str
) -> None:
    """Four ends, three refusals and a netlist, each return the mapping the result file holds."""
    context = _context(tmp_path)

    result = run_pipeline_process_task(context, {"graph": graph})

    assert (result["success"], result["step"]) == (success, step), result.get("error")
    written = json.loads((tmp_path / "job" / "pipeline" / "result.json").read_text())
    assert written == json.loads(json.dumps(result))


def test_the_requested_memory_limit_holds_for_the_synthesis_tool(tmp_path: Path) -> None:
    """A network that synthesises without a limit gets no netlist from a tool held to 16 MiB."""
    graph = _integrator_network(2, rule="all_to_all", duration=12.0)
    payload = {"graph": graph, "eda_process_memory_bytes": 16 * 1024 * 1024}

    result = run_pipeline_process_task(_context(tmp_path), payload)

    assert (result["success"], result["step"]) == (False, "synthesise")
    assert str(result["error"]).startswith("synthesis produced no netlist")


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"graph": []},
        {"graph": {}, "target": "unknown"},
        {"graph": {}, "target": "ice40", "eda_process_cpu_seconds": "fast"},
        {"graph": {}, "target": "ice40", "eda_process_memory_bytes": 1.5},
        {"graph": {}, "target": "ice40", "eda_process_cpu_seconds": 0},
        {"graph": {}, "target": "ice40", "eda_process_wall_seconds": "soon"},
        {"graph": {}, "target": "ice40", "eda_process_wall_seconds": 0},
        {"graph": {}, "target": "ice40", "q_format": "Q4.4"},
    ],
)
def test_pipeline_process_task_rejects_invalid_payloads(
    tmp_path: Path,
    payload: dict[str, object],
) -> None:
    """Invalid process payloads fail before pipeline artifacts are written."""
    context = _context(tmp_path)

    with pytest.raises(ValueError, match="Studio pipeline payload|EDA process (CPU|time) limit"):
        run_pipeline_process_task(context, payload)

    assert context.artifacts == ()
