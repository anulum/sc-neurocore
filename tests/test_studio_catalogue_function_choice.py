# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Catalogue function choices through Studio and the two compilers

"""The requested circuit, its arithmetic, its C reference and its record must agree."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from sc_neurocore.compiler.verilog_compiler_config import FUNCTION_LOWERINGS as COMPILER_LOWERINGS
from sc_neurocore.neurons.universal_dsl import UniversalNeuron
from sc_neurocore.refusals import AuthoredRefusal
from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.compile_traceability import build_model_compile_traceability
from sc_neurocore.studio.function_choice import DEFAULT_FUNCTION_LOWERING, FUNCTION_LOWERINGS
from sc_neurocore.studio.model_compile_configuration import (
    ModelCompileRefused,
    resolve_model_compile_configuration,
)
from sc_neurocore.studio.platform import StudioRuntimeSettings
from sc_neurocore.studio.selected_rtl_evidence import selected_rtl_chain

RESONATOR = {"model_name": "ResonateAndFireNeuron", "q_format": "Q16.16"}


@pytest.fixture
def studio(tmp_path: Path) -> Iterator[TestClient]:
    """Run the Studio with its own job store and audit file.

    Parameters
    ----------
    tmp_path : Path
        Directory for this test's real worker outputs.

    Yields
    ------
    TestClient
        Local requests through the application and its process workers.
    """
    settings = StudioRuntimeSettings(
        job_root_path=str(tmp_path / "jobs"), audit_log_path=str(tmp_path / "audit.jsonl")
    )
    with TestClient(
        create_app(settings),
        base_url="http://127.0.0.1",
        headers={"Origin": "http://127.0.0.1:5173"},
    ) as client:
        yield client


@pytest.mark.parametrize("route", ["compile", "cosim"])
@pytest.mark.parametrize("choice", [None, "lut-v2", " v2", 2])
def test_bad_choice_is_a_request_error(studio: TestClient, route: str, choice: object) -> None:
    """Both routes name the invalid choice before a circuit can be built.

    Parameters
    ----------
    studio : TestClient
        Running Studio service.
    route : str
        Compiler or co-simulator.
    choice : object
        An explicit invalid setting, distinct from leaving it out.
    """
    before = studio.get("/api/studio/jobs")
    assert before.status_code == 200
    response = studio.post(f"/api/models/{route}", json={**RESONATOR, "function_lowering": choice})
    assert response.status_code == 422
    after = studio.get("/api/studio/jobs")
    assert after.status_code == 200
    assert after.json() == before.json()
    assert [item["loc"] for item in response.json()["detail"]] == [["body", "function_lowering"]]


@pytest.mark.parametrize(
    "choice", [None, "table", ["lut-v1"], False], ids=["null", "unknown", "array", "boolean"]
)
def test_worker_rejects_an_unknown_function_choice(choice: object) -> None:
    """A job arriving without the HTTP validator cannot fall back to another circuit.

    Parameters
    ----------
    choice : object
        Invalid choice in the raw job payload.
    """
    with pytest.raises(ModelCompileRefused, match="function_lowering"):
        resolve_model_compile_configuration({**RESONATOR, "function_lowering": choice})


@pytest.mark.parametrize("choice", [None, "v2", "lut-v1"], ids=["default", "units", "tables"])
def test_resonator_matches_the_selected_compiler(studio: TestClient, choice: str | None) -> None:
    """Compare Studio output with a direct compile and check all six function calls.

    Parameters
    ----------
    studio : TestClient
        Running Studio service.
    choice : str | None
        Explicit function choice, or omission for the new default.
    """
    request = dict(RESONATOR)
    if choice is not None:
        request["function_lowering"] = choice
    response = studio.post("/api/models/compile", json=request)
    assert response.status_code == 200, response.text
    compiled = response.json()
    method = choice or "v2"
    expected = UniversalNeuron.from_schema("resonate_fire").to_verilog(
        module_name="sc_resonate_fire_neuron", data_width=32, fraction=16, function_lowering=method
    )
    assert compiled["verilog"] == expected
    configuration = compiled["compile_configuration"]
    contract = configuration["numeric_contract"]
    assert configuration["function_lowering"] == contract["function_lowering"] == method
    assert sorted(call["function"] for call in contract["function_calls"]) == [
        "cos",
        "cos",
        "exp",
        "exp",
        "sin",
        "sin",
    ]
    assert [unit["function"] for unit in contract["function_units"]] == (
        ["cos", "exp", "sin"] if method == "v2" else []
    )
    assert [table["function"] for table in contract["lookup_tables"]] == (
        ["cos", "exp", "sin"] if method == "lut-v1" else []
    )
    record = compiled["compile_traceability"]
    assert record["source_payload"]["function_lowering"] == method
    encoded = json.dumps(record["source_payload"], sort_keys=True, separators=(",", ":"))
    assert record["input_sha256"] == hashlib.sha256(encoded.encode()).hexdigest()
    assert record["output"]["rtl_sha256"] == hashlib.sha256(expected.encode()).hexdigest()


def test_the_advertised_default_matches_the_circuit_of_an_older_client(studio: TestClient) -> None:
    """Use the live catalogue schemas to check a co-simulation with no function setting.

    Parameters
    ----------
    studio : TestClient
        Running Studio with GCC and Icarus Verilog.
    """
    schema = studio.get("/openapi.json")
    assert schema.status_code == 200
    document = schema.json()
    for route in ("compile", "cosim"):
        operation = document["paths"][f"/api/models/{route}"]["post"]
        body = operation["requestBody"]["content"]["application/json"]["schema"]
        name = body["$ref"].removeprefix("#/components/schemas/")
        request = document["components"]["schemas"][name]
        field = request["properties"]["function_lowering"]
        assert "function_lowering" not in request["required"]
        assert field["default"] == "v2"
        assert set(field["enum"]) == {"v2", "lut-v1"}

    response = studio.post("/api/models/cosim", json={**RESONATOR, "current": 2, "n_steps": 32})
    assert response.status_code == 200, response.text
    report = response.json()
    expected = UniversalNeuron.from_schema("resonate_fire").to_verilog(
        module_name="sc_resonate_fire_neuron", data_width=32, fraction=16, function_lowering="v2"
    )
    assert report["configuration"]["function_lowering"] == "v2"
    assert report["rtl"]["source_sha256"] == hashlib.sha256(expected.encode()).hexdigest()
    assert report["bit_exact"] and report["sample_count"] == 32


def test_switching_the_resonator_changes_both_circuits_and_their_traces(studio: TestClient) -> None:
    """Require bit-level agreement per mode and an observable difference between modes.

    Parameters
    ----------
    studio : TestClient
        Running Studio with GCC and Icarus Verilog.
    """
    records = []
    for method in ("v2", "lut-v1"):
        request = {**RESONATOR, "function_lowering": method}
        response = studio.post("/api/models/compile", json=request)
        assert response.status_code == 200, response.text
        compiled = response.json()
        response = studio.post("/api/models/cosim", json={**request, "current": 2, "n_steps": 32})
        assert response.status_code == 200, response.text
        report = response.json()
        assert report["configuration"] == compiled["compile_configuration"]
        assert report["configuration"]["function_lowering"] == method
        assert report["sample_count"] == 32
        assert report["bit_exact"] is True and report["first_mismatch"] is None
        assert report["rtl"]["trace_sha256"] == report["reference"]["trace_sha256"]
        stress = report["stress"]
        assert stress["sample_count"] > 0 and stress["bit_exact"] is True
        assert stress["rtl_trace_sha256"] == stress["reference_trace_sha256"]
        chain = selected_rtl_chain(
            compiled["verilog"],
            compile_traceability=compiled["compile_traceability"],
            cosim_parity=report,
        )
        records.append((chain, report["reference"]["source_sha256"]))
        report["configuration"]["function_lowering"] = "lut-v1" if method == "v2" else "v2"
        with pytest.raises(AuthoredRefusal, match="function_lowering"):
            selected_rtl_chain(
                compiled["verilog"],
                compile_traceability=compiled["compile_traceability"],
                cosim_parity=report,
            )

    (units, units_kernel), (tables, tables_kernel) = records
    assert units["compile_input_sha256"] != tables["compile_input_sha256"]
    assert units["rtl_sha256"] != tables["rtl_sha256"]
    assert units_kernel != tables_kernel
    assert units["cosim_rtl_trace_sha256"] != tables["cosim_rtl_trace_sha256"]


def test_the_records_name_the_choices_of_the_compiler() -> None:
    """The Studio keeps the names apart from the compiler, so that the command line program loads none."""
    assert FUNCTION_LOWERINGS == COMPILER_LOWERINGS
    assert DEFAULT_FUNCTION_LOWERING in COMPILER_LOWERINGS


def test_a_record_cannot_claim_a_nonexistent_function_implementation() -> None:
    """The public record builder refuses an invalid setting even outside the worker."""
    selection = resolve_model_compile_configuration(RESONATOR)
    with pytest.raises(ValueError, match="function_lowering"):
        build_model_compile_traceability(
            model_name=selection.model_name,
            schema_name=selection.schema_name,
            schema_sha256=selection.schema_sha256,
            params=selection.params,
            dt=selection.dt,
            integrator=selection.integrator,
            q_format=selection.q_format.q_label,
            module_name=selection.module_name,
            verilog=selection.to_verilog(),
            function_lowering="not-offered",
        )


def test_old_table_records_and_inconsistent_new_records(studio: TestClient) -> None:
    """Accept an older pair together and reject a mixed or contradictory record.

    Parameters
    ----------
    studio : TestClient
        Running Studio service with GCC and Icarus Verilog.
    """
    request = {"model_name": "PerfectIntegratorNeuron", "function_lowering": "lut-v1"}
    selection = resolve_model_compile_configuration(request)
    verilog = selection.to_verilog()
    response = studio.post("/api/models/cosim", json={**request, "current": 1, "n_steps": 12})
    assert response.status_code == 200, response.text
    report = response.json()
    compiled = selection.to_traceability(verilog)
    record = compiled.to_public_dict()
    source = compiled.source_payload_override
    assert source is not None
    # Older inputs and reports carried the method only inside the numeric
    # contract. Reproduce the old serialisation from the same real circuit.
    previous = {key: value for key, value in source.items() if key != "function_lowering"}
    legacy = replace(compiled, source_payload_override=previous).to_public_dict()
    settings = report["configuration"]
    older = {key: value for key, value in settings.items() if key != "function_lowering"}
    old_report = {**report, "configuration": older}
    chain = selected_rtl_chain(verilog, compile_traceability=legacy, cosim_parity=old_report)
    assert chain["compile_input_sha256"] == legacy["input_sha256"] != record["input_sha256"]
    with pytest.raises(AuthoredRefusal, match="function_lowering"):
        selected_rtl_chain(verilog, compile_traceability=record, cosim_parity=old_report)

    for contract in (None, {**settings["numeric_contract"], "function_lowering": "v2"}):
        changed = {**report, "configuration": {**settings, "numeric_contract": contract}}
        with pytest.raises(AuthoredRefusal, match="numeric contract"):
            selected_rtl_chain(verilog, compile_traceability=record, cosim_parity=changed)
    invalid = replace(
        compiled, source_payload_override={**source, "function_lowering": None}
    ).to_public_dict()
    with pytest.raises(AuthoredRefusal, match="function_lowering"):
        selected_rtl_chain(verilog, compile_traceability=invalid, cosim_parity=old_report)
