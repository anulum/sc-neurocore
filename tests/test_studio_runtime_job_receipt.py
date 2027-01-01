# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Synchronous process response identity contracts

"""Bind response receipts to real process jobs without invoking EDA tools."""

from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from sc_neurocore.studio.api import synthesis as synthesis_routes
from sc_neurocore.studio.api.runtime import build_studio_api_context
from sc_neurocore.studio.platform import build_default_studio_runtime_settings
from tests.test_studio_synthesis_terminal import selected_request
from tools.host_limits import time_limit


def test_process_receipt_names_exact_job_and_preserves_stored_result(tmp_path: Path) -> None:
    """Two real workers retain distinct identities; envelope does not alter evidence."""
    settings = replace(build_default_studio_runtime_settings(), job_root_path=str(tmp_path))
    context = build_studio_api_context(FastAPI(), settings)
    responses = [
        context.run_studio_process_job_sync(
            kind="synthesis",
            owner="receipt-test",
            task_path="tests.studio_job_tasks:process_echo_task",
            payload={"sequence": sequence},
            include_job_receipt=True,
        )
        for sequence in range(2)
    ]
    for response in responses:
        receipt = response["studio_job_receipt"]
        assert receipt["job_id"] == response["worker_job_id"]
        assert receipt["status"] == "completed"
        assert receipt["schema_version"] == "studio.job-receipt.v1"
        assert receipt["artifacts"] == [
            {
                "relative_path": "reports/process-result.txt",
                "sha256": sha256(b"process ok").hexdigest(),
                "size_bytes": len(b"process ok"),
            }
        ]
        completed = context.studio_job_manager.wait(
            receipt["job_id"], timeout_seconds=time_limit(300)
        )
        assert completed.result == {
            key: value for key, value in response.items() if key != "studio_job_receipt"
        }
        assert str(tmp_path) not in str(receipt)
    assert (
        responses[0]["studio_job_receipt"]["job_id"] != responses[1]["studio_job_receipt"]["job_id"]
    )


def test_default_process_response_retains_existing_shape(tmp_path: Path) -> None:
    """Non-opted-in callers retain their existing result contract."""
    settings = replace(build_default_studio_runtime_settings(), job_root_path=str(tmp_path))
    context = build_studio_api_context(FastAPI(), settings)
    result = context.run_studio_process_job_sync(
        kind="compiler",
        owner="receipt-test",
        task_path="tests.studio_job_tasks:process_echo_task",
        payload={"sequence": 1},
    )
    assert set(result) == {"payload", "worker_job_id"}


@pytest.mark.parametrize("route", ["run", "multi-target", "terminal", "pnr"])
def test_synthesis_routes_return_the_executed_process_receipt(tmp_path: Path, route: str) -> None:
    """Each route answers with the receipt of the process that did its real work.

    The ledger holds the same answer under the number of the receipt, and every artefact named
    there lies in the folder of that job with its digest. A host without the synthesis tools gives
    a receipt too: the process then reports what is missing.
    """
    source: dict[str, object] = {"verilog": "module t(input a, output y); assign y = a; endmodule"}
    if route == "terminal":  # it judges its records first, so it gets real ones
        source = selected_request()
    elif route == "pnr":  # no job has written this netlist, which the process finds out
        source = {"json_path": "design.json"}
    app = FastAPI()
    context = build_studio_api_context(
        app,
        replace(build_default_studio_runtime_settings(), job_root_path=str(tmp_path)),
    )
    app.include_router(synthesis_routes.build_synthesis_router(context))
    with TestClient(app, headers={"sec-fetch-site": "none"}) as client:
        response = client.post(f"/api/synth/{route}", json=source)
    assert response.status_code == 200, response.text
    result = response.json()
    receipt = result.pop("studio_job_receipt")
    assert (receipt["kind"], receipt["status"]) == ("synthesis", "completed")
    done = context.studio_job_manager.wait(receipt["job_id"], timeout_seconds=time_limit(300))
    assert done.result == result
    for artefact in receipt["artifacts"]:
        written = (tmp_path / receipt["job_id"] / artefact["relative_path"]).read_bytes()
        assert sha256(written).hexdigest() == artefact["sha256"]
        assert len(written) == artefact["size_bytes"]
