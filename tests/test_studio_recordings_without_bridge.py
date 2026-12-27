# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for Studio recordings without the Spike Format Bridge

"""Ask the real service what it reads where the Spike Format Bridge is not installed."""

from __future__ import annotations

from pathlib import Path
from typing import get_args

from sc_neurocore.studio.event_recording import EVENT_RECORDING_UNAVAILABLE
from sc_neurocore.studio.platform.jobs_worker_refusals import SPIKE_LOG_UNAVAILABLE
from sc_neurocore.studio.recording_request import EventRecordingKind
from tests.studio_reduced_interpreter import reduced_interpreter, run_in_reduced_interpreter

_ASK = """
import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform import StudioRuntimeSettings

root = Path(sys.argv[1])
settings = StudioRuntimeSettings(
    job_root_path=str(root / "jobs"), audit_log_path=str(root / "audit.jsonl")
)
with TestClient(
    create_app(settings), base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}
) as client:
    catalogue = client.get("/api/recordings/catalogue").json()
    refusals = {}
    for kind in sys.argv[2:]:
        declared = {"kind": kind, "size": 1, "sha256": "0" * 64}
        answer = client.post("/api/recordings/uploads", json=declared)
        refusals[kind] = [answer.status_code, answer.json()["detail"]]
    array = client.post(
        "/api/recordings/uploads", json={"kind": "npy", "size": 1, "sha256": "0" * 64}
    )
print(json.dumps({"catalogue": catalogue, "refusals": refusals, "array": array.status_code}))
"""


def test_no_event_format_is_offered_or_accepted_without_the_bridge(tmp_path: Path) -> None:
    """Every format of the Bridge is shown as missing and refused, an array is not."""
    kinds = get_args(EventRecordingKind)
    python = reduced_interpreter(tmp_path / "environment", withheld=["spike-format-bridge"])
    said = run_in_reduced_interpreter(python, _ASK, str(tmp_path), *kinds)
    offered = {name: said["catalogue"][f"{name}_available"] for name in kinds}
    assert offered == dict.fromkeys(kinds, False)
    assert not said["catalogue"]["dataset_attachment_available"]
    assert not said["catalogue"]["dataset_export_available"]
    assert said["refusals"] == {kind: [503, EVENT_RECORDING_UNAVAILABLE[kind]] for kind in kinds}
    assert said["array"] == 201


def test_no_spike_log_is_offered_or_accepted_without_its_package(tmp_path: Path) -> None:
    """A Spike Log is shown as missing and refused by name, an array is not."""
    python = reduced_interpreter(tmp_path / "environment", withheld=["spike-log"])
    said = run_in_reduced_interpreter(python, _ASK, str(tmp_path), "slog")
    assert said["catalogue"]["spike_log_available"] is False
    assert said["refusals"] == {"slog": [503, SPIKE_LOG_UNAVAILABLE]}
    assert said["array"] == 201
