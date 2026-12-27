# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio training in an installation without PyTorch

"""Run the Studio where PyTorch is not installed and read what it says about training."""

from __future__ import annotations

import json
import time
from typing import Any

import pytest
from starlette.testclient import TestClient

from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform import StudioRuntimeSettings
from sc_neurocore.studio.training_refusals import (
    STORED_WEIGHTS_NEED_PYTORCH,
    TRAINING_NEEDS_PYTORCH,
)
from tests.studio_reduced_interpreter import reduced_interpreter, run_in_reduced_interpreter

from tools.host_limits import time_limit

RUN = {"dataset": "synthetic", "epochs": 1, "batch_size": 32, "timesteps": 2, "hidden": [4]}

_SERVICE = """
import importlib.util
import json
import sys
import time

from starlette.testclient import TestClient

from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform import StudioRuntimeSettings

root, source, run = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
settings = StudioRuntimeSettings(
    job_root_path=root + "/jobs",
    audit_log_path=root + "/audit.jsonl",
    job_default_timeout_seconds=3 * float(sys.argv[4]),
)


def ended(job):
    deadline = time.monotonic() + float(sys.argv[4])
    while time.monotonic() < deadline:
        status = client.get(f"/api/training/status/{job}").json()
        if status["status"] in {"completed", "failed", "stopped"}:
            return status
        time.sleep(0.05)
    raise SystemExit("the run did not end")


with TestClient(
    create_app(settings), base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}
) as client:
    started = client.post("/api/training/start", json=run)
    fresh = ended(started.json()["job_id"])
    with client.stream("GET", f"/api/training/stream/{fresh['job_id']}") as stream:
        events = [json.loads(line[6:]) for line in stream.iter_lines() if line.startswith("data: ")]
    restored = client.post("/api/studio/training/weight-restore", json={"source_job_id": source})
    attached = client.post(
        "/api/studio/training/weight-restore/attach", json={"source_job_id": source, "config": run}
    )
    following = ended(attached.json()["job_id"])
print(json.dumps({
    "torch_installed": importlib.util.find_spec("torch") is not None,
    "started": started.status_code,
    "fresh": fresh,
    "last_event": events[-1],
    "restored": [restored.status_code, restored.json()],
    "attached": attached.status_code,
    "following": following,
}))
"""


@pytest.fixture(scope="module")
def answers(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Train a run here, then ask a Studio without PyTorch over the same job folder."""
    pytest.importorskip("torch")
    root = tmp_path_factory.mktemp("without_pytorch")
    settings = StudioRuntimeSettings(
        job_root_path=str(root / "jobs"),
        audit_log_path=str(root / "audit.jsonl"),
        job_default_timeout_seconds=time_limit(900),
    )
    with TestClient(
        create_app(settings), base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}
    ) as client:
        source = client.post("/api/training/start", json=RUN).json()["job_id"]
        deadline = time.monotonic() + time_limit(300.0)
        while client.get(f"/api/training/status/{source}").json()["status"] != "completed":
            assert time.monotonic() < deadline
            time.sleep(0.1)
    python = reduced_interpreter(root / "interpreter", withheld=["torch"])
    found = run_in_reduced_interpreter(
        python, _SERVICE, str(root), source, json.dumps(RUN), str(time_limit(120))
    )
    assert found["torch_installed"] is False
    return found


def test_a_run_says_that_it_needs_pytorch(answers: dict[str, Any]) -> None:
    """The status and the last event of the run name the reason and the remedy."""
    assert answers["started"] == 200
    assert (answers["fresh"]["status"], answers["fresh"]["error"]) == (
        "failed",
        TRAINING_NEEDS_PYTORCH,
    )
    assert TRAINING_NEEDS_PYTORCH in json.dumps(answers["last_event"])
    assert "pip install sc-neurocore[research]" in TRAINING_NEEDS_PYTORCH


def test_stored_weights_say_that_they_need_pytorch(answers: dict[str, Any]) -> None:
    """A restore and a run that starts from stored weights name the same reason."""
    code, body = answers["restored"]
    assert (code, body["detail"]["message"]) == (500, STORED_WEIGHTS_NEED_PYTORCH)
    assert answers["attached"] == 200
    following = answers["following"]
    assert (following["status"], following["error"]) == ("failed", STORED_WEIGHTS_NEED_PYTORCH)
