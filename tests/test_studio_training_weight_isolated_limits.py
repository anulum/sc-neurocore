# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Weight restores that exceed the limits of the separate storage service

"""A restore that the storage service has no room for is refused with a reason.

The run is trained by a real worker behind the real storage service and launcher, and its weights
are larger than the seed budget the service was configured with. Same-account sockets establish
the function only, not the separation of identities.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from fastapi import FastAPI
from starlette.testclient import TestClient

from sc_neurocore.studio.api.runtime import build_studio_api_context
from sc_neurocore.studio.api.security import install_studio_security_middleware
from sc_neurocore.studio.api.training_weights import build_training_weights_router
from sc_neurocore.studio.platform import StudioRuntimeSettings
from sc_neurocore.studio.platform.storage_isolated_jobs import IsolatedJobManager
from sc_neurocore.studio.platform.training_process import TRAINING_PROCESS_TASK
from sc_neurocore.studio.training_contract import resolve_training_config
from tests.studio_storage_generation_runs import (
    api_runtime,
    authority as authority,
    base as base,
    launcher as launcher,
    ledger as ledger,
)
from tests.studio_storage_generation_support import FRAME, Authority
from tests.studio_storage_launcher_support import Launcher
from tests.test_studio_storage_isolated_jobs import _configuration, request_on
from tools.host_limits import time_limit


def _application(manager: IsolatedJobManager, root: Path) -> FastAPI:
    """Return the weight routes behind the request security, over the storage service."""
    app = FastAPI()
    context = build_studio_api_context(
        app,
        StudioRuntimeSettings(
            enforce_route_policies=True,
            job_root_path=str(root / "unused-context-jobs"),
            audit_log_path=str(root / "audit.jsonl"),
        ),
    )
    context.studio_job_manager = manager
    app.state.studio_job_manager = manager
    install_studio_security_middleware(app, context)
    app.include_router(build_training_weights_router(context))
    return app


#: A network whose weights take more than one storage frame.
_CONFIG = {"dataset": "synthetic", "hidden": [128, 128], "epochs": 1, "timesteps": 2}


def _jobs(manager: IsolatedJobManager) -> list[str]:
    """Return the jobs the storage service knows."""
    with request_on("/api/studio/jobs", "GET"):
        return [record.job_id for record in manager.list_records()]


def _trained(manager: IsolatedJobManager) -> str:
    """Train that network and return its completed job."""
    config = dict(resolve_training_config(_CONFIG).to_public_dict())
    with request_on("/api/training/start"):
        job = manager.submit_process_task(
            kind="training",
            owner="studio-training",
            request_id="isolated-limits",
            task_path=TRAINING_PROCESS_TASK,
            payload=config,
            training_config=config,
        )
        completed = manager.wait(job.job_id, timeout_seconds=time_limit(900))
    assert completed.status == "completed", completed.error
    return completed.job_id


@pytest.fixture
def isolated(
    base: Path, tmp_path: Path, launcher: Launcher, authority: Authority
) -> Callable[..., tuple[TestClient, IsolatedJobManager]]:
    """Return the routes over the storage service, with limits the test names."""
    assert launcher.process.poll() is None

    def studio(**limits: int) -> tuple[TestClient, IsolatedJobManager]:
        manager = IsolatedJobManager(
            api_runtime(base, authority),
            _configuration(base).model_copy(update=limits),
            allowed_kinds=frozenset({"training"}),
            default_timeout_seconds=time_limit(600),
        )
        client = TestClient(
            _application(manager, tmp_path),
            base_url="http://127.0.0.1",
            headers={
                "x-studio-principal": "alice",
                "x-studio-roles": "studio.admin",
                "sec-fetch-site": "none",
            },
        )
        return client, manager

    return studio


_ROUTES: dict[str, dict[str, object]] = {
    "/api/studio/training/weight-restore": {},
    "/api/studio/training/weight-restore/attach": {"config": _CONFIG},
}


@pytest.mark.parametrize("route", _ROUTES)
def test_weights_larger_than_the_storage_budget_are_refused_with_that_reason(
    isolated: Callable[..., tuple[TestClient, IsolatedJobManager]], route: str
) -> None:
    """The caller learns that a limit refused the weights, as without a separate storage."""
    client, manager = isolated(max_seed_bytes=FRAME)
    source = _trained(manager)
    response = client.post(route, json={"source_job_id": source, **_ROUTES[route]})
    assert (response.status_code, response.json()["detail"]) == (
        422,
        "Studio job seed input exceeds configured size limit.",
    )
    assert _jobs(manager) == [source]


def test_a_request_the_storage_cannot_take_does_not_show_its_diagnostics(
    isolated: Callable[..., tuple[TestClient, IsolatedJobManager]], authority: Authority
) -> None:
    """A client set up for smaller requests refuses the restore plan in general words."""
    _, manager = isolated()
    source = _trained(manager)
    client, narrow = isolated(max_seed_bytes=1 << 20, max_metadata_bytes=256)
    response = client.post("/api/studio/training/weight-restore", json={"source_job_id": source})
    assert (response.status_code, response.json()["detail"]) == (422, "Invalid input")
    assert _jobs(narrow) == [source]
    # The client had opened its connection by then and closed it without a word.
    [closed] = authority.failures
    assert isinstance(closed, EOFError)
    authority.failures.clear()
