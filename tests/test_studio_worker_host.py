# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Native Studio factory and worker startup

"""Exercise Studio startup on the real host without replacing OS capabilities."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from tools.host_limits import time_limit


def test_studio_factory_and_worker_host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Import the factory without state and exercise the native execution contract."""
    jobs = tmp_path / "jobs"
    monkeypatch.setenv("SC_NEUROCORE_STUDIO_JOB_ROOT", str(jobs))
    monkeypatch.setenv("SC_NEUROCORE_STUDIO_PROJECT_ROOT", str(tmp_path / "projects"))
    monkeypatch.setenv("SC_NEUROCORE_STUDIO_AUDIT_LOG_PATH", str(tmp_path / "audit.jsonl"))

    from sc_neurocore.studio.app import create_app
    from sc_neurocore.studio.platform.jobs import StudioJobManager
    from sc_neurocore.studio.platform.jobs_worker_limits import StudioWorkerLimits

    assert not list(tmp_path.iterdir())
    if os.name == "posix":
        from fastapi.testclient import TestClient

        with TestClient(
            create_app(), base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}
        ) as client:
            response = client.get("/api/health")
            assert response.status_code == 200
            assert response.json() == {"status": "ok"}
            assert jobs.is_dir()
        return

    from sc_neurocore.studio.platform.jobs_worker_limits import apply_worker_limits
    from sc_neurocore.studio.platform.settings import StudioRuntimeSettings

    reason = "Studio workers require POSIX resource limits and process groups"
    with pytest.raises(RuntimeError, match=reason):
        create_app()
    with pytest.raises(RuntimeError, match=reason):
        create_app(StudioRuntimeSettings(storage_mode="isolated"))
    with pytest.raises(RuntimeError, match=reason):
        StudioWorkerLimits.for_host()
    with pytest.raises(RuntimeError, match=reason):
        apply_worker_limits(
            max_data_bytes=1024**3, max_cpu_seconds=30, max_open_files=256, max_file_bytes=1024**2
        )
    with pytest.raises(RuntimeError, match=reason):
        StudioJobManager(
            root=jobs,
            allowed_kinds=frozenset({"analysis"}),
            default_timeout_seconds=time_limit(120),
            worker_limits=StudioWorkerLimits(1024**3, 256, 1024**2),
        )
    assert not list(tmp_path.iterdir())
