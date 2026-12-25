# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Studio app health

"""Focused suite: TestHealth from former test_studio_app.py."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from starlette.testclient import TestClient

from tests.studio_app_support import client as client
from tests.studio_linked_installation import SOURCE_PACKAGE, run_in_installation


class TestHealth:
    """The Studio health endpoint."""

    def test_health(self, client: TestClient) -> None:
        """The health endpoint reports ok."""
        r = client.get("/api/health")
        assert r.status_code == 200
        assert r.json() == {"status": "ok"}


_COLD_DETAIL = """
import json
import sys

from sc_neurocore.studio import analysis
from sc_neurocore.studio.app import create_app
from starlette.testclient import TestClient

kernel = "sc_neurocore.compiler.intelligence.bit_true_kernel"
app = create_app()
with TestClient(app, base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}) as client:
    health = client.get("/api/health")
    assert health.status_code == 200 and health.json() == {"status": "ok"}
    assert "/api/precision" in app.openapi()["paths"]
    assert "precision_compare" in dir(analysis)
    eager = kernel in sys.modules
    detail = client.get("/api/models/SCScaledResetAdaptiveIFNeuron")
    assert detail.status_code == 200, detail.text
    config = detail.json()["compile_configuration"]
    loaded = kernel in sys.modules
    from sc_neurocore.studio.precision_compare import precision_compare
    assert analysis.precision_compare is precision_compare
    print(json.dumps({"eager": eager, "loaded": loaded, "config": config}))
"""


def test_cold_health_defers_kernel_until_the_first_model_contract(tmp_path: Path) -> None:
    """Serve health and the schema before lowering a model that needs the wider word."""
    result = run_in_installation(
        SOURCE_PACKAGE.parent,
        _COLD_DETAIL,
        environment={
            "SC_NEUROCORE_STUDIO_JOB_ROOT": str(tmp_path / "jobs"),
            "SC_NEUROCORE_STUDIO_PROJECT_ROOT": str(tmp_path / "projects"),
            "SC_NEUROCORE_STUDIO_AUDIT_LOG_PATH": str(tmp_path / "audit.jsonl"),
        },
    )
    assert result["config"]["default_q_format"] == "Q16.16"
    assert result["config"]["q_formats"] == ["Q16.16"]
    assert result["loaded"] is True
    assert result["eager"] is False
