# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for Studio WebSocket progress streaming

"""Shared client and helpers for the Studio progress endpoint tests."""

from __future__ import annotations

import hashlib
import json
import os
import queue
import shutil
import subprocess
import sys

from pathlib import Path

from typing import Any

import pytest

fastapi = pytest.importorskip("fastapi")

from starlette.testclient import TestClient

from starlette.websockets import WebSocketDisconnect

from sc_neurocore.studio.app import create_app

from sc_neurocore.studio.platform import Principal, StudioRuntimeSettings

from sc_neurocore.studio.progress import (
    _characterize_with_progress,
    _heatmap_with_progress,
    _scan_with_progress,
)
from tools.host_limits import time_limit


@pytest.fixture(scope="module")
def client() -> TestClient:
    """Return a test client for a Studio application that admits the test host."""
    return TestClient(
        create_app(runtime_settings=StudioRuntimeSettings(allowed_hosts=("testserver",))),
        headers={"origin": "http://127.0.0.1:8001"},
    )


def run_isolated_studio_probe(tmp_path: Path, script: str, *arguments: str) -> dict[str, Any]:
    """Run a real Studio probe with private files and verify its imported package."""
    source = Path(__file__).resolve().parents[1] / "src" / "sc_neurocore"
    package = tmp_path / "legacy-studio" / "src" / "sc_neurocore"
    shutil.copytree(source, package, ignore=shutil.ignore_patterns("__pycache__"))
    result = subprocess.run(
        [sys.executable, "-c", script, *arguments],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(package.parent), "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        check=False,
        timeout=time_limit(120.0),
    )
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    assert isinstance(data, dict)
    assert Path(data.pop("package")).parent == package
    return data


__all__ = [
    "annotations",
    "hashlib",
    "json",
    "queue",
    "Path",
    "Any",
    "pytest",
    "fastapi",
    "TestClient",
    "WebSocketDisconnect",
    "create_app",
    "Principal",
    "StudioRuntimeSettings",
    "_characterize_with_progress",
    "_heatmap_with_progress",
    "_scan_with_progress",
    "client",
    "run_isolated_studio_probe",
]
