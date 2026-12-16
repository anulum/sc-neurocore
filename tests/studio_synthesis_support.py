# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for Studio Synthesis Dashboard

"""Provide real Studio HTTP fixtures for synthesis and bounded upload contracts."""

from __future__ import annotations

import resource
from collections.abc import Iterator
from contextlib import contextmanager
import json

import pytest

fastapi = pytest.importorskip("fastapi")

from starlette.testclient import TestClient

from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform import StudioRuntimeSettings
from sc_neurocore.studio.synthesis import (
    _parse_yosys_json,
    check_tools,
    estimate_resources,
    multi_target_synthesis,
    run_synthesis,
)
from sc_neurocore.studio.synthesis_profiles import _DEVICE_CAPACITY, _TARGETS


@pytest.fixture(scope="module")
def client() -> TestClient:
    """Provide the real Studio API for synthesis requests and evidence."""
    return TestClient(create_app(), base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"})


@pytest.fixture(scope="module")
def large_body_client() -> TestClient:
    """Provide the real synthesis API with a declared four-MiB upload budget."""
    settings = StudioRuntimeSettings(max_request_body_bytes=4 * 1024 * 1024)
    return TestClient(
        create_app(runtime_settings=settings),
        base_url="http://127.0.0.1",
        headers={"sec-fetch-site": "none"},
    )


__all__ = [
    "annotations",
    "json",
    "pytest",
    "fastapi",
    "TestClient",
    "create_app",
    "StudioRuntimeSettings",
    "_DEVICE_CAPACITY",
    "_TARGETS",
    "_parse_yosys_json",
    "check_tools",
    "estimate_resources",
    "multi_target_synthesis",
    "run_synthesis",
    "client",
    "large_body_client",
]


@contextmanager
def file_size_limit(limit: int) -> Iterator[None]:
    """Lower the soft ``RLIMIT_FSIZE`` of this process and its children, then restore it.

    A tool started inside the block inherits the limit, and the kernel stops it
    with ``SIGXFSZ`` when a file it writes would grow past ``limit`` bytes.
    """
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE, (limit if hard < 0 else min(limit, hard), hard))
    try:
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
