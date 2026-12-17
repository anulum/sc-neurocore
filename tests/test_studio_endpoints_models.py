# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Studio endpoints models

"""Focused suite: TestModelEndpoints from former test_studio_endpoints.py."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from starlette.testclient import TestClient

from pathlib import Path

from tests.studio_model_descriptor_installation import (
    ask_installation,
    installation_with_descriptors,
)
from tests.studio_endpoints_support import (
    MODEL,
)
from tests.studio_endpoints_support import client as client


class TestModelEndpoints:
    """The Studio model catalogue and model simulation endpoints."""

    def test_list_models(self, client: TestClient) -> None:
        """The model catalogue lists more than 100 models."""
        r = client.get("/api/models")
        assert r.status_code == 200
        data = r.json()
        assert len(data) > 100

    def test_model_detail(self, client: TestClient) -> None:
        """A model detail gives its name, parameters, state variables and category."""
        r = client.get(f"/api/models/{MODEL}")
        assert r.status_code == 200
        data = r.json()
        assert data["name"] == MODEL
        assert "params" in data
        assert "state_vars" in data
        assert "category" in data

    def test_model_detail_not_found(self, client: TestClient) -> None:
        """An unknown model gives 404."""
        r = client.get("/api/models/NonexistentModel")
        assert r.status_code == 404

    def test_model_detail_internal_failure_is_500(self, tmp_path: Path) -> None:
        """A model whose committed descriptor is damaged gives 500 without the parser's details.

        The descriptor is a copy in a real installation laid out under the
        test's directory, with a table header left unterminated.
        """
        source, descriptor = installation_with_descriptors(tmp_path / "installation", MODEL)
        descriptor.write_bytes(descriptor.read_bytes() + b"\n[unterminated\n")

        answer = ask_installation(source, f"/api/models/{MODEL}", tmp_path)

        assert answer["status"] == 500
        assert answer["body"] == {"detail": "Internal error"}
        assert "TOMLDecodeError" in answer["log"]

    def test_simulate_model(self, client: TestClient) -> None:
        """A model simulation returns times and states."""
        r = client.post(
            "/api/models/simulate",
            json={
                "name": MODEL,
                "duration": 50.0,
                "current": 10.0,
            },
        )
        assert r.status_code == 200
        data = r.json()
        assert "time" in data
        assert "states" in data
