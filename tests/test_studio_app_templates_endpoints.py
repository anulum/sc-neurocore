# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Studio app templates endpoints

"""Focused suite: TestTemplatesEndpoints from former test_studio_app.py."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from starlette.testclient import TestClient

import os
from pathlib import Path

import pytest
from sc_neurocore.neurons.model_registry import MODEL_MODULES
from tests.studio_model_descriptor_installation import (
    ask_installation,
    installation_with_descriptors,
)
from tests.studio_app_support import (
    TEMPLATES,
)
from tests.studio_app_support import client as client


class TestTemplatesEndpoints:
    """The Studio template endpoints."""

    def test_list_templates(self, client: TestClient) -> None:
        """The template list holds five templates, LIF among them."""
        r = client.get("/api/templates")
        assert r.status_code == 200
        data = r.json()
        assert len(data) == 5
        names = {t["name"] for t in data}
        assert "lif" in names

    def test_get_template(self, client: TestClient) -> None:
        """A template is returned by name with its equations."""
        r = client.get("/api/templates/lif")
        assert r.status_code == 200
        data = r.json()
        assert data["name"] == "lif"
        assert "equations" in data

    def test_get_nonexistent_template(self, client: TestClient) -> None:
        """An unknown template gives 404."""
        r = client.get("/api/templates/nonexistent")
        assert r.status_code == 404

    @pytest.mark.parametrize("name", list(TEMPLATES.keys()))
    def test_each_template_accessible(self, client: TestClient, name: str) -> None:
        """Each listed template can be fetched."""
        r = client.get(f"/api/templates/{name}")
        assert r.status_code == 200

    def test_an_unreadable_descriptor_is_logged_and_listed_as_invalid(self, tmp_path: Path) -> None:
        """A descriptor the server may not read leaves only its own model invalid, and is logged.

        The descriptor is a copy in a real installation laid out under the
        test's directory, with its read permission removed. The list still
        answers, with every registered model and that one marked invalid.
        """
        source, descriptor = installation_with_descriptors(
            tmp_path / "installation",
            "AdExNeuron",
            real_files=("neurons/model_identity.py", "studio/model_catalogue.py"),
        )
        descriptor.chmod(0o000)
        try:
            assert not os.access(descriptor, os.R_OK), "file modes do not bind this user"
            answer = ask_installation(source, "/api/models", tmp_path)
        finally:
            descriptor.chmod(0o644)

        assert answer["status"] == 200
        rows = answer["body"]
        assert len(rows) == len(MODEL_MODULES)
        invalid = [row for row in rows if row["metadata_state"] == "invalid"]
        assert [row["name"] for row in invalid] == ["AdExNeuron"]
        assert invalid[0]["metadata_error"] == "Model metadata unavailable"
        assert "PermissionError" in answer["log"]
        assert descriptor.name in answer["log"]
