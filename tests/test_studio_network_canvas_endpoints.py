# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Studio network canvas endpoints

"""Focused suite: TestEndpoints from former test_studio_network_canvas.py."""

from __future__ import annotations

from typing import TYPE_CHECKING, Never


if TYPE_CHECKING:
    from starlette.testclient import TestClient

import pytest
import base64

from tests.studio_network_canvas_support import (
    create_population,
    create_projection,
)
from tests.studio_network_canvas_support import client as client


class TestEndpoints:
    """The network canvas endpoints: models, populations, validation, simulation and NIR."""

    def test_models_endpoint(self, client: TestClient) -> None:
        """The models endpoint returns a list."""
        r = client.get("/api/graph/models")
        assert r.status_code == 200
        assert isinstance(r.json(), list)

    def test_models_endpoint_surfaces_discovery_failure(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A model discovery failure gives 500."""
        import sc_neurocore.studio.api.design as design_routes

        def _boom() -> Never:
            raise RuntimeError("catalog failed")

        monkeypatch.setattr(design_routes, "graph_available_models", _boom)
        r = client.get("/api/graph/models")
        assert r.status_code == 500
        assert r.json()["detail"] == "Internal error"

    def test_create_population_endpoint(self, client: TestClient) -> None:
        """The population endpoint returns the requested label and count."""
        r = client.post("/api/graph/population", json={"label": "Test", "count": 50})
        assert r.status_code == 200
        data = r.json()
        assert data["label"] == "Test"
        assert data["count"] == 50

    def test_validate_endpoint(self, client: TestClient) -> None:
        """Validating an empty graph reports errors."""
        r = client.post("/api/graph/validate", json={"populations": [], "projections": []})
        assert r.status_code == 200
        data = r.json()
        assert data["valid"] is False
        assert len(data["errors"]) > 0

    def test_simulate_endpoint(self, client: TestClient) -> None:
        """Simulating a valid graph succeeds over 300 steps."""
        exc = create_population(count=30, neuron_type="excitatory")
        inh = create_population(count=10, neuron_type="inhibitory")
        proj = create_projection(exc["id"], inh["id"])
        graph = {"populations": [exc, inh], "projections": [proj], "duration": 30.0}
        r = client.post("/api/graph/simulate", json=graph)
        assert r.status_code == 200
        data = r.json()
        assert data["success"] is True
        assert data["spec"]["n_steps"] == 300

    def test_simulation_preserves_the_decimal_grid_in_the_graph_spec(
        self, client: TestClient
    ) -> None:
        """Count the same steps at graph admission and in its recorded result."""
        population = create_population(count=1, model="AdaptiveThresholdIFNeuron")
        graph = {"populations": [population], "projections": [], "duration": 0.3, "dt": 0.1}
        response = client.post("/api/graph/simulate", json=graph)
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["success"]
        assert result["spec"]["n_steps"] == 3

    def test_simulate_endpoint_reports_validation_errors_in_the_body(
        self, client: TestClient
    ) -> None:
        """Simulating an invalid graph reports its validation errors in the body."""
        exc = create_population(count=30, neuron_type="excitatory")
        proj = create_projection(exc["id"], exc["id"], delay=0.33)
        graph = {"populations": [exc], "projections": [proj], "duration": 30.0}
        r = client.post("/api/graph/simulate", json=graph)
        assert r.status_code == 200
        data = r.json()
        assert data["success"] is False
        assert any("whole number of 0.1 ms steps" in e for e in data["errors"])

    def test_simulate_endpoint_maps_execution_failure_to_422(self, client: TestClient) -> None:
        """Report an actual numerical failure and run a corrected design afterwards."""
        population = create_population(
            count=1, model="AlphaMotorNeuron", drive={"kind": "constant", "current": 1e300}
        )
        graph = {"populations": [population], "projections": [], "duration": 2.0}
        validation = client.post("/api/graph/validate", json=graph)
        assert validation.status_code == 200
        assert validation.json()["valid"] is True

        refused = client.post("/api/graph/simulate", json=graph)

        assert refused.status_code == 422
        assert refused.json()["detail"] == {
            "error": "graph_execution_failed",
            "reason": "graph execution could not produce a finite result",
        }
        population["drive"]["current"] = 1.0
        accepted = client.post("/api/graph/simulate", json=graph)
        assert accepted.status_code == 200
        assert accepted.json()["success"] is True
        assert accepted.json()["spec"]["n_steps"] == 20

    def test_create_population_endpoint_carries_params_and_drive(self, client: TestClient) -> None:
        """The population endpoint keeps parameters and drive."""
        r = client.post(
            "/api/graph/population",
            json={"params": {"tau": 5.0}, "drive": {"kind": "constant", "current": 1.0}, "x": 1},
        )
        assert r.status_code == 200
        data = r.json()
        assert data["params"] == {"tau": 5.0}
        assert data["drive"] == {"kind": "constant", "current": 1.0}

    def test_export_nir_endpoint(self, client: TestClient) -> None:
        """The NIR export returns an HDF5 file with its notes."""
        pop = create_population()
        r = client.post("/api/graph/export-nir", json={"populations": [pop], "projections": []})
        assert r.status_code == 200
        data = r.json()
        # The route now writes a real NIR (HDF5) file and says what NIR cannot carry.
        assert data["schema_version"] == "sc-neurocore.studio.nir-export.v1"
        assert data["filename"] == "network.nir"
        assert base64.b64decode(data["content_base64"])[:8] == b"\x89HDF\r\n\x1a\n"
        assert any("milliseconds" in note for note in data["notes"])

    def test_import_nir_endpoint(self, client: TestClient) -> None:
        """Importing a Studio envelope returns its population."""
        nir = {"nodes": {"a": {"type": "SCLapicqueLIFNeuron", "count": 10}}, "edges": []}
        r = client.post("/api/graph/import-nir", json=nir)
        assert r.status_code == 200
        data = r.json()
        # An envelope an earlier export wrote still opens, and says it was not NIR.
        assert data["origin"] == "studio-envelope"
        assert len(data["graph"]["populations"]) == 1

    def test_export_nir_endpoint_rejects_malformed_graph(self, client: TestClient) -> None:
        """Exporting a malformed graph is rejected with 422 and a reason."""
        r = client.post("/api/graph/export-nir", json={"populations": [{"count": 10}]})
        assert r.status_code == 422
        # The reason travels under the key the Studio client reads out.
        assert r.json()["detail"]["reason"]

    def test_an_exported_nir_file_imports_through_the_route(self, client: TestClient) -> None:
        """An exported NIR file imports back with its population."""
        graph = {"populations": [create_population(count=6)], "projections": [], "dt": 1.0}
        exported = client.post("/api/graph/export-nir", json=graph).json()

        r = client.post(
            "/api/graph/import-nir", json={"content_base64": exported["content_base64"]}
        )
        assert r.status_code == 200
        assert r.json()["origin"] == "studio"
        assert r.json()["graph"]["populations"][0]["count"] == 6

    def test_import_nir_endpoint_names_why_bytes_are_refused(self, client: TestClient) -> None:
        """Unreadable NIR bytes are refused with the reason."""
        r = client.post(
            "/api/graph/import-nir",
            json={"content_base64": base64.b64encode(b"not an HDF5 file").decode("ascii")},
        )
        assert r.status_code == 422
        assert "not a readable NIR graph" in r.json()["detail"]["reason"]

    def test_import_nir_endpoint_names_an_unreadable_envelope_format(
        self, client: TestClient
    ) -> None:
        """An unreadable envelope format is refused with the reason."""
        r = client.post(
            "/api/graph/import-nir", json={"format": "nir-2.0", "nodes": {}, "edges": []}
        )
        assert r.status_code == 422
        assert "unreadable interchange format" in r.json()["detail"]["reason"]

    def test_import_nir_endpoint_rejects_malformed_edges(self, client: TestClient) -> None:
        """Malformed NIR edges are rejected with 422."""
        r = client.post("/api/graph/import-nir", json={"nodes": {"a": {}}, "edges": [{}]})
        assert r.status_code == 422
        assert r.json()["detail"] == {
            "reason": "Graph envelope edge 0 source must be a non-empty string"
        }

    def test_project_load_endpoint_returns_loaded_state(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The project adapter returns a successful load result unchanged."""
        import sc_neurocore.studio.api.design as design_routes

        monkeypatch.setattr(
            design_routes,
            "load_project",
            lambda name, *, revision=None, actor=None, is_admin=True: {
                "name": name,
                "state": {"zoom": 2},
            },
        )

        response = client.get("/api/project/load/example")

        assert response.status_code == 200
        assert response.json() == {"name": "example", "state": {"zoom": 2}}

    def test_project_delete_endpoint_maps_missing_project(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A missing project maps to the established not-found response."""
        import sc_neurocore.studio.api.design as design_routes

        monkeypatch.setattr(
            design_routes,
            "delete_project",
            lambda name, *, actor=None, is_admin=True: {"error": f"Project not found: {name}"},
        )

        response = client.delete("/api/project/missing")

        assert response.status_code == 404
        assert response.json()["detail"] == "Project not found: missing"

    def test_project_delete_endpoint_returns_deleted_project(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A successful project deletion returns its public confirmation."""
        import sc_neurocore.studio.api.design as design_routes

        monkeypatch.setattr(
            design_routes,
            "delete_project",
            lambda name, *, actor=None, is_admin=True: {"deleted": name},
        )

        response = client.delete("/api/project/example")

        assert response.status_code == 200
        assert response.json() == {"deleted": "example"}

    def test_create_projection_endpoint_filters_unknown_fields(self, client: TestClient) -> None:
        """Build, validate and simulate a directed connection with optional editor metadata."""
        first = client.post("/api/graph/population", json={"label": "Source", "count": 2})
        second = client.post("/api/graph/population", json={"label": "Target", "count": 3})
        assert first.status_code == second.status_code == 200
        source, target = first.json(), second.json()
        created = client.post(
            "/api/graph/projection",
            json={
                "source_id": source["id"],
                "target_id": target["id"],
                "weight": 0.5,
                "delay": 0.2,
                "probability": 1.0,
                "rule": "random",
                "label": "Forward connection",
            },
        )
        assert created.status_code == 200
        edge = created.json()
        assert edge == {
            "id": edge["id"],
            "source": source["id"],
            "target": target["id"],
            "weight": 0.5,
            "delay": 0.2,
            "probability": 1.0,
            "rule": "random",
        }

        graph = {"populations": [source, target], "projections": [edge], "duration": 2.0}
        validated = client.post("/api/graph/validate", json=graph)
        assert validated.status_code == 200
        assert validated.json() == {"errors": [], "issues": [], "valid": True}
        response = client.post("/api/graph/simulate", json=graph)
        assert response.status_code == 200
        result = response.json()
        assert result["success"] is True
        assert result["graph_summary"]["n_synapses"] == 6
        executed_edge = result["topology"]["projections"][0]
        assert executed_edge["source"] == source["id"]
        assert executed_edge["target"] == target["id"]
