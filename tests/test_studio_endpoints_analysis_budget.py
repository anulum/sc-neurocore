# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Studio endpoints analysis budget

"""Focused suite: TestAnalysisBudgetEnforcement from former test_studio_endpoints.py."""

from __future__ import annotations

from typing import Any

import pytest
from starlette.websockets import WebSocketDisconnect

from tests.studio_endpoints_support import (
    MODEL,
    TestClient,
    _budget_client,
)
from tests.studio_endpoints_support import client as client

JOBS = "POST /api/analysis/jobs"


class TestAnalysisBudgetEnforcement:
    """Step and simulation budgets of the Studio analysis endpoints."""

    @pytest.mark.parametrize("route", ["/api/fi-curve", "/api/precision"])
    def test_unrepresentable_analysis_has_no_job_route(
        self, client: TestClient, route: str
    ) -> None:
        """Reject an unrepresentable cost at the actual synchronous entry point."""
        result = client.post(
            route,
            json={"equations": ["dv/dt = I"], "duration": 1e200, "dt": 1e-200},
        )
        assert result.status_code == 422, result.text
        detail = result.json()["detail"]
        assert detail["limit"] == "timestep"
        assert detail["schema_version"] == "studio.analysis.budget.v1"
        assert detail["execution_mode"] == "refused"
        assert detail["async_required"] is False
        assert detail["recommended_route"] is None
        assert "increase the timestep" in detail["reason"]

    def test_compare_refuses_an_unrepresentable_member_before_running(
        self, client: TestClient
    ) -> None:
        """Use the same timing guard when a comparison has a separate clock for each member."""
        bad = {"equations": ["dv/dt = I"], "duration": 1e200, "dt": 1e-200}
        valid = {"equations": ["dv/dt = I"], "duration": 1.0, "dt": 0.1}
        result = client.post("/api/compare", json={"config_a": valid, "config_b": bad})
        assert result.status_code == 422, result.text
        detail = result.json()["detail"]
        assert detail["limit"] == "timestep"
        assert "increase the timestep" in detail["reason"]
        assert "recommended_route" not in detail

    @pytest.mark.parametrize(
        ("route", "current"),
        [
            ("/api/models/simulate", 11.125),
            ("/api/export/svg", 11.25),
            ("/api/export/replay-pack", 11.375),
            ("/api/export/replay-notebook", 11.5),
        ],
    )
    def test_macro_substep_budget_matches_single_runs_and_exports(
        self, route: str, current: float
    ) -> None:
        """Charge two output steps, each with 100 substeps of four states."""
        body: dict[str, str | float] = {
            "name": "HodgkinHuxleyNeuron",
            "duration": 2.0,
            "dt": 0.01,
            "current": current,
        }
        if route in {"/api/export/replay-pack", "/api/export/replay-notebook"}:
            body["mode"] = "model"
        with _budget_client(max_sync_analysis_steps_per_simulation=799) as limited:
            refusal = limited.post(route, json=body)
            assert refusal.status_code == 422, (route, refusal.status_code)
            detail = refusal.json()["detail"]
            assert (detail["limit"], detail["projected"], detail["allowed"]) == (
                "steps_per_simulation",
                800,
                799,
            )
        with _budget_client(max_sync_analysis_steps_per_simulation=800) as exact:
            result = exact.post(route, json=body)
            assert result.status_code == 200, result.text

    def test_mixed_comparison_charges_the_sum_of_each_runs_own_clock(self) -> None:
        """Add 800 catalogue units and four equation steps before comparing."""
        source = {
            "config_a": {"model_name": "HodgkinHuxleyNeuron", "duration": 2.0},
            "config_b": {"equations": ["dv/dt = I"], "dt": 0.25, "duration": 1.0},
        }
        with _budget_client(
            max_sync_analysis_steps_per_simulation=800, max_sync_analysis_total_steps=803
        ) as limited:
            refusal = limited.post("/api/compare", json=source)
            assert refusal.status_code == 422
            detail = refusal.json()["detail"]
            assert (detail["limit"], detail["projected"], detail["allowed"]) == (
                "total_steps",
                804,
                803,
            )
        with _budget_client(max_sync_analysis_total_steps=804) as exact:
            result = exact.post("/api/compare", json=source)
            assert result.status_code == 200, result.text
            runs = result.json()
            assert (runs["a"]["dt"], runs["a"]["n_steps"]) == (1.0, 2)
            assert (runs["b"]["dt"], runs["b"]["n_steps"]) == (0.25, 4)

    def test_batched_catalogue_uses_the_alias_and_model_default_clock(self) -> None:
        """Count a 32-step Poisson run plus four model-default steps."""
        payload = [
            {"name": "PoissonNeuron", "params": {"dt_ms": 0.125}, "duration": 4.0, "seed": 5},
            {"name": "GatedLIFNeuron", "duration": 4.0, "current": 11.125},
        ]
        with _budget_client(max_sync_analysis_total_steps=35) as limited:
            refusal = limited.post("/api/multi-simulate", json=payload)
            assert refusal.status_code == 422
            detail = refusal.json()["detail"]
            assert (detail["limit"], detail["projected"], detail["allowed"]) == (
                "total_steps",
                36,
                35,
            )
        with _budget_client(max_sync_analysis_total_steps=36) as exact:
            result = exact.post("/api/multi-simulate", json=payload)
            assert result.status_code == 200, result.text
            assert [(run["dt"], run["n_steps"]) for run in result.json()] == [(0.125, 32), (1.0, 4)]

    def test_characterisation_budgets_the_same_alias_for_http_and_stream(self) -> None:
        """Reject the faster alias before a synchronous or streamed sample starts."""
        body = {"name": "PoissonNeuron", "params": {"dt_ms": 0.125}, "duration": 4.0}
        with _budget_client(max_sync_analysis_steps_per_simulation=31) as limited:
            refusal = limited.post("/api/characterize", json=body)
            assert refusal.status_code == 422
            detail = refusal.json()["detail"]
            assert (detail["limit"], detail["projected"], detail["allowed"]) == (
                "steps_per_simulation",
                32,
                31,
            )
            with limited.websocket_connect(
                "ws://127.0.0.1:8001/ws/progress", headers={"origin": "http://127.0.0.1:8001"}
            ) as peer:
                peer.send_json({"op": "characterize", "config": body})
                response = peer.receive_json()
                assert response["type"] == "error", response
                assert response["code"] == "analysis_budget_exceeded", response
                with pytest.raises(WebSocketDisconnect) as terminal:
                    peer.receive_json()
                assert terminal.value.code == 1008

    @pytest.mark.parametrize(
        ("route", "has_job"),
        [
            ("/api/simulate", True),
            ("/api/models/simulate", True),
            ("/api/fi-curve", True),
            ("/api/freq-response", True),
            ("/api/bifurcation", True),
            ("/api/sensitivity", True),
            ("/api/heatmap", True),
            ("/api/precision", False),
            ("/api/classify", False),
            ("/api/characterize", False),
            ("/api/export/svg", False),
            ("/api/export/replay-pack", False),
            ("/api/export/replay-notebook", False),
        ],
    )
    def test_a_job_is_recommended_only_where_one_gives_the_answer(
        self, route: str, has_job: bool
    ) -> None:
        """A budget is exceeded alike on every route; only a job of the same kind helps."""
        body: dict[str, Any] = {"duration": 1.0, "dt": 0.25}
        if route in {"/api/models/simulate", "/api/characterize"} or "export" in route:
            body["name"] = "AdExNeuron"
        else:
            body.update(equations=["dv/dt = a * b * I"], params={"a": 1.0, "b": 1.0})
        if "replay" in route:
            body["mode"] = "model"
        if route == "/api/bifurcation":
            body.update(sweep_param="a", sweep_min=1.0, sweep_max=2.0)
        if route == "/api/heatmap":
            body.update(param_x="a", x_min=1.0, x_max=2.0, param_y="b", y_min=1.0, y_max=2.0)
        with _budget_client(max_sync_analysis_steps_per_simulation=3) as limited:
            refusal = limited.post(route, json=body)
        assert refusal.status_code == 422, refusal.text
        detail = refusal.json()["detail"]
        assert detail["limit"] == "steps_per_simulation"
        assert (
            detail["execution_mode"],
            detail["async_required"],
            detail["recommended_route"],
        ) == (("job_required", True, JOBS) if has_job else ("refused", False, None))

    @pytest.mark.parametrize(
        ("payload", "recommended"),
        [
            ({"op": "characterize", "config": {"name": "LIFNeuron"}}, None),
            (
                {
                    "op": "heatmap",
                    "config": {"name": "LIFNeuron", "param_x": "tau_m", "param_y": "v_thresh"},
                },
                JOBS,
            ),
            ({"op": "scan"}, "POST /api/models/scan/jobs"),
        ],
    )
    def test_the_live_connection_enforces_the_budget_of_every_operation(
        self, payload: dict[str, Any], recommended: str | None
    ) -> None:
        """An operation over the budget ends at once and names the job that can run it."""
        with (
            _budget_client(max_sync_analysis_steps_per_simulation=50) as limited,
            limited.websocket_connect(
                "ws://127.0.0.1:8001/ws/progress", headers={"origin": "http://127.0.0.1:8001"}
            ) as peer,
        ):
            peer.send_json(payload)
            while (frame := peer.receive_json())["type"] == "heartbeat":
                pass
        assert (frame["type"], frame["code"]) == ("error", "analysis_budget_exceeded")
        assert frame.get("recommended_route") == recommended

    def test_heatmap_rejected_over_step_budget(self) -> None:
        """A heatmap over the step budget is rejected with the projected and allowed steps."""
        with _budget_client(
            max_sync_analysis_steps_per_simulation=1_000,
            max_sync_analysis_simulations=1_000,
        ) as limited:
            r = limited.post(
                "/api/heatmap",
                json={
                    "model_name": MODEL,
                    "duration": 200.0,
                    "dt": 0.001,
                    "param_x": "v_rest",
                    "x_min": -75,
                    "x_max": -55,
                    "x_steps": 3,
                    "param_y": "a",
                    "y_min": 0,
                    "y_max": 5,
                    "y_steps": 3,
                },
            )
        assert r.status_code == 422
        assert r.json()["detail"]["limit"] == "steps_per_simulation"
        assert r.json()["detail"]["allowed"] == 1_000
        # AdEx records two state variables per step in the shared budget.
        assert r.json()["detail"]["projected"] == 400_000

    def test_sensitivity_rejected_over_simulation_budget(self) -> None:
        """A sensitivity sweep over the simulation budget is rejected with its counts."""
        params = {f"p{i}": float(i + 1) for i in range(10)}
        with _budget_client(max_sync_analysis_simulations=5) as limited:
            r = limited.post(
                "/api/sensitivity",
                json={"model_name": MODEL, "duration": 20.0, "params": params},
            )
        assert r.status_code == 422
        detail = r.json()["detail"]
        assert detail["limit"] == "simulations"
        assert detail["projected"] == 1 + 2 * 10
        assert detail["allowed"] == 5

    def test_multi_simulate_rejected_over_simulation_budget(self) -> None:
        """A multi-simulation over the simulation budget is rejected with its counts."""
        with _budget_client(max_sync_analysis_simulations=1) as limited:
            r = limited.post(
                "/api/multi-simulate",
                json=[
                    {"name": MODEL, "duration": 20.0, "current": 10.0},
                    {"name": "ChayNeuron", "duration": 20.0, "current": 10.0},
                ],
            )
        assert r.status_code == 422
        detail = r.json()["detail"]
        assert detail["limit"] == "simulations"
        assert detail["projected"] == 2
        assert detail["allowed"] == 1

    def test_compare_invalid_cost_fields_reaches_payload_validation(
        self,
        client: TestClient,
    ) -> None:
        """Invalid cost fields reach payload validation and are rejected as invalid input."""
        invalid_config = {
            "equations": ["dv/dt = I"],
            "init": {"v": 0.0},
            "duration": "not-a-number",
            "dt": "not-a-number",
        }
        r = client.post(
            "/api/compare",
            json={"config_a": invalid_config, "config_b": invalid_config},
        )
        assert r.status_code == 422
        assert r.json()["detail"] == "Invalid input"

    def test_bifurcation_rejected_for_non_positive_timestep(self, client: TestClient) -> None:
        """A bifurcation with a non-positive time step is rejected on the timestep limit."""
        r = client.post(
            "/api/bifurcation",
            json={
                "model_name": MODEL,
                "duration": 20.0,
                "dt": 0.0,
                "sweep_param": "v_rest",
                "sweep_min": -75,
                "sweep_max": -55,
                "sweep_steps": 5,
            },
        )
        assert r.status_code == 422
        assert r.json()["detail"]["limit"] == "timestep"

    def test_normal_sensitivity_within_default_budget_passes(self, client: TestClient) -> None:
        """A sensitivity sweep within the default budget succeeds."""
        # The default budget admits ordinary analysis requests unchanged.
        r = client.post(
            "/api/sensitivity",
            json={"model_name": MODEL, "duration": 20.0, "current": 10.0},
        )
        assert r.status_code == 200
        assert "sensitivities" in r.json()
