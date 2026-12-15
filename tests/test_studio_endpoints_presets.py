# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Studio endpoints presets

"""Focused suite: TestPresetsEndpoint from former test_studio_endpoints.py."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from sc_neurocore.studio.presets import PRESETS, get_preset, get_preset_action, get_preset_actions

if TYPE_CHECKING:
    from starlette.testclient import TestClient

from tests.studio_endpoints_support import client as client


class TestPresetsEndpoint:
    """Studio presets, their actions and the guarded default flow."""

    def test_preset_actions_catalog(self, client: TestClient) -> None:
        """The action catalogue counts its actions, at least two."""
        response = client.get("/api/presets/actions/catalog")
        assert response.status_code == 200
        payload = response.json()
        assert payload["count"] == len(payload["actions"])
        assert payload["count"] >= 2

    def test_list_presets(self, client: TestClient) -> None:
        """The preset list holds at least ten presets."""
        r = client.get("/api/presets")
        assert r.status_code == 200
        data = r.json()
        assert len(data) >= 10

    def test_get_preset(self, client: TestClient) -> None:
        """The first listed preset can be fetched by its id."""
        r = client.get("/api/presets")
        presets = r.json()
        first = presets[0]
        r2 = client.get(f"/api/presets/{first['id']}")
        assert r2.status_code == 200
        data = r2.json()
        assert "id" in data

    def test_bursting_preset_captures_bursts_after_adaptation(self, client: TestClient) -> None:
        """Run the public preset inputs and verify spike clusters in the served trace."""
        response = client.get("/api/presets/bursting")
        assert response.status_code == 200
        preset = response.json()
        assert preset["model_name"] == "HindmarshRoseNeuron"

        inputs = {
            "model_name": preset["model_name"],
            "current": preset["current"],
            "duration": preset["duration"],
            "protocol": preset["protocol"],
        }
        simulation = client.post("/api/models/simulate", json=inputs)
        assert simulation.status_code == 200
        result = simulation.json()
        assert result["experiment"]["steps"]["duration_effective_ms"] == 4000.0
        assert result["experiment"]["protocol"]["kind"] == "constant"
        assert result["pattern"]["pattern"] == "bursting"
        assert result["pattern"]["inter_burst_ms"] > 10 * result["pattern"]["burst_isi_ms"]
        spikes = result["spikes"]
        intervals = [right - left for left, right in zip(spikes[:-1], spikes[1:], strict=True)]
        assert len(intervals) > 4
        assert max(intervals) > 10 * min(intervals) > 0

        short = client.post("/api/models/simulate", json={**inputs, "duration": 500.0})
        assert short.status_code == 200
        transient = short.json()
        assert transient["pattern"]["pattern"] == "adapting"
        assert [step for step in spikes if step < transient["n_steps"]] == transient["spikes"]

    def test_fpga_precision_preset_has_studio_actions(self, client: TestClient) -> None:
        """The FPGA precision preset carries adaptive-precision actions."""
        response = client.get("/api/presets/fpga_precision")
        assert response.status_code == 200
        payload = response.json()
        assert "studio_actions" in payload
        assert payload["studio_actions"][0]["endpoint"].startswith("/api/adaptive-precision/")

    def test_fpga_precision_actions_endpoint(self, client: TestClient) -> None:
        """The FPGA precision actions point at adaptive-precision endpoints."""
        response = client.get("/api/presets/fpga_precision/actions")
        assert response.status_code == 200
        payload = response.json()
        assert payload["preset_id"] == "fpga_precision"
        assert isinstance(payload["actions"], list)
        assert payload["actions"][0]["endpoint"].startswith("/api/adaptive-precision/")

    @pytest.mark.parametrize("source", ["preset", "actions", "action", "catalogue snapshot"])
    def test_editing_python_preset_values_preserves_the_served_plan(
        self, client: TestClient, source: str
    ) -> None:
        """Local payload edits leave both the route's plan and action inputs stable."""
        preset_id = "fpga_precision"
        action_id = "auto_tune_adaptive_precision"
        prefix = f"/api/presets/{preset_id}"
        before = client.get(f"{prefix}/default-flow/plan")
        assert before.status_code == 200
        resolve_url = f"{prefix}/actions/{action_id}/resolve"
        original = client.post(resolve_url, json={"overrides": {}})
        assert original.status_code == 200

        if source == "preset":
            preset = get_preset(preset_id)
            assert preset is not None
            action = preset["studio_actions"][0]
        elif source == "actions":
            action = get_preset_actions(preset_id)[0]
        elif source == "action":
            action = get_preset_action(preset_id, action_id)
            assert action is not None
        else:
            preset = next(preset for preset in PRESETS if preset["id"] == preset_id)
            action = preset["studio_actions"][0]

        payload = action["payload_template"]
        weights = payload["layer_weights"][0][0]
        old_weight = weights[0]
        names = payload["layer_names"]
        old_name = names[0]
        try:
            weights[0] = 0.9
            names[0] = "local-input"
            # Template values do not enter the plan's public payload except by fingerprint.
            new_plan = client.get(f"{prefix}/default-flow/plan")
            assert new_plan.status_code == 200
            assert new_plan.json() == before.json()
            resolved = client.post(resolve_url, json={"overrides": {}})
            assert resolved.status_code == 200
            assert resolved.json() == original.json()
        finally:
            weights[0] = old_weight
            names[0] = old_name

    def test_passive_preset_lists_no_actions_and_refuses_execution(
        self, client: TestClient
    ) -> None:
        """An experiment without actions remains usable and cannot execute another preset's action."""
        prefix = "/api/presets/bursting"
        passive = client.get(f"{prefix}/actions")
        assert passive.status_code == 200
        assert passive.json() == {"preset_id": "bursting", "actions": []}
        result = client.post(
            f"{prefix}/actions/auto_tune_adaptive_precision/execute", json={"overrides": {}}
        )
        assert result.status_code == 404
        assert "auto_tune_adaptive_precision" in result.json()["detail"]
        missing = client.get("/api/presets/nonexistent/actions")
        assert missing.status_code == 404
        assert get_preset("nonexistent") is None
        assert get_preset_actions("nonexistent") == []

    def test_fpga_precision_action_resolve_rejects_unknown_override(
        self, client: TestClient
    ) -> None:
        """Resolving an action with an unknown override is rejected with 422."""
        response = client.post(
            "/api/presets/fpga_precision/actions/auto_tune_adaptive_precision/resolve",
            json={"overrides": {"unknown_key": 123}},
        )
        assert response.status_code == 422

    def test_fpga_precision_action_execute_rejects_unknown_override(
        self, client: TestClient
    ) -> None:
        """Executing an action with an unknown override is rejected with 422."""
        response = client.post(
            "/api/presets/fpga_precision/actions/auto_tune_adaptive_precision/execute",
            json={"overrides": {"unknown_key": 123}},
        )
        assert response.status_code == 422

    def test_fpga_precision_execute_all_rejects_bad_override_shape(
        self, client: TestClient
    ) -> None:
        """Executing all actions with a malformed override is rejected with 422."""
        response = client.post(
            "/api/presets/fpga_precision/actions/execute-all",
            json={"action_overrides": {"auto_tune_adaptive_precision": "invalid"}},
        )
        assert response.status_code == 422

    def test_fpga_precision_default_flow_rejects_bad_override_shape(
        self, client: TestClient
    ) -> None:
        """A default-flow run with a malformed override is rejected with 422."""
        response = client.post(
            "/api/presets/fpga_precision/default-flow/run",
            json={"action_overrides": {"auto_tune_adaptive_precision": "invalid"}},
        )
        assert response.status_code == 422

    def test_fpga_precision_default_flow_fingerprint_stable_for_same_input(
        self, client: TestClient
    ) -> None:
        """Two default-flow runs of the same input give the same fingerprint."""
        payload = {
            "action_overrides": {"auto_tune_adaptive_precision": {"target_error_percent": 7.0}}
        }
        first = client.post("/api/presets/fpga_precision/default-flow/run", json=payload)
        second = client.post("/api/presets/fpga_precision/default-flow/run", json=payload)
        assert first.status_code == 200
        assert second.status_code == 200
        first_body = first.json()
        second_body = second.json()
        assert (
            first_body["reproducibility_manifest"]["inputs_fingerprint_sha256"]
            == second_body["reproducibility_manifest"]["inputs_fingerprint_sha256"]
        )

    def test_default_flow_plan_not_found(self, client: TestClient) -> None:
        """The default-flow plan of an unknown preset gives 404."""
        response = client.get("/api/presets/nonexistent/default-flow/plan")
        assert response.status_code == 404

    def test_default_flow_contract_not_found(self, client: TestClient) -> None:
        """The default-flow contract of an unknown preset gives 404."""
        response = client.get("/api/presets/nonexistent/default-flow/contract")
        assert response.status_code == 404

    def test_default_flow_verify_detects_drift(self, client: TestClient) -> None:
        """Verifying a drifted plan reports mismatched order and fingerprints."""
        response = client.post(
            "/api/presets/fpga_precision/default-flow/verify",
            json={
                "action_order": ["generate_adaptive_precision_formal_bundle"],
                "template_fingerprints": {"generate_adaptive_precision_formal_bundle": "0" * 64},
            },
        )
        assert response.status_code == 200
        payload = response.json()
        assert payload["order_match"] is False
        assert payload["fingerprints_match"] is False
        assert payload["verified"] is False

    def test_default_flow_verify_rejects_invalid_fingerprint_format(
        self, client: TestClient
    ) -> None:
        """Verifying with a malformed fingerprint is rejected with 422."""
        response = client.post(
            "/api/presets/fpga_precision/default-flow/verify",
            json={
                "action_order": ["auto_tune_adaptive_precision"],
                "template_fingerprints": {"auto_tune_adaptive_precision": "BAD_HASH"},
                "plan_fingerprint_sha256": "also_bad",
            },
        )
        assert response.status_code == 422

    def test_default_flow_guarded_run_rejects_drift(self, client: TestClient) -> None:
        """A guarded run of a drifted plan is rejected with 422."""
        response = client.post(
            "/api/presets/fpga_precision/default-flow/run-guarded",
            json={
                "action_order": ["generate_adaptive_precision_formal_bundle"],
                "template_fingerprints": {"generate_adaptive_precision_formal_bundle": "0" * 64},
                "plan_fingerprint_sha256": "0" * 64,
            },
        )
        assert response.status_code == 422

    def test_default_flow_guarded_run_requires_plan_fingerprint(self, client: TestClient) -> None:
        """A guarded run without the plan fingerprint is rejected with 422."""
        plan = client.get("/api/presets/fpga_precision/default-flow/plan")
        assert plan.status_code == 200
        plan_payload = plan.json()
        fingerprints = {
            row["action_id"]: row["template_fingerprint_sha256"] for row in plan_payload["actions"]
        }
        response = client.post(
            "/api/presets/fpga_precision/default-flow/run-guarded",
            json={
                "action_order": plan_payload["action_order"],
                "template_fingerprints": fingerprints,
            },
        )
        assert response.status_code == 422

    def test_default_flow_guarded_run_rejects_plan_fingerprint_mismatch(
        self, client: TestClient
    ) -> None:
        """A guarded run with a mismatched plan fingerprint is rejected with 422."""
        plan = client.get("/api/presets/fpga_precision/default-flow/plan")
        assert plan.status_code == 200
        plan_payload = plan.json()
        fingerprints = {
            row["action_id"]: row["template_fingerprint_sha256"] for row in plan_payload["actions"]
        }
        response = client.post(
            "/api/presets/fpga_precision/default-flow/run-guarded",
            json={
                "action_order": plan_payload["action_order"],
                "template_fingerprints": fingerprints,
                "plan_fingerprint_sha256": "f" * 64,
            },
        )
        assert response.status_code == 422

    def test_default_flow_guarded_run_rejects_invalid_fingerprint_format(
        self, client: TestClient
    ) -> None:
        """A guarded run with a malformed fingerprint is rejected with 422."""
        response = client.post(
            "/api/presets/fpga_precision/default-flow/run-guarded",
            json={
                "action_order": ["auto_tune_adaptive_precision"],
                "template_fingerprints": {"auto_tune_adaptive_precision": "BAD_HASH"},
                "plan_fingerprint_sha256": "bad",
            },
        )
        assert response.status_code == 422

    def test_default_flow_run_from_contract_rejects_drift(self, client: TestClient) -> None:
        """A run from a drifted contract is rejected with 422."""
        contract = client.get("/api/presets/fpga_precision/default-flow/contract")
        assert contract.status_code == 200
        payload = contract.json()
        payload["guarded_run_request_template"]["plan_fingerprint_sha256"] = "f" * 64
        response = client.post(
            "/api/presets/fpga_precision/default-flow/run-from-contract",
            json={"contract": payload, "action_overrides": {}},
        )
        assert response.status_code == 422

    def test_default_flow_attest_rejects_missing_repro_manifest(self, client: TestClient) -> None:
        """An attestation without its reproduction manifest is rejected with 422."""
        response = client.post(
            "/api/presets/fpga_precision/default-flow/attest",
            json={
                "run_result": {
                    "preset_id": "fpga_precision",
                    "flow_id": "studio_default_adaptive_precision_v1",
                }
            },
        )
        assert response.status_code == 422

    def test_default_flow_attest_verify_detects_tampered_attestation(
        self, client: TestClient
    ) -> None:
        """Verifying a tampered attestation reports a fingerprint mismatch."""
        run = client.post(
            "/api/presets/fpga_precision/default-flow/run",
            json={
                "action_overrides": {"auto_tune_adaptive_precision": {"target_error_percent": 7.0}}
            },
        )
        assert run.status_code == 200
        run_payload = run.json()
        attest = client.post(
            "/api/presets/fpga_precision/default-flow/attest",
            json={"run_result": run_payload},
        )
        assert attest.status_code == 200
        attest_payload = attest.json()
        attest_payload["attestation_fingerprint_sha256"] = "0" * 64
        verify = client.post(
            "/api/presets/fpga_precision/default-flow/attest/verify",
            json={"run_result": run_payload, "attestation": attest_payload},
        )
        assert verify.status_code == 200
        verify_payload = verify.json()
        assert verify_payload["verified"] is False
        assert verify_payload["checks"]["attestation_fingerprint_match"] is False
