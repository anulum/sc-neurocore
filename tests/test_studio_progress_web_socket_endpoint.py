# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Studio progress web socket endpoint

"""Focused suite: TestWebSocketEndpoint from former test_studio_progress.py."""

from __future__ import annotations

from pathlib import Path
import hashlib
import json
import pytest
from tests.studio_progress_support import (
    Principal,
    StudioRuntimeSettings,
    TestClient,
    WebSocketDisconnect,
    create_app,
)
from tests.studio_progress_support import client as client


class TestWebSocketEndpoint:
    """The Studio progress WebSocket and its access policy."""

    def test_ws_unknown_op(self, client: TestClient) -> None:
        """An unknown operation gets an error message."""
        with client.websocket_connect("/ws/progress") as ws:
            ws.send_json({"op": "nonexistent"})
            msg = ws.receive_json()
            assert msg["type"] == "error"
            assert "Unknown op" in msg["msg"]

    def test_ws_invalid_json(self, client: TestClient) -> None:
        """Invalid JSON gets an error message."""
        with client.websocket_connect("/ws/progress") as ws:
            ws.send_text("not json at all")
            msg = ws.receive_json()
            assert msg["type"] == "error"

    def test_binary_opening_frame_closes_with_validation_error(self, client: TestClient) -> None:
        """The text-JSON protocol rejects a binary opening frame cleanly."""
        with client.websocket_connect("/ws/progress") as socket:
            socket.send_bytes(b"{}")
            assert socket.receive_json() == {"type": "error", "msg": "Invalid request"}
            with pytest.raises(WebSocketDisconnect) as disconnect:
                socket.receive_json()
            assert disconnect.value.code == 1008

    def test_client_can_reconnect_after_closing_before_request(self, client: TestClient) -> None:
        """A peer that closes before sending a request does not occupy a worker slot."""
        with client.websocket_connect("/ws/progress"):
            pass
        with client.websocket_connect("/ws/progress") as socket:
            socket.send_json(
                {"op": "characterize", "config": {"name": "AdExNeuron", "duration": 1}}
            )
            while (message := socket.receive_json())["type"] in {"progress", "heartbeat"}:
                continue
            assert message["type"] == "complete", message

    def test_ws_characterize_streams_progress(self, client: TestClient) -> None:
        """A characterisation streams progress and then completes or fails."""
        with client.websocket_connect("/ws/progress") as ws:
            ws.send_json(
                {
                    "op": "characterize",
                    "config": {"name": "LIFNeuron", "current": 10.0, "duration": 50.0},
                }
            )
            messages = []
            for _ in range(100):
                msg = ws.receive_json()
                messages.append(msg)
                if msg["type"] in ("complete", "error"):
                    break

            types = [m["type"] for m in messages]
            assert "complete" in types or "error" in types
            if "complete" in types:
                progress_count = types.count("progress")
                assert progress_count > 0

    @pytest.mark.parametrize(
        "seed_fields",
        [
            {"params": {"seed": 9_223_372_036_854_775_807, "rate_hz": 100}},
            {"seed": 9_223_372_036_854_775_807, "params": {"rate_hz": 100}},
        ],
        ids=["saved-model-parameter", "experiment-seed"],
    )
    def test_ws_characterize_reports_declared_seed_range(
        self, client: TestClient, seed_fields: dict[str, object]
    ) -> None:
        """HTTP and progress report the declared range for either source of a model seed."""
        config = {
            "name": "PoissonNeuron",
            "dt": 1,
            "duration": 20,
            "current": 100,
            "protocol": "constant",
            **seed_fields,
        }
        response = client.post("/api/models/simulate", json=config)
        assert response.status_code == 422
        detail = response.json()["detail"]
        assert detail["field"] == "seed"
        assert detail["reason"] == (
            "PoissonNeuron accepts a seed in [0, 65535]; received 9223372036854775807"
        )

        with client.websocket_connect("/ws/progress") as ws:
            ws.send_json({"op": "characterize", "config": config})
            for _ in range(12):
                frame = ws.receive_json()
                if frame["type"] in ("complete", "error"):
                    break
            assert frame == {
                "type": "error",
                "msg": "seed: the model accepts integers in [0, 65535]",
                "detail": detail,
            }

    def test_ws_characterize_keeps_other_seed_rejections_generic(self, client: TestClient) -> None:
        """Supplying two valid seeds is a request error without a declared-range explanation."""
        config = {
            "name": "PoissonNeuron",
            "params": {"seed": 42, "rate_hz": 100},
            "seed": 43,
            "duration": 20,
        }
        refused = client.post("/api/models/simulate", json=config)
        assert refused.status_code == 422
        with client.websocket_connect("/ws/progress") as ws:
            ws.send_json(
                {
                    "op": "characterize",
                    "config": config,
                }
            )
            for _ in range(12):
                frame = ws.receive_json()
                if frame["type"] in ("complete", "error"):
                    break
            assert frame == {
                "type": "error",
                "msg": "Invalid simulation input",
                "detail": refused.json()["detail"],
            }

    def test_ws_rejects_unconfigured_origin(self) -> None:
        """An unconfigured origin is closed with 1008."""
        app = create_app(
            runtime_settings=StudioRuntimeSettings(
                allowed_hosts=("testserver",),
                websocket_allowed_origins=("https://studio.example.test",),
            )
        )
        client = TestClient(app)

        with (
            pytest.raises(WebSocketDisconnect) as exc_info,
            client.websocket_connect(
                "/ws/progress",
                headers={"origin": "https://attacker.example.test"},
            ),
        ):
            pass

        assert exc_info.value.code == 1008

    def test_ws_policy_rejects_missing_principal(self, tmp_path: Path) -> None:
        """A connection without a principal is closed with 1008 and audited as denied."""
        audit_path = tmp_path / "audit" / "studio.jsonl"
        app = create_app(
            runtime_settings=StudioRuntimeSettings(
                allowed_hosts=("testserver",),
                audit_log_path=str(audit_path),
                enforce_route_policies=True,
            )
        )
        client = TestClient(app)

        with (
            pytest.raises(WebSocketDisconnect) as exc_info,
            client.websocket_connect(
                "/ws/progress",
                headers={"origin": "http://127.0.0.1:8001"},
            ),
        ):
            pass

        row = json.loads(audit_path.read_text(encoding="utf-8"))
        assert exc_info.value.code == 1008
        assert row["action"] == "studio.websocket.progress"
        assert row["decision"] == "deny"
        assert row["principal_id"] is None
        assert row["reason"] == "missing_principal"
        assert row["route"] == "/ws/progress"

    def test_ws_policy_rejects_invalid_bearer_identity_token(self, tmp_path: Path) -> None:
        """An invalid bearer token is closed with 1008 and audited as denied."""
        identity_path = tmp_path / "studio-identities.json"
        audit_path = tmp_path / "audit" / "studio.jsonl"
        identity_path.write_text(
            json.dumps(
                {
                    "schema_version": "sc-neurocore.studio.identity.v1",
                    "service_accounts": [
                        {
                            "principal_id": "svc-admin",
                            "roles": ["studio.admin"],
                            "token_sha256": hashlib.sha256(b"admin-token").hexdigest(),
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        app = create_app(
            runtime_settings=StudioRuntimeSettings(
                allowed_hosts=("testserver",),
                allow_header_principal=False,
                audit_log_path=str(audit_path),
                enforce_route_policies=True,
                identity_file_path=str(identity_path),
            )
        )
        client = TestClient(app)

        with (
            pytest.raises(WebSocketDisconnect) as exc_info,
            client.websocket_connect(
                "/ws/progress",
                headers={
                    "authorization": "Bearer wrong-token",
                    "origin": "http://127.0.0.1:8001",
                },
            ),
        ):
            pass

        row = json.loads(audit_path.read_text(encoding="utf-8"))
        assert exc_info.value.code == 1008
        assert row["action"] == "studio.websocket.progress"
        assert row["decision"] == "deny"
        assert row["reason"] == "invalid_identity_token"

    def test_ws_policy_accepts_browser_session_subprotocol(self, tmp_path: Path) -> None:
        """A browser-session subprotocol is accepted and audited as allowed."""
        audit_path = tmp_path / "audit" / "studio.jsonl"
        app = create_app(
            runtime_settings=StudioRuntimeSettings(
                allowed_hosts=("testserver",),
                allow_header_principal=False,
                audit_log_path=str(audit_path),
                enforce_route_policies=True,
            )
        )
        issued = app.state.studio_browser_session_manager.issue(
            Principal(principal_id="browser-operator", roles=frozenset({"studio.viewer"}))
        )
        client = TestClient(app)

        with client.websocket_connect(
            "/ws/progress",
            headers={"origin": "http://127.0.0.1:8001"},
            subprotocols=["studio-auth", f"studio-bearer.{issued.bearer_token}"],
        ) as ws:
            ws.send_json({"op": "nonexistent"})
            message = ws.receive_json()

        row = json.loads(audit_path.read_text(encoding="utf-8"))
        assert message["type"] == "error"
        assert "Unknown op" in message["msg"]
        assert row["action"] == "studio.websocket.progress"
        assert row["decision"] == "allow"
        assert row["principal_id"] == "browser-operator"
        assert row["reason"] == "authorized"
