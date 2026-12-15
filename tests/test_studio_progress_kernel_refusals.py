# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Kernel faults at Studio progress worker admission

"""Exercise the live WebSocket when the kernel refuses to create a worker."""

from __future__ import annotations

import errno
from pathlib import Path
import threading

import pytest
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform import StudioRuntimeSettings
from tests.studio_seccomp_support import Refusal, SECCOMP_AVAILABLE, install_refusals, run_child


def _observe_startup_refusal(root: Path) -> dict[str, object]:
    """Deny thread creation in the application portal after its lifespan has started."""
    settings = StudioRuntimeSettings(allowed_hosts=("testserver",), job_root_path=str(root))
    app = create_app(settings)
    app.state.studio_progress_semaphore = threading.Semaphore(1)
    attempts: list[dict[str, object]] = []
    with TestClient(app, headers={"origin": "http://127.0.0.1:8001"}) as client:
        portal = client.portal
        assert portal is not None
        portal.call(
            install_refusals, [Refusal("clone", errno.EAGAIN), Refusal("clone3", errno.EAGAIN)]
        )
        for _ in range(2):
            with client.websocket_connect("/ws/progress") as websocket:
                websocket.send_json({"op": "characterize", "config": {"name": "AdExNeuron"}})
                frame = websocket.receive_json()
                with pytest.raises(WebSocketDisconnect) as refused:
                    websocket.receive_json()
                attempts.append({"frame": frame, "close_code": refused.value.code})
    return {"attempts": attempts}


@pytest.mark.skipif(not SECCOMP_AVAILABLE, reason="kernel refusal needs Linux x86_64")
def test_worker_start_refusal_closes_with_error_and_releases_capacity(tmp_path: Path) -> None:
    """A second real request also reaches the kernel instead of hitting a leaked slot."""
    result = run_child(
        "import json, sys\n"
        "from pathlib import Path\n"
        "from tests.test_studio_progress_kernel_refusals import _observe_startup_refusal\n"
        "print(json.dumps(_observe_startup_refusal(Path(sys.argv[1]))))\n",
        arguments=(str(tmp_path / "jobs"),),
    )
    assert result["attempts"] == [
        {"frame": {"type": "error", "msg": "Progress operation failed"}, "close_code": 1011},
        {"frame": {"type": "error", "msg": "Progress operation failed"}, "close_code": 1011},
    ]
