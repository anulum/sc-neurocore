# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio preset execution boundaries

"""Observe actual bundle creation, including files removed before an HTTP reply."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from textwrap import dedent

from tools.host_limits import time_limit


def test_refused_preset_creates_no_bundle_or_job(tmp_path: Path) -> None:
    """Observe real filesystem events in a fresh interpreter with its own job ledger.

    Parameters
    ----------
    tmp_path : Path
        Private storage for the Studio server and its temporary bundles.
    """
    program = dedent(
        """
        import os
        import sys
        from starlette.testclient import TestClient
        from sc_neurocore.studio.app import create_app

        writes = []
        def observe(event, args):
            if event == "tempfile.mkdtemp" or (
                event == "open" and args[2] & (os.O_CREAT | os.O_WRONLY | os.O_RDWR)
            ):
                writes.append(str(args[0]))

        prefix = "/api/presets/fpga_precision/"
        with TestClient(create_app(), base_url="http://127.0.0.1",
                        headers={"sec-fetch-site": "none"}) as client:
            contract = client.get(prefix + "default-flow/contract").json()
            before = client.get("/api/studio/jobs").json()
            assert before["jobs"] == []
            sys.addaudithook(observe)
            for path, body in [
                ("actions/execute-all", {}),
                ("default-flow/run", {}),
                ("default-flow/run-guarded", contract["guarded_run_request_template"]),
                ("default-flow/run-from-contract", {"contract": contract}),
            ]:
                writes.clear()
                response = client.post(prefix + path, json={
                    **body,
                    "action_overrides": {
                        "auto_tune_adaptive_precision": {"target_error_percent": 7},
                        "unknown": {},
                    },
                })
                assert response.status_code == 422, (path, response.text)
                assert set(response.json()) == {"detail"}, path
                assert not writes, (path, writes)
                assert client.get("/api/studio/jobs").json() == before, path
            writes.clear()
            accepted = client.post(prefix + "default-flow/run", json={})
            assert accepted.status_code == 200
            assert accepted.json()["status"] == "completed"
            assert any(name.endswith("_formal_manifest.json") for name in writes), writes
        """
    )
    subprocess.run(
        [sys.executable, "-B", "-c", program],
        env={
            **os.environ,
            "TMPDIR": str(tmp_path),
            "SC_NEUROCORE_STUDIO_JOB_ROOT": str(tmp_path / "jobs"),
        },
        check=True,
        timeout=time_limit(180),
    )
