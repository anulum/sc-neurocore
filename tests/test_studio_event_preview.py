# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio previews for fields with different time resolutions

"""Check multiframe event previews against complete downloaded arrays."""

from __future__ import annotations

import io
import time
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from tests.test_studio_recordings import _JOBS, _upload
from tests.test_studio_recordings import client as client
from tools.host_limits import time_limit


def _completed(client: TestClient, request: dict[str, object]) -> dict[str, Any]:
    """Wait for a verified recording with a deadline scaled to the host."""
    response = client.post(_JOBS, json=request)
    assert response.status_code == 202, response.text
    job: dict[str, Any] = response.json()
    deadline = time.monotonic() + time_limit(30.0)
    while job["status"] in {"pending", "running"} and time.monotonic() < deadline:
        time.sleep(0.05)
        response = client.get(f"{_JOBS}/{job['job_id']}")
        assert response.status_code == 200, response.text
        job = response.json()
    assert job["status"] == "completed", job
    assert job["result"]["verified"] is True
    return job


@pytest.mark.parametrize("variant", ["bin", "sample"])
@pytest.mark.parametrize(("length", "frame_rows"), [(1027, 257), (527, 73)])
def test_event_preview_tracks_each_decoded_field(
    client: TestClient, variant: str, length: int, frame_rows: int
) -> None:
    """Fill each preview across frames even when the first has no power row."""
    samples = np.zeros((length, 3), dtype=np.int16)
    samples[53::61, 0] = -27000
    samples[257::43, 1] = 28000
    buffer = io.BytesIO()
    np.save(buffer, samples, allow_pickle=False)
    upload_id, source = _upload(client, buffer.getvalue(), "npy")
    encoded = _completed(
        client,
        {
            "action": "encode",
            "source": source,
            "upload_id": upload_id,
            "codec": "spike_events",
            "variant": variant,
            "frame_rows": frame_rows,
            "sample_rate_hz": 20000,
            "backend": "python",
        },
    )
    packet = client.get(f"{_JOBS}/{encoded['job_id']}/artifact")
    assert packet.status_code == 200
    upload_id, source = _upload(client, packet.content, "sc-codec")
    exported = _completed(
        client,
        {"action": "export", "source": source, "upload_id": upload_id, "backend": "python"},
    )
    archive = client.get(f"{_JOBS}/{exported['job_id']}/artifact")
    assert archive.status_code == 200
    expected = {"events": length // 20, "power": length // 400}
    if variant == "sample":
        expected["offsets"] = length // 20
    with np.load(io.BytesIO(archive.content), allow_pickle=False) as arrays:
        assert set(arrays.files) == set(expected)
        for job in (encoded, exported):
            preview = job["result"]["preview"]
            assert set(preview) == set(expected)
            for name, rows in expected.items():
                assert arrays[name].shape == (rows, 3)
                np.testing.assert_array_equal(preview[name], arrays[name][:32])
