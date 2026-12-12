# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Installed Studio recording export acceptance

"""Exercise the packaged Studio routes and worker with verified simulation recordings."""

from __future__ import annotations

import asyncio
import hashlib
import io
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from sc_neurocore.network.spike_recording_descriptor import verify_simulation_recording
from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform.settings import StudioRuntimeSettings

UPLOADS = "/api/recordings/uploads"
JOBS = "/api/recordings/jobs"


async def _export(
    client: httpx.AsyncClient, packet: bytes, decoder: str, chunk_bytes: int
) -> tuple[dict[str, Any], bytes]:
    """Upload a framed packet, release its staging slot and download the verified export."""
    source = {"kind": "sc-codec", "size": len(packet), "sha256": hashlib.sha256(packet).hexdigest()}
    opened = (await client.post(UPLOADS, json=source)).raise_for_status().json()
    upload = f"{UPLOADS}/{opened['upload_id']}"
    for offset in range(0, len(packet), chunk_bytes):
        chunk = packet[offset : offset + chunk_bytes]
        reply = await client.put(upload, params={"offset": offset}, content=chunk)
        np.testing.assert_equal(reply.raise_for_status().json()["offset"], offset + len(chunk))
    sealed = (await client.post(f"{upload}/seal")).raise_for_status().json()
    np.testing.assert_equal(sealed["sealed"], True)
    spec = {
        "action": "export",
        "source": source,
        "upload_id": opened["upload_id"],
        "backend": decoder,
    }
    job = (await client.post(JOBS, json=spec)).raise_for_status().json()
    (await client.delete(upload)).raise_for_status()
    route = f"{JOBS}/{job['job_id']}"
    async with asyncio.timeout(60):
        while job["status"] in {"pending", "running"}:
            await asyncio.sleep(0.05)
            job = (await client.get(route)).raise_for_status().json()
    np.testing.assert_equal(job["status"], "completed", err_msg=str(job.get("error")))
    result = job["result"]
    artifact = (await client.get(f"{route}/artifact")).raise_for_status()
    digest = hashlib.sha256(artifact.content).hexdigest()
    np.testing.assert_equal(artifact.headers["x-studio-artifact-sha256"], digest)
    np.testing.assert_equal(result["artifact_sha256"], digest)
    np.testing.assert_equal(result["artifact_bytes"], len(artifact.content))
    return result, artifact.content


async def _check_case(
    client: httpx.AsyncClient, root: Path, case: dict[str, object], chunk_bytes: int
) -> dict[str, object]:
    """Compare one job with its original descriptor, file and monitor-checked raster."""
    directory = root / str(case["window"]) / "aer" / "lossless" / str(case["encoder"])
    descriptor = directory / "simulation.json"
    saved = verify_simulation_recording(descriptor)
    np.testing.assert_equal(
        hashlib.sha256(descriptor.read_bytes()).hexdigest(), case["descriptor_sha256"]
    )
    np.testing.assert_equal(saved.codec_sha256, case["codec_sha256"])
    decoder = str(case["decoder"])
    result, content = await _export(client, saved.codec_path.read_bytes(), decoder, chunk_bytes)
    expected = {
        "schema_version": "studio.recording.result.v1",
        "action": "export",
        "source_bytes": saved.codec_size_bytes,
        "verified": True,
        "codec": "aer",
        "variant": "lossless",
        "rows": saved.stop_step - saved.start_step,
        "channels": saved.channels,
        "frames": 4,
        "sample_rate_hz": case["sample_rate_hz"],
        "decode_backend": decoder,
    }
    np.testing.assert_equal({key: result[key] for key in expected}, expected)
    reference = np.load(directory / f"{decoder}.npy", allow_pickle=False)
    with np.load(io.BytesIO(content), allow_pickle=False) as archive:
        np.testing.assert_equal(archive.files, ["raster"])
        raster = archive["raster"]
        np.testing.assert_array_equal(raster, reference, strict=True)
    digest = hashlib.sha256(raster.tobytes()).hexdigest()
    np.testing.assert_equal(digest, case["raster_sha256"])
    return {
        **expected,
        "artifact_bytes": len(content),
        "artifact_sha256": result["artifact_sha256"],
        "raster_sha256": digest,
    }


async def verify_studio_exports(
    root: Path, cases: list[dict[str, object]], backends: tuple[str, ...]
) -> None:
    """Require every window and backend pair to survive the installed Studio export."""
    selected = [case for case in cases if case["codec"] == "aer" and case["variant"] == "lossless"]
    combinations = [
        (window, encoder, decoder)
        for window in ("complete", "late", "silent")
        for encoder in backends
        for decoder in backends
    ]
    np.testing.assert_equal(
        [(case["window"], case["encoder"], case["decoder"]) for case in selected], combinations
    )
    settings = StudioRuntimeSettings(
        enforce_route_policies=True,
        job_root_path=str(root / "jobs"),
        audit_log_path=str(root / "audit.jsonl"),
        benchmark_databank_path=str(root / "databank.jsonl"),
    )
    app = create_app(settings)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1",
            headers={"sec-fetch-site": "none", "x-studio-principal": "simulation-operator"},
        ) as client,
    ):
        info = (await client.get("/api/recordings/catalogue")).raise_for_status().json()
        for case in selected:
            case["studio_export"] = await _check_case(client, root, case, info["chunk_bytes"])
