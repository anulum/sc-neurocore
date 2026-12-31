# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — refusals of the recording upload and job routes

"""Meet each refusal of the recording routes with the real service and its real causes.

The upload staging, the job supervisor and the codec probe are the installed
ones. A folder that vanishes, a request above the configured size and a replay
key used twice are what an operator can meet; nothing answers in their place.
"""

from __future__ import annotations

from collections.abc import Iterator
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from sc_neurocore.spike_codec import list_codec_descriptors, probe_codec
from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform.recording_limits import RecordingLimits
from sc_neurocore.studio.platform.settings import StudioRuntimeSettings
from tests.studio_linked_installation import changed_installation, run_in_installation

_UPLOADS = "/api/recordings/uploads"
_JOBS = "/api/recordings/jobs"
_MAX_BYTES = 1024
_MAX_BODY_BYTES = 512

#: One codec without a choice of backends, one with an absent variant and one with nothing else.
_OWN_DESCRIPTIONS = """
from dataclasses import replace

_aer = next(codec for codec in DESCRIPTORS if codec.name == "aer")
_absent = replace(
    _aer.variants[0], name="absent", optional_modules=("sc_neurocore.spike_codec.no_codec",)
)
DESCRIPTORS = (
    replace(_aer, name="without-selector", backend_parameter=False),
    replace(_aer, name="partly-absent", variants=(*_aer.variants, _absent)),
    replace(_aer, name="absent", variants=(_absent,)),
)
"""

_READ_THE_CATALOGUE = """
import json, sys
from starlette.testclient import TestClient
from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform.settings import StudioRuntimeSettings
folder = sys.argv[1]
settings = StudioRuntimeSettings(job_root_path=f"{folder}/jobs", audit_log_path=f"{folder}/audit.jsonl")
with TestClient(create_app(settings), base_url="http://127.0.0.1") as client:
    print(json.dumps(client.get("/api/recordings/catalogue").json()))
"""


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    """Serve the whole Studio over storage of its own with small recording limits.

    Parameters
    ----------
    tmp_path : Path
        Private job, audit and benchmark storage.

    Yields
    ------
    TestClient
        A client signed in as one operator.
    """
    settings = StudioRuntimeSettings(
        enforce_route_policies=True,
        job_root_path=str(tmp_path / "jobs"),
        audit_log_path=str(tmp_path / "audit.jsonl"),
        benchmark_databank_path=str(tmp_path / "benchmarks.jsonl"),
        recording_limits=RecordingLimits(max_bytes=_MAX_BYTES),
        max_request_body_bytes=_MAX_BODY_BYTES,
    )
    headers = {"sec-fetch-site": "none", "x-studio-principal": "alice"}
    with TestClient(create_app(settings), base_url="http://127.0.0.1", headers=headers) as session:
        yield session


def _array() -> tuple[bytes, dict[str, object]]:
    """Save a small raster as NumPy does.

    Returns
    -------
    tuple[bytes, dict[str, object]]
        The file and its declaration.
    """
    buffer = BytesIO()
    np.save(buffer, np.eye(4, dtype=np.int8))
    data = buffer.getvalue()
    return data, {"kind": "npy", "size": len(data), "sha256": sha256(data).hexdigest()}


def test_the_catalogue_offers_what_the_probe_finds(client: TestClient) -> None:
    """Every codec is listed with the backends that the installed modules support."""
    answer = client.get("/api/recordings/catalogue").json()
    assert (answer["max_bytes"], answer["chunk_bytes"]) == (_MAX_BYTES, _MAX_BODY_BYTES)
    offered = {
        (codec["name"], variant["name"]): tuple(variant["backends"])
        for codec in answer["codecs"]
        for variant in codec["variants"]
    }
    assert offered == {
        (codec.name, variant.name): probe_codec(codec.name, variant.name).backend_choices
        for codec in list_codec_descriptors()
        for variant in codec.variants
    }
    assert all("python" in backends for backends in offered.values())


def test_codecs_without_a_usable_backend_are_left_out(tmp_path: Path) -> None:
    """The route hides what the probe cannot import and calls a codec without a selector ``auto``.

    No entry of the committed catalogue is of either kind, so the installation
    of this case describes three codecs of its own. The probe and the route are
    the committed ones.
    """
    source = changed_installation(tmp_path, "spike_codec/_catalogue_data.py", _OWN_DESCRIPTIONS)
    listed = run_in_installation(source, _READ_THE_CATALOGUE, str(tmp_path))["codecs"]
    assert [(entry["name"], [item["name"] for item in entry["variants"]]) for entry in listed] == [
        ("without-selector", ["lossless"]),
        ("partly-absent", ["lossless"]),
    ]
    assert listed[0]["variants"][0]["backends"] == ["auto"]
    assert "python" in listed[1]["variants"][0]["backends"]


def test_unrecognised_upload_identities_are_not_found(client: TestClient) -> None:
    """A name that no upload can have never reaches the storage."""
    url = f"{_UPLOADS}/not-an-upload"
    for answer in (
        client.put(url, params={"offset": 0}, content=b"x"),
        client.post(f"{url}/seal"),
        client.delete(url),
    ):
        assert (answer.status_code, answer.json()) == (
            404,
            {"detail": "Recording upload not found."},
        )


def test_a_chunk_has_to_fit_its_byte_limit(client: TestClient) -> None:
    """An empty chunk and one above the request limit leave the upload as it was."""
    data, source = _array()
    url = f"{_UPLOADS}/{client.post(_UPLOADS, json=source).json()['upload_id']}"
    empty = client.put(url, params={"offset": 0}, content=b"")
    assert empty.json() == {"detail": "Recording chunk is outside its byte limit."}
    long = client.put(url, params={"offset": 0}, content=b"x" * (_MAX_BODY_BYTES + 1))
    assert (empty.status_code, long.status_code) == (413, 413)
    assert client.put(url, params={"offset": 0}, content=data).json()["offset"] == len(data)
    assert client.post(f"{url}/seal").json()["sealed"] is True


def test_a_discarded_upload_is_gone(client: TestClient) -> None:
    """The operator can give a staged recording up; its identity ends with it."""
    _, source = _array()
    url = f"{_UPLOADS}/{client.post(_UPLOADS, json=source).json()['upload_id']}"
    discarded = client.delete(url)
    assert (discarded.status_code, discarded.content) == (204, b"")
    assert client.delete(url).status_code == 404


def test_storage_that_is_gone_is_reported_without_its_path(
    client: TestClient, tmp_path: Path
) -> None:
    """Without its folder the staging cannot keep a file; with it back the upload opens."""
    _, source = _array()
    jobs, moved = tmp_path / "jobs", tmp_path / "moved"
    jobs.rename(moved)
    refused = client.post(_UPLOADS, json=source)
    moved.rename(jobs)
    assert (refused.status_code, refused.json()) == (
        503,
        {"detail": "Recording storage is unavailable."},
    )
    assert client.post(_UPLOADS, json=source).status_code == 201


def test_a_job_above_the_source_limit_is_refused(client: TestClient) -> None:
    """The declared size is compared before an upload is looked for."""
    _, source = _array()
    request = {"action": "inspect", "upload_id": "a" * 48, "source": source}
    refused = client.post(_JOBS, json={**request, "source": {**source, "size": _MAX_BYTES + 1}})
    assert (refused.status_code, refused.json()) == (
        413,
        {"detail": "Recording source exceeds its byte limit."},
    )
    assert client.post(_JOBS, json=request).status_code == 404


def _sealed(client: TestClient) -> dict[str, object]:
    """Stage the raster and return the request that inspects it."""
    data, source = _array()
    upload_id = client.post(_UPLOADS, json=source).json()["upload_id"]
    url = f"{_UPLOADS}/{upload_id}"
    client.put(url, params={"offset": 0}, content=data)
    assert client.post(f"{url}/seal").status_code == 200
    return {"action": "inspect", "upload_id": upload_id, "source": source}


def test_an_option_that_has_no_bytes_is_refused(client: TestClient) -> None:
    """Half of a surrogate pair passes JSON and is refused before a job exists."""
    request = {
        **_sealed(client),
        "action": "encode",
        "codec": "aer",
        "codec_options": {"mode": "\udfff"},
    }
    refused = client.post(
        _JOBS, content=json.dumps(request), headers={"content-type": "application/json"}
    )
    assert (refused.status_code, refused.json()) == (
        422,
        {"detail": "Recording request was refused."},
    )
    admitted = client.post(_JOBS, json={**request, "codec_options": {}})
    assert admitted.status_code == 202, admitted.text


def test_a_replay_key_belongs_to_one_request(client: TestClient) -> None:
    """The key of an admitted job does not hand that job to a different request."""
    request = _sealed(client)
    headers = {"Idempotency-Key": "one-request"}
    first = client.post(_JOBS, json=request, headers=headers)
    assert first.status_code == 202, first.text
    other = client.post(_JOBS, json={**request, "backend": "python"}, headers=headers)
    assert (other.status_code, other.json()) == (
        409,
        {"detail": "The job replay key belongs to another request."},
    )
    assert (
        client.post(_JOBS, json=request, headers=headers).json()["job_id"]
        == (first.json()["job_id"])
    )


def test_unrecognised_job_identities_are_not_found(client: TestClient) -> None:
    """A malformed and an unknown job have the same answer on every route."""
    for job in ("not-a-job", "sj_0123456789abcdef"):
        answers = [
            client.get(f"{_JOBS}/{job}"),
            client.post(f"{_JOBS}/{job}/cancel"),
            client.get(f"{_JOBS}/{job}/artifact"),
        ]
        assert [answer.status_code for answer in answers] == [404, 404, 404]
