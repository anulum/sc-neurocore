# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Reasons the Studio gives for a refused recording

"""Upload recordings nobody can process and read the reason from the job service."""

from __future__ import annotations

import hashlib
import io
import json
import struct
import time
import wave
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, get_args

import numpy as np
import pytest
from fastapi.testclient import TestClient
from numpy.typing import ArrayLike
from scipy.io import wavfile

from sc_neurocore.cli.codec.recording import RecordingOptions, encode_recording
from sc_neurocore.spike_codec.recording_refusals import RecordingReason
from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform.recording_limits import RecordingLimits
from sc_neurocore.studio.platform.settings import StudioRuntimeSettings
from sc_neurocore.studio.recording_refusals import RECORDING_REFUSED
from tools.host_limits import time_limit

_RASTER = np.eye(40, 4, dtype=np.int8)
_GEOMETRY: dict[str, object] = {"rows": 40, "channels": 4}


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> Iterator[TestClient]:
    """Serve one Studio with a small recording limit to all cases of the module."""
    root = tmp_path_factory.mktemp("studio")
    app = create_app(
        StudioRuntimeSettings(
            enforce_route_policies=True,
            recording_limits=RecordingLimits(max_bytes=4096),
            job_root_path=str(root / "jobs"),
            audit_log_path=str(root / "audit.jsonl"),
            benchmark_databank_path=str(root / "benchmarks.jsonl"),
        )
    )
    headers = {"sec-fetch-site": "none", "x-studio-principal": "alice"}
    with TestClient(app, base_url="http://127.0.0.1", headers=headers) as session:
        yield session


def _run(client: TestClient, kind: str, data: bytes, **request: object) -> dict[str, Any]:
    """Upload the bytes, run the action on them, discard them and return the finished job."""
    source = {"kind": kind, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    opened = client.post("/api/recordings/uploads", json=source)
    assert opened.status_code == 201, opened.text
    upload = opened.json()["upload_id"]
    path = f"/api/recordings/uploads/{upload}"
    assert client.put(path, params={"offset": 0}, content=data).status_code == 200
    assert client.post(path + "/seal").json()["sealed"] is True
    reply = client.post(
        "/api/recordings/jobs", json={"upload_id": upload, "source": source, **request}
    )
    assert reply.status_code == 202, reply.text
    job: dict[str, Any] = reply.json()
    deadline = time.monotonic() + time_limit(60)
    while job["status"] in {"pending", "running"} and time.monotonic() < deadline:
        time.sleep(0.05)
        job = client.get(f"/api/recordings/jobs/{job['job_id']}").json()
    assert client.delete(path).status_code == 204
    return job


def _npy(samples: ArrayLike) -> bytes:
    """Store an array the way NumPy does."""
    buffer = io.BytesIO()
    np.save(buffer, np.asarray(samples))
    return buffer.getvalue()


def _wav(*, width: int = 2, byte_rate: int | None = None) -> bytes:
    """Store silence at 1 kHz and optionally corrupt the declared byte rate."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(4)
        writer.setsampwidth(width)
        writer.setframerate(1000)
        writer.writeframes(bytes(40 * 4 * width))
    data = buffer.getvalue()
    if byte_rate is None:
        return data
    # The writer emits a standard PCM header with the byte rate at offset 28.
    assert data[28:32] == (4000 * width).to_bytes(4, "little")
    return data[:28] + byte_rate.to_bytes(4, "little") + data[32:]


def _codec_file(tmp_path: Path) -> bytes:
    """Encode the raster in two packets with the installed codec."""
    np.save(tmp_path / "raster.npy", _RASTER)
    options = RecordingOptions(codec="aer", frame_rows=20)
    encode_recording(tmp_path / "raster.npy", tmp_path / "raster.sccf", options, backend="python")
    return (tmp_path / "raster.sccf").read_bytes()


def _sealed(content: bytes) -> bytes:
    """Give changed content the checksum that belongs to it."""
    return content + hashlib.sha256(content).digest()


def _described(original: bytes, **changes: object) -> bytes:
    """Change fields of the description at the head of a codec file."""
    (size,) = struct.unpack_from("!I", original, 9)
    head = json.loads(original[13 : 13 + size]) | changes
    data = json.dumps(head).encode()
    return _sealed(original[:9] + struct.pack("!I", len(data)) + data + original[13 + size : -32])


@pytest.mark.parametrize(
    ("reason", "damage"),
    [
        ("codec_file_format", lambda data: b"RIFF" + data[4:]),
        ("codec_file_truncated", lambda data: data[:-1]),
        ("codec_file_trailing", lambda data: data + b"\0"),
        ("codec_file_checksum", lambda data: data[:-1] + bytes([data[-1] ^ 1])),
        ("codec_file_metadata", lambda data: data[:13] + b"[" + data[14:]),
        ("codec_file_metadata", lambda data: _described(data, comment="more")),
        ("codec_file_metadata", lambda data: _described(data, rows="40")),
        ("codec_unknown", lambda data: _described(data, codec="morse")),
        ("codec_options", lambda data: _described(data, options={"entropy": "auto"})),
        (
            "codec_options",
            lambda data: _described(
                data, codec="delta", variant="lossless", options={"group_size": 300}
            ),
        ),
        (
            "codec_options",
            lambda data: _described(
                data,
                codec="spike_events",
                variant="bin",
                sample_rate_hz=1000,
                options={"bin_samples": 0},
            ),
        ),
        (
            "sample_rate_required",
            lambda data: _described(data, codec="spike_events", variant="bin"),
        ),
        ("geometry_limits", lambda data: _described(data, rows=0)),
        ("codec_file_damaged", lambda data: _described(data, channels=5)),
        ("codec_file_damaged", lambda data: _sealed(data[:-40].replace(b"AER", b"REA"))),
    ],
)
def test_a_codec_file_nobody_can_decode_names_what_is_wrong_with_it(
    client: TestClient, tmp_path: Path, reason: RecordingReason, damage: Callable[[bytes], bytes]
) -> None:
    """A damaged, foreign or altered codec file is refused in the words for its fault."""
    job = _run(client, "sc-codec", damage(_codec_file(tmp_path)), action="verify")

    assert (job["status"], job["error"]) == ("failed", RECORDING_REFUSED[reason])
    assert job["result"] is None and job["artifacts"] == []


@pytest.mark.parametrize(
    ("reason", "kind", "data", "request_fields"),
    [
        ("npy_unreadable", "npy", _npy(_RASTER).replace(b"'shape'", b"(shape'"), {}),
        ("npy_unreadable", "npy", _npy(_RASTER)[:100], {}),
        ("npy_shape", "npy", _npy(np.zeros((2, 2, 2))), {}),
        ("npy_shape", "npy", _npy(["spike", "rest"]), {}),
        ("npy_trailing", "npy", _npy(_RASTER) * 2, {}),
        ("geometry_unused", "npy", _npy(_RASTER), _GEOMETRY),
        ("wav_unreadable", "wav", _wav()[:20], {}),
        ("wav_unreadable", "wav", _wav()[:-8], {}),
        ("wav_unreadable", "wav", _wav(byte_rate=0), {}),
        ("wav_format", "wav", _wav(width=1), {}),
        ("wav_sample_rate", "wav", _wav(), {"sample_rate_hz": 44_100}),
        ("legacy_rle_geometry", "legacy-rle", struct.pack("<I", 161), _GEOMETRY),
    ],
)
def test_a_recording_that_cannot_be_inspected_names_what_is_wrong_with_it(
    client: TestClient,
    reason: RecordingReason,
    kind: str,
    data: bytes,
    request_fields: dict[str, object],
) -> None:
    """The reader of each format says what it could not read."""
    job = _run(client, kind, data, action="inspect", **request_fields)

    assert (job["status"], job["error"]) == ("failed", RECORDING_REFUSED[reason])


@pytest.mark.parametrize(
    ("reason", "kind", "data", "request_fields"),
    [
        ("codec_unknown", "npy", _npy(_RASTER), {"codec": "morse"}),
        ("codec_unknown", "npy", _npy(_RASTER), {"codec": "aer", "variant": "loud"}),
        ("codec_backend", "npy", _npy(_RASTER), {"codec": "aer", "backend": "gpu"}),
        ("codec_options", "npy", _npy(_RASTER), {"codec_options": {"bins": 3}}),
        (
            "codec_options",
            "npy",
            _npy(_RASTER),
            {"codec": "lossless_stream", "codec_options": {"groups": 9}},
        ),
        ("codec_options", "npy", _npy(_RASTER), {"codec": "spike_events", "sample_rate_hz": 1000}),
        ("codec_samples", "npy", _npy(_RASTER * 2), {"codec": "aer"}),
        ("codec_samples", "npy", _npy(_RASTER / 2), {"codec": "lossless_stream"}),
        ("sample_rate_required", "npy", _npy(_RASTER), {"codec": "spike_events"}),
        ("geometry_limits", "npy", _npy(np.zeros((0, 4), dtype=np.int8)), {}),
        ("geometry_limits", "npy", _npy(_RASTER), {"frame_rows": 70_000}),
        ("wav_unreadable", "wav", _wav()[:-8], {"codec": "lossless_stream"}),
        ("wav_unreadable", "wav", _wav(byte_rate=7999), {"codec": "lossless_stream"}),
        ("event_csv_header", "csv", b"time,neuron\n1,2\n", _GEOMETRY),
        ("event_csv_header", "csv", b"sample,channel".ljust(64) + b"1,2\n", _GEOMETRY),
        ("event_csv_line", "csv", b"sample,channel\n1,2,3\n", _GEOMETRY),
        ("event_csv_line", "csv", b"sample,channel\n1,two\n", _GEOMETRY),
        ("event_csv_line", "csv", b"sample,channel\n1,2\n" + b"\xff,3\n", _GEOMETRY),
        ("event_csv_order", "csv", b"sample,channel\n3,1\n2,1\n", _GEOMETRY),
        ("event_csv_order", "csv", b"sample,channel\n3,4\n", _GEOMETRY),
        ("raster_codec_only", "csv", b"sample,channel\n", _GEOMETRY | {"codec": "waveform"}),
        ("legacy_rle_runs", "legacy-rle", struct.pack("<I", 160) + b"\x01\x00", _GEOMETRY),
        ("legacy_rle_runs", "legacy-rle", struct.pack("<I", 160) + b"\x00", _GEOMETRY),
    ],
)
def test_a_recording_that_cannot_be_encoded_names_what_is_wrong_with_it(
    client: TestClient,
    reason: RecordingReason,
    kind: str,
    data: bytes,
    request_fields: dict[str, object],
) -> None:
    """Samples, options and geometry a codec cannot take are refused in their own words."""
    request: dict[str, object] = {"backend": "python", "codec": "aer", **request_fields}
    job = _run(client, kind, data, action="encode", **request)

    assert (job["status"], job["error"]) == ("failed", RECORDING_REFUSED[reason])
    assert job["result"] is None and job["artifacts"] == []


def test_an_encoded_recording_above_the_limit_is_refused_and_a_smaller_one_is_kept(
    client: TestClient,
) -> None:
    """Noise grows when it is encoded; the limit holds for what the codec writes."""
    noise = np.random.default_rng(3).integers(0, 2, (3900, 1), dtype=np.int8)
    request: dict[str, object] = {"action": "encode", "codec": "aer", "backend": "python"}

    grown = _run(client, "npy", _npy(noise), **request)
    kept = _run(client, "npy", _npy(noise[:300]), **request)

    assert (grown["status"], grown["error"]) == ("failed", RECORDING_REFUSED["output_limit"])
    assert (kept["status"], kept["error"]) == ("completed", None)


@pytest.mark.parametrize("action", ["encode", "inspect", "verify", "export"])
def test_studio_counts_the_waveform_and_spikes_together(
    client: TestClient, tmp_path: Path, action: str
) -> None:
    """Refuse two fields that each fit alone before publishing a preview or file.

    Parameters
    ----------
    client : TestClient
        Studio with a 4096-byte limit on recording data.
    tmp_path : Path
        Location for a small, valid recording of silence.
    action : str
        Operation requested from the recording worker.
    """
    samples = np.zeros((410, 2), dtype=np.int16)
    waveform_bytes = samples.size * np.dtype(np.float32).itemsize
    spike_bytes = samples.size * np.dtype(np.int8).itemsize
    assert max(waveform_bytes, spike_bytes) < 4096 < waveform_bytes + spike_bytes
    data = _npy(samples)
    assert len(data) < 4096
    if action == "encode":
        job = _run(
            client, "npy", data, action=action, codec="waveform", variant="full", backend="python"
        )
    else:
        source = tmp_path / "silence.npy"
        source.write_bytes(data)
        packet = tmp_path / "silence.sc-codec"
        encode_recording(source, packet, RecordingOptions("waveform", "full"), backend="python")
        assert packet.stat().st_size < 4096
        job = _run(client, "sc-codec", packet.read_bytes(), action=action, backend="python")
    assert job["status"] == "failed", job
    assert (
        job["error"]
        == "The decoded recording would exceed the size limit of this Studio installation."
    )
    assert job["result"] is None and job["artifacts"] == []


def test_every_reason_of_the_readers_has_its_own_sentence() -> None:
    """No reason is without words, and no two reasons share them."""
    assert set(RECORDING_REFUSED) == set(get_args(RecordingReason))
    assert len(set(RECORDING_REFUSED.values())) == len(RECORDING_REFUSED)


@pytest.mark.parametrize("action", ["inspect", "encode"])
@pytest.mark.parametrize("cut", [0, 1, 22])
def test_float_wav_requires_pcm16_only_when_complete(
    client: TestClient, action: str, cut: int
) -> None:
    """Give a remedy for a valid floating recording and preserve damage reports."""
    stream = io.BytesIO()
    wavfile.write(stream, 44100, np.zeros((2, 2), dtype=np.float32))
    data = stream.getvalue()
    options = {"codec": "lossless_stream", "backend": "python"} if action == "encode" else {}
    job = _run(
        client, "wav", data[:22] if cut == 22 else data[: len(data) - cut], action=action, **options
    )
    assert job["status"] == "failed"
    assert job["result"] is None and job["artifacts"] == []
    if cut:
        assert job["error"] == "The WAV file is damaged or incomplete."
    else:
        assert (
            job["error"]
            == "This WAV uses floating-point samples. Export it as uncompressed signed 16-bit PCM."
        )
