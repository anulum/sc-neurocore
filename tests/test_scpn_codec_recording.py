# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — SCPN framed recording exchange tests

"""Exercise SCPN recording exchange without retaining the original producer file."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pytest

from examples.scpn_codec_recording import pack, unpack
from sc_neurocore.cli.codec.recording import decode_recording
from sc_neurocore.scpn import generate_scpn_datastream, read_scpn_datastream, write_scpn_datastream
from sc_neurocore.spike_codec import list_codec_descriptors

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/scpn_codec_recording.py"


@pytest.fixture
def source(tmp_path: Path) -> Path:
    """Write a 16-layer stream ending in a three-row frame."""
    path = tmp_path / "original.json"
    write_scpn_datastream(path, generate_scpn_datastream(n_steps=130, dt_s=0.002, seed=17))
    return path


LOSSLESS = (
    "aer/lossless",
    "delta/lossless",
    "isi/lossless",
    "predictive/ema",
    "predictive/lfsr",
    "predictive/context",
    "predictive/world_model",
    "streaming/lossless",
)


def exchange_receipt(folder: Path, backend: str, *, writing: bool) -> dict[str, dict[str, str]]:
    """Hash each original or restored datastream and both members of its transfer."""
    receipt: dict[str, dict[str, str]] = {}
    if writing:
        folder.mkdir()
    with TemporaryDirectory(dir=folder.parent) as workspace:
        scratch = Path(workspace)
        for scenario, step in (("integral", 0.002), ("fractional", 0.003), ("silent", 0.003)):
            source = scratch / f"{scenario}.json"
            if writing:
                stream = generate_scpn_datastream(n_steps=130, dt_s=step, seed=17)
                if scenario == "silent":
                    stream = replace(stream, spike_train=np.zeros_like(stream.spike_train))
                else:
                    assert stream.spike_train.any()
                write_scpn_datastream(source, stream)
            for codec in LOSSLESS:
                pair = folder / f"{scenario}-{codec.replace('/', '-')}"
                if writing:
                    pack(source, pair, codec=codec, backend=backend)
                    document = source
                else:
                    document = scratch / f"{pair.name}.json"
                    unpack(pair, document, backend=backend)
                assert sorted(p.name for p in pair.iterdir()) == ["context.json", "spikes.sc-codec"]
                context = (pair / "context.json").read_bytes()
                assert json.loads(context)["codec"] == codec
                receipt[f"{scenario}/{codec}"] = {
                    "context": hashlib.sha256(context).hexdigest(),
                    "packet": hashlib.sha256((pair / "spikes.sc-codec").read_bytes()).hexdigest(),
                    "datastream": hashlib.sha256(document.read_bytes()).hexdigest(),
                }
    return receipt


def test_exchange_receipt_survives_transfer(tmp_path: Path) -> None:
    """Require all lossless variants to recover three distinct sources after relocation."""
    outgoing = tmp_path / "outgoing"
    sent = exchange_receipt(outgoing, "python", writing=True)
    assert list(tmp_path.iterdir()) == [outgoing]
    received = outgoing.rename(tmp_path / "received")
    assert exchange_receipt(received, "python", writing=False) == sent
    assert set(LOSSLESS) == {
        f"{codec.name}/{variant.name}"
        for codec in list_codec_descriptors()
        if codec.input_kind == "binary_raster"
        for variant in codec.variants
        if variant.fidelity != "lossy"
    }
    assert len(sent) == 3 * len(LOSSLESS)
    assert len({row["datastream"] for row in sent.values()}) == 3


@pytest.mark.parametrize("codec", LOSSLESS)
def test_exchange_without_source(source: Path, codec: str) -> None:
    """Move the two files, read the raster independently and reproduce the full JSON."""
    expected = source.read_bytes()
    folder = source.parent / "outgoing"
    pack(source, folder, codec=codec, backend="python")
    source.unlink()
    received = folder.rename(source.parent / "received")
    assert sorted(path.name for path in received.iterdir()) == ["context.json", "spikes.sc-codec"]
    metadata = json.loads((received / "context.json").read_bytes())
    assert metadata["codec"] == codec
    assert "spike_train" not in metadata["context"]
    assert "firing_rates" not in metadata["context"]
    raster = received / "decoded.npy"
    result = decode_recording(
        received / "spikes.sc-codec", raster, backend="python", field_name="raster"
    )
    assert result.header.sample_rate_hz == 500
    assert list(result.header.frame_sizes()) == [127, 3]
    unpack(received, source, backend="python")
    assert source.read_bytes() == expected
    stream = read_scpn_datastream(source)
    np.testing.assert_array_equal(np.load(raster, allow_pickle=False), stream.spike_train)
    assert stream.seed == 17


def test_command_preserves_silent_fractional_clock(
    source: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep the exact step in context when the header has no integral sample rate."""
    stream = read_scpn_datastream(source)
    silent = replace(stream, dt_s=0.003, spike_train=np.zeros_like(stream.spike_train))
    write_scpn_datastream(source, silent)
    folder = source.parent / "transfer"
    output = source.parent / "restored.json"
    for action, src, dest in (("pack", source, folder), ("unpack", folder, output)):
        monkeypatch.setattr(sys, "argv", [str(EXAMPLE), action, str(src), str(dest)])
        runpy.run_path(str(EXAMPLE), run_name="__main__")
    decoded = decode_recording(folder / "spikes.sc-codec", backend="python")
    assert decoded.header.sample_rate_hz is None
    assert output.read_bytes() == source.read_bytes()
    with pytest.raises(SystemExit) as error:
        runpy.run_path(str(EXAMPLE), run_name="__main__")
    assert error.value.code == 2
    assert output.read_bytes() == source.read_bytes()
    with pytest.raises(FileExistsError):
        pack(source, folder, codec="aer/lossless", backend="python")


@pytest.mark.parametrize(
    ("data", "reason"),
    [
        (b"[]", "JSON object"),
        (b'{"seed":1,"seed":2}', "duplicate field"),
        (None, "exceeds 64 MiB"),
    ],
    ids=["list", "duplicate", "oversize"],
)
def test_refuse_invalid_source(source: Path, data: bytes | None, reason: str) -> None:
    """Reject ambiguous or oversized input before publishing either member."""
    if data is None:
        with source.open("wb") as output:
            output.truncate(64 * 1024 * 1024 + 1)
    else:
        source.write_bytes(data)
    folder = source.parent / "transfer"
    with pytest.raises(ValueError, match=reason):
        pack(source, folder, codec="aer/lossless", backend="python")
    assert not folder.exists()


def test_refuse_stale_derived_data(source: Path) -> None:
    """Do not silently recompute a contradictory rate supplied by the producer."""
    payload = json.loads(source.read_bytes())
    payload["firing_rates"][0] = 0.0
    source.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="complete canonical"):
        pack(source, source.parent / "transfer", codec="aer/lossless", backend="python")


@pytest.mark.parametrize(
    ("field", "replacement", "reason"),
    [
        ("schema_version", "unknown", "invalid SCPN recording"),
        ("codec_sha256", "0" * 64, "recording digest"),
        ("dt_s", 0.001, "geometry or clock"),
        ("seed", 18, "restored datastream"),
    ],
)
def test_refuse_changed_context(source: Path, field: str, replacement: object, reason: str) -> None:
    """Check both observable header data and source-only fields before writing."""
    folder = source.parent / "transfer"
    pack(source, folder, codec="aer/lossless", backend="python")
    manifest = folder / "context.json"
    payload = json.loads(manifest.read_bytes())
    target = payload if field in payload else payload["context"]
    target[field] = replacement
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    output = source.parent / "restored.json"
    with pytest.raises(ValueError, match=reason):
        unpack(folder, output, backend="python")
    assert not output.exists()


def test_reject_valid_packet_with_changed_final_cell(source: Path) -> None:
    """Detect a changed spike even after the replacement packet digest is supplied."""
    folder = source.parent / "transfer"
    other = source.parent / "other"
    pack(source, folder, codec="aer/lossless", backend="python")
    stream = read_scpn_datastream(source)
    stream.spike_train[-1, -1] ^= 1
    write_scpn_datastream(source, stream)
    pack(source, other, codec="aer/lossless", backend="python")
    packet = (other / "spikes.sc-codec").read_bytes()
    (folder / "spikes.sc-codec").write_bytes(packet)
    manifest = folder / "context.json"
    payload = json.loads(manifest.read_bytes())
    payload["codec_sha256"] = hashlib.sha256(packet).hexdigest()
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    output = source.parent / "restored.json"
    with pytest.raises(ValueError, match="restored datastream"):
        unpack(folder, output, backend="python")
    assert not output.exists()


def test_reject_damaged_trailer_after_collecting_frames(source: Path) -> None:
    """Discard all decoded rows on a final checksum error and allow a clean retry."""
    folder = source.parent / "transfer"
    pack(source, folder, codec="aer/lossless", backend="python")
    packet = folder / "spikes.sc-codec"
    manifest = folder / "context.json"
    original = packet.read_bytes()
    context = manifest.read_bytes()
    damaged = original[:-1] + bytes([original[-1] ^ 1])
    packet.write_bytes(damaged)
    fields = json.loads(context)
    fields["codec_sha256"] = hashlib.sha256(damaged).hexdigest()
    manifest.write_text(json.dumps(fields), encoding="utf-8")
    output = source.parent / "restored.json"
    with pytest.raises(ValueError, match="codec file checksum mismatch"):
        unpack(folder, output, backend="python")
    assert set(source.parent.iterdir()) == {source, folder}
    packet.write_bytes(original)
    manifest.write_bytes(context)
    unpack(folder, output, backend="python")
    assert output.read_bytes() == source.read_bytes()
