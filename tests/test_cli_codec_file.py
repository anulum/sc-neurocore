# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Codec file integrity and publication

"""Exercise framed file integrity and transactional output through the console."""

from __future__ import annotations

import hashlib
import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import sc_neurocore
from sc_neurocore.cli import main
from sc_neurocore.spike_codec import probe_codec
from tools.installed_codec_cases import acquisition
from tools.host_limits import time_limit


@pytest.mark.parametrize("damage", ("truncated", "checksum", "suffix", "magic"))
def test_refused_packet_keeps_existing_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], damage: str
) -> None:
    """Refuse malformed files after real encoding without publishing a partial decode."""
    raster, _, _ = acquisition(None)
    source, packet, output = (tmp_path / item for item in ("in.npy", "packets", "out.npy"))
    np.save(source, raster, allow_pickle=False)
    assert main(["codec", "encode", str(source), str(packet), "--codec", "isi"]) == 0
    original = packet.read_bytes()
    changed = {
        "truncated": original[:-33],
        "checksum": original[:-1] + bytes([original[-1] ^ 1]),
        "suffix": original + b"trailing frame data",
        "magic": b"\x00" + original[1:],
    }[damage]
    packet.write_bytes(changed)
    np.save(output, raster[:23], allow_pickle=False)
    previous = output.read_bytes()
    assert main(["codec", "decode", str(packet), str(output), "--force"]) == 1
    error = json.loads(capsys.readouterr().err)["error"]
    assert {
        "truncated": "truncated",
        "checksum": "checksum mismatch",
        "suffix": "trailing bytes",
        "magic": "version",
    }[damage] in error
    assert output.read_bytes() == previous
    assert not tuple(tmp_path.glob(".sc-neurocore-codec-*"))


def test_console_refuses_overwrite_and_alias(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Preserve an existing recording until an explicit successful replacement."""
    raster, _, _ = acquisition(None)
    source = tmp_path / "source.npy"
    packet = tmp_path / "encoded"
    np.save(source, raster, allow_pickle=False)
    packet.write_bytes(b"previous recording")
    command = ["codec", "encode", str(source), str(packet), "--codec", "aer"]
    assert main(command) == 1
    assert "already exists" in json.loads(capsys.readouterr().err)["error"]
    assert packet.read_bytes() == b"previous recording"
    assert main([*command, "--force"]) == 0
    assert packet.read_bytes() != b"previous recording"
    assert main(["codec", "encode", str(source), str(source), "--codec", "aer", "--force"]) == 1
    assert "same file" in json.loads(capsys.readouterr().err)["error"]
    np.testing.assert_array_equal(np.load(source, allow_pickle=False), raster)


@pytest.mark.parametrize(
    ("metadata", "packet_size", "reason"),
    [
        (b"", None, "header size"),
        (b"{}", None, "metadata fields"),
        (None, 0, "packet size"),
        (None, None, "truncated codec file"),
    ],
)
def test_codec_file_rejects_invalid_framing(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    metadata: bytes | None,
    packet_size: int | None,
    reason: str,
) -> None:
    """Reject an incomplete metadata object or invalid frame length before decoding."""
    raster, _, _ = acquisition(None)
    source, packet = tmp_path / "source.npy", tmp_path / "encoded"
    np.save(source, raster, allow_pickle=False)
    assert main(["codec", "encode", str(source), str(packet), "--codec", "isi"]) == 0
    data = packet.read_bytes()
    offset = 13 + struct.unpack_from("!I", data, 9)[0]
    if metadata is not None:
        packet.write_bytes(data[:9] + struct.pack("!I", len(metadata)) + metadata + data[offset:])
    elif packet_size is not None:
        packet.write_bytes(data[:offset] + struct.pack("!I", packet_size) + data[offset + 4 :])
    else:
        packet.write_bytes(data[: offset + 3])
    assert main(["codec", "verify", str(packet)]) == 1
    assert reason in json.loads(capsys.readouterr().err)["error"]


@pytest.mark.parametrize(
    ("codec", "replacement", "reason"),
    [
        ("aer", {"options": {"groups": []}}, "metadata types"),
        ("aer", {"rows": 0}, "invalid recording row count"),
        ("aer", {"channels": 65536}, "channel count must be between"),
        ("aer", {"channels": 1024, "frame_rows": 1025}, "frame exceeds"),
        ("waveform", {"sample_rate_hz": 1 << 31}, "sample rate must be between"),
        ("aer", {"channels": 2}, "geometry disagrees"),
        ("waveform", {"variant": "spike"}, "mode disagrees"),
        ("waveform", {"channels": 1, "rows": 3081, "frame_rows": 3081}, "incompatible dimensions"),
    ],
)
def test_codec_file_refuses_metadata_that_disagrees_with_payload(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    codec: str,
    replacement: dict[str, object],
    reason: str,
) -> None:
    """A valid checksum cannot substitute for agreement between metadata and packet."""
    raster, waveform, _ = acquisition(None)
    source, packet, output = (tmp_path / item for item in ("source.npy", "packets", "out.npz"))
    np.save(source, raster if codec == "aer" else waveform, allow_pickle=False)
    assert main(["codec", "encode", str(source), str(packet), "--codec", codec]) == 0
    data = packet.read_bytes()
    offset = 13 + struct.unpack_from("!I", data, 9)[0]
    header = json.loads(data[13:offset])
    header.update(replacement)
    payload = json.dumps(header, separators=(",", ":")).encode("utf-8")
    amended = data[:9] + struct.pack("!I", len(payload)) + payload + data[offset:-32]
    packet.write_bytes(amended + hashlib.sha256(amended).digest())
    assert main(["codec", "decode", str(packet), str(output)]) == 1
    assert reason in json.loads(capsys.readouterr().err)["error"]
    assert not output.exists()


def test_cancelled_console_write_preserves_destination(tmp_path: Path) -> None:
    """A real interrupt after staging starts must leave the old recording intact."""
    _, waveform, _ = acquisition(None)
    source, output = tmp_path / "input.npy", tmp_path / "encoded"
    np.save(source, np.tile(waveform[:, :1], (40, 1)), allow_pickle=False)
    output.write_bytes(b"previous recording")
    _interrupt_publication(
        [
            "codec",
            "encode",
            str(source),
            str(output),
            "--codec",
            "lossless_stream",
            "--frame-rows",
            "4096",
            "--backend",
            "python",
            "--force",
        ]
    )
    assert output.read_bytes() == b"previous recording"


def _interrupt_publication(command: list[str]) -> None:
    """Interrupt the real CLI at the last step before linking or replacing its output."""
    output = Path(command[3])
    package = Path(sc_neurocore.__file__).resolve().parent.parent
    child = """import signal
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
from sc_neurocore.cli import main

command = sys.argv[2:]
output = Path(command[3])
publication = "os.rename" if "--force" in command else "os.link"
previous = output.read_bytes() if "--force" in command else None


def interrupt_before_publish(event, args):
    '''Send a real interrupt after the writer closes the staged file.'''
    if event == publication and Path(args[1]) == output:
        staged = Path(args[0])
        assert staged.parent.parent == output.parent
        assert staged.stat().st_size > 0
        assert (output.read_bytes() if output.exists() else None) == previous
        signal.raise_signal(signal.SIGINT)


# A background shell can pass SIG_IGN to this non-interactive process.
signal.signal(signal.SIGINT, signal.default_int_handler)
sys.addaudithook(interrupt_before_publish)
raise SystemExit(main(command))
"""
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", child, str(package), *command],
        capture_output=True,
        text=True,
        timeout=time_limit(600),
    )
    assert result.returncode == 130, result.stderr
    assert json.loads(result.stderr)["error"] == "codec command interrupted"
    assert not tuple(output.parent.glob(".sc-neurocore-codec-*"))


@pytest.mark.parametrize("suffix", (".npy", ".npz"))
@pytest.mark.parametrize("overwrite", (False, True))
def test_interrupted_array_export_retries(
    tmp_path: Path, suffix: str, overwrite: bool, capsys: pytest.CaptureFixture[str]
) -> None:
    """Preserve the destination on cancellation and recover all frames on retry."""
    raster, _, _ = acquisition(None)
    source, packet = tmp_path / "source.npy", tmp_path / "capture"
    output = tmp_path / ("decoded samples" + suffix)
    np.save(source, raster, allow_pickle=False)
    assert (
        main(
            [
                "codec",
                "encode",
                str(source),
                str(packet),
                "--codec",
                "aer",
                "--frame-rows",
                "127",
                "--backend",
                "python",
            ]
        )
        == 0
    )
    capsys.readouterr()
    original = packet.read_bytes()
    backend = "rust" if "rust" in probe_codec("aer").backend_choices else "python"
    command = ["codec", "decode", str(packet), str(output), "--backend", backend]
    if overwrite:
        output.write_bytes(b"previous export")
        command.append("--force")
    _interrupt_publication(command)
    assert packet.read_bytes() == original
    if overwrite:
        assert output.read_bytes() == b"previous export"
    else:
        assert not output.exists()

    assert main(command) == 0
    assert json.loads(capsys.readouterr().out)["backend"] == backend
    if suffix == ".npz":
        with np.load(output, allow_pickle=False) as archive:
            assert archive.files == ["raster"]
            decoded = archive["raster"]
    else:
        decoded = np.load(output, allow_pickle=False)
    np.testing.assert_array_equal(decoded, raster, strict=True)
    assert not tuple(tmp_path.glob(".sc-neurocore-codec-*"))


@pytest.mark.parametrize("field", ["rows", "timing_precision"])
def test_reject_duplicate_header_fields(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], field: str
) -> None:
    """A correct file digest must not hide conflicting dimensions or nested options."""
    source, packet, output = (tmp_path / name for name in ("r.npy", "r.sc-codec", "out.npy"))
    np.save(source, acquisition(None)[0], allow_pickle=False)
    args = ["codec", "encode", str(source), str(packet), "--codec", "isi"]
    assert main([*args, "--option", "timing_precision=1"]) == 0
    data = packet.read_bytes()
    end = 13 + struct.unpack_from("!I", data, 9)[0]
    header = data[13:end]
    key = f'"{field}":'.encode()
    assert header.count(key) == 1
    changed = header.replace(key, key + b"2," + key)
    body = data[:9] + struct.pack("!I", len(changed)) + changed + data[end:-32]
    packet.write_bytes(body + hashlib.sha256(body).digest())
    output.write_bytes(b"previous")
    for command in (
        ["inspect", "--file", str(packet)],
        ["verify", str(packet)],
        ["decode", str(packet), str(output), "--force"],
    ):
        assert main(["codec", *command]) == 1
        assert "duplicate field" in json.loads(capsys.readouterr().err)["error"]
    assert output.read_bytes() == b"previous"
