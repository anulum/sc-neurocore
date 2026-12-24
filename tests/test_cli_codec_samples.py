# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Codec acquisition and export adapters

"""Run the console with time-major NumPy, PCM and event-table file inputs."""

from __future__ import annotations

from collections.abc import Iterator
import json
import wave
from pathlib import Path

import numpy as np
import pytest

from sc_neurocore.cli import main
from sc_neurocore.cli.codec.recording import RecordingOptions, open_recording_source
from sc_neurocore.cli.codec.samples import OutputField, Samples, write_decoded_samples
from sc_neurocore.spike_codec import WaveformCodec
from tools.installed_codec_cases import acquisition


@pytest.mark.parametrize("header", ["sample,channel\n", "sample,channel".ljust(63) + "\r\n"])
def test_event_csv_and_partial_windows(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], header: str
) -> None:
    """A sorted event table recreates the original binary raster and silent tail."""
    raster, _, _ = acquisition(None)
    source, packet, output = (tmp_path / item for item in ("events.csv", "packets", "out.npy"))
    events = [f"{sample},{channel}" for sample, channel in np.argwhere(raster)]
    source.write_bytes((header + "\n".join(events) + "\n").encode("utf-8"))
    encode = [
        "codec",
        "encode",
        str(source),
        str(packet),
        "--codec",
        "aer",
        "--frame-rows",
        "97",
    ]
    assert main(encode) == 1
    assert "needs --rows" in json.loads(capsys.readouterr().err)["error"]
    geometry = ["--rows", str(raster.shape[0]), "--channels", str(raster.shape[1])]
    assert main([*encode, *geometry]) == 0
    assert main(["codec", "decode", str(packet), str(output)]) == 0
    np.testing.assert_array_equal(np.load(output, allow_pickle=False), raster)
    with source.open("a", encoding="utf-8") as stream:
        stream.write(events[-1] + "\n")
    saved = packet.read_bytes()
    assert main([*encode, *geometry, "--force"]) == 1
    assert "sorted, unique" in json.loads(capsys.readouterr().err)["error"]
    assert packet.read_bytes() == saved


def test_pcm_waveform_input_and_refusals(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Stream multichannel PCM16 into a lossless file and refuse a truncated acquisition."""
    _, waveform, rate = acquisition(None)
    source, packet, output = (tmp_path / item for item in ("signal.wav", "packets", "out.npy"))
    with wave.open(str(source), "wb") as writer:
        writer.setparams((waveform.shape[1], 2, rate, len(waveform), "NONE", "uncompressed"))
        writer.writeframes(waveform.astype("<i2").tobytes())
    command = [
        "codec",
        "encode",
        str(source),
        str(packet),
        "--codec",
        "lossless_stream",
        "--backend",
        "python",
        "--frame-rows",
        "127",
        "--option",
        "groups=2",
    ]
    assert main([*command, "--sample-rate", str(rate // 2)]) == 1
    assert "disagrees" in json.loads(capsys.readouterr().err)["error"]
    assert main(command) == 0
    assert main(["codec", "decode", str(packet), str(output)]) == 0
    np.testing.assert_array_equal(np.load(output, allow_pickle=False), waveform)
    source.write_bytes(source.read_bytes()[:-3])
    previous = packet.read_bytes()
    assert main([*command, "--force"]) == 1
    error = json.loads(capsys.readouterr().err)["error"]
    assert "truncated PCM16" in error
    assert f"{waveform.size * 2 - 3} data bytes available" in error
    assert f"{waveform.shape[1] * 2} bytes per frame" in error
    assert packet.read_bytes() == previous


@pytest.mark.parametrize(
    ("content", "geometry", "codec", "reason"),
    [
        ("sample,channel".ljust(64) + "0,0\n1,1\n", (20, 3), "aer", "sample,channel header"),
        ("invalid\n0,0\n", (20, 3), "aer", "sample,channel header"),
        ("sample,channel\n0,0,1\n", (20, 3), "aer", "one sample and channel"),
        ("sample,channel\n0,0\n", (20, 3), "waveform", "only be encoded by a raster"),
        ("sample,channel\n0,0\n", (0, 3), "aer", "row count"),
        ("sample,channel\n0,0\n", (20, 0), "aer", "channel count"),
    ],
)
def test_event_csv_invalid_contracts(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    content: str,
    geometry: tuple[int, int],
    codec: str,
    reason: str,
) -> None:
    """Reject unknown event geometry and malformed CSV without publishing packets."""
    source, packet = tmp_path / "events.csv", tmp_path / "recording"
    source.write_text(content, encoding="utf-8")
    assert (
        main(
            [
                "codec",
                "encode",
                str(source),
                str(packet),
                "--codec",
                codec,
                "--rows",
                str(geometry[0]),
                "--channels",
                str(geometry[1]),
            ]
        )
        == 1
    )
    assert reason in json.loads(capsys.readouterr().err)["error"]
    assert not packet.exists()


def test_sample_file_types_and_implicit_channel(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Accept a 1-D channel and refuse incompatible shape, format or geometry flags."""
    _, waveform, rate = acquisition(None)
    source, packet, output = (tmp_path / item for item in ("mono.npy", "packets", "out.npy"))
    np.save(source, waveform[:, 0], allow_pickle=False)
    encode = ["codec", "encode", str(source), str(packet), "--codec", "lossless_stream"]
    assert main([*encode, "--rows", str(len(waveform)), "--channels", "1"]) == 1
    assert "apply only to event CSV" in json.loads(capsys.readouterr().err)["error"]
    assert main(encode) == 0
    assert main(["codec", "decode", str(packet), str(output)]) == 0
    np.testing.assert_array_equal(np.load(output, allow_pickle=False), waveform[:, :1])
    np.save(source, waveform[:, :, None], allow_pickle=False)
    assert main([*encode, "--force"]) == 1
    assert "one- or two-dimensional" in json.loads(capsys.readouterr().err)["error"]

    pcm8 = tmp_path / "pcm8.wav"
    with wave.open(str(pcm8), "wb") as stream:
        stream.setparams((1, 1, rate, len(waveform), "NONE", "uncompressed"))
        stream.writeframes((waveform[:, 0] >> 8).astype(np.uint8).tobytes())
    assert main(["codec", "encode", str(pcm8), str(packet), "--codec", "waveform", "--force"]) == 1
    assert "signed 16-bit samples" in json.loads(capsys.readouterr().err)["error"]
    unknown = source.with_suffix(".dat")
    source.rename(unknown)
    assert (
        main(["codec", "encode", str(unknown), str(packet), "--codec", "waveform", "--force"]) == 1
    )
    assert "sample input must be" in json.loads(capsys.readouterr().err)["error"]


@pytest.mark.parametrize(
    ("rows", "channels", "reason"),
    [
        (1027, 2, "incompatible channel layout"),
        (1026, 3, "exceeds its declared row count"),
        (1028, 3, "incomplete row count"),
    ],
)
def test_decoded_array_writer_checks_committed_layout(
    tmp_path: Path, rows: int, channels: int, reason: str
) -> None:
    """The NPY export sink refuses original decoded samples with a mismatched array layout."""
    _, waveform, _ = acquisition(None)
    encoder = WaveformCodec(mode="lossless", backend="python")
    packet = encoder.compress(waveform)[0]
    restored = WaveformCodec.decompress(packet, backend="python").waveform
    assert restored is not None
    field = OutputField("waveform", rows, channels, "<i2")
    with pytest.raises(ValueError, match=reason):
        write_decoded_samples(
            tmp_path / "unpublished.npy", (field,), ({"waveform": restored},), archive=False
        )


@pytest.mark.parametrize("archive", [False, True])
def test_export_strided_and_empty_frames(tmp_path: Path, archive: bool) -> None:
    """Preserve byte order and row order through empty, strided and partial windows."""
    path = tmp_path / ("samples.npz" if archive else "samples.npy")
    data = np.arange(30, dtype=">i4").reshape(5, 6)[:, ::-2]
    fields = (OutputField("events", 5, 3, "<i2"),)

    def frames() -> Iterator[dict[str, Samples]]:
        """Check that no separate array file is needed for a single field."""
        yield {"events": data[:0]}
        yield {"events": data[:4]}
        assert list(tmp_path.iterdir()) == [path]
        yield {"events": data[4:]}

    write_decoded_samples(path, fields, frames(), archive=archive)
    if archive:
        with np.load(path, allow_pickle=False) as saved:
            assert saved.files == ["events"]
            actual = saved["events"]
    else:
        actual = np.load(path, allow_pickle=False)
    assert actual.dtype.str == "<i2"
    np.testing.assert_array_equal(actual, data)


def test_archive_discards_late_failure_and_preserves_existing_file(tmp_path: Path) -> None:
    """Never publish a partial archive or remove an existing destination."""
    path = tmp_path / "events.npz"
    fields = (OutputField("events", 2, 1, "|u1"), OutputField("power", 1, 1, "<i4"))
    frame: dict[str, Samples] = {
        "events": np.ones((2, 1), dtype=np.uint8),
        "power": np.empty((0, 1), dtype=np.int32),
    }
    with pytest.raises(ValueError, match="power has an incomplete row count"):
        write_decoded_samples(path, fields, [frame], archive=True)
    assert not list(tmp_path.iterdir())
    path.write_bytes(b"original")
    with pytest.raises(FileExistsError):
        write_decoded_samples(path, fields, [frame], archive=True)
    assert path.read_bytes() == b"original"


def test_archive_preserves_destination_after_final_checksum_failure(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Preserve an existing NPZ on late failure and publish a valid retry."""
    source = tmp_path / "input.npy"
    packet = tmp_path / "input.sc-codec"
    output = tmp_path / "output.npz"
    raster = np.eye(13, dtype=np.int8)
    np.save(source, raster)
    assert (
        main(["codec", "encode", str(source), str(packet), "--codec", "aer", "--frame-rows", "4"])
        == 0
    )
    original = packet.read_bytes()
    np.savez(output, prior=raster[:2])
    prior = output.read_bytes()
    packet.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    command = ["codec", "decode", str(packet), str(output), "--force"]
    assert main(command) == 1
    assert "checksum mismatch" in json.loads(capsys.readouterr().err)["error"]
    assert output.read_bytes() == prior
    assert set(tmp_path.iterdir()) == {source, packet, output}
    packet.write_bytes(original)
    assert main(command) == 0
    with np.load(output, allow_pickle=False) as saved:
        assert saved.files == ["raster"]
        np.testing.assert_array_equal(saved["raster"], raster)


@pytest.mark.parametrize(("channels", "extra"), [(1, 1), (2, 1), (2, 2), (2, 3)])
def test_partial_pcm_frame(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], channels: int, extra: int
) -> None:
    """Reject fractional frames, excluding padding and other RIFF chunks."""
    source, packet = tmp_path / "pairs.wav", tmp_path / "recording"
    command = [
        "codec",
        "encode",
        str(source),
        str(packet),
        "--codec",
        "lossless_stream",
        "--backend",
        "python",
        "--frame-rows",
        "2",
    ]
    with wave.open(str(source), "wb") as writer:
        writer.setparams((channels, 2, 8000, 4, "NONE", "uncompressed"))
        writer.writeframes(bytes(16))
    original = source.read_bytes()
    ancillary = b"JUNK" + (3).to_bytes(4, "little") + b"abc\x00"

    def write_audio(size: int, available: int) -> None:
        """Place an odd padded metadata chunk before the audio and a second one after."""
        body = original[8:36] + ancillary + b"data" + size.to_bytes(4, "little") + bytes(available)
        if available == size:
            body += bytes(size % 2) + ancillary
        source.write_bytes(b"RIFF" + len(body).to_bytes(4, "little") + body)

    write_audio(16, 16)
    assert main(command) == 0
    capsys.readouterr()
    previous = packet.read_bytes()
    for available in (16 + extra, 16):
        write_audio(16 + extra, available)
        assert main([*command, "--force"]) == 1
        message = json.loads(capsys.readouterr().err)["error"]
        assert (
            f"{16 + extra} data bytes" in message and f"{channels * 2} bytes per frame" in message
        )
        assert packet.read_bytes() == previous


@pytest.mark.parametrize("tail", ["byte", "array", "short", "raw"])
def test_incomplete_pcm_numeric_input(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], tail: str
) -> None:
    """Treat an NPY input as exactly one array, without silent tail loss."""
    source, packet = tmp_path / "samples.npy", tmp_path / "packet"
    np.save(source, np.arange(8, dtype="<i2").reshape(4, 2))
    data = source.read_bytes()
    if tail == "raw":
        source = tmp_path / "samples.raw"
    source.write_bytes(
        {"byte": data + b"x", "array": data * 2, "short": data[:-1], "raw": bytes(17)}[tail]
    )
    assert (
        main(
            [
                "codec",
                "encode",
                str(source),
                str(packet),
                "--codec",
                "lossless_stream",
                "--backend",
                "python",
            ]
        )
        == 1
    )
    message = json.loads(capsys.readouterr().err)["error"]
    if tail in ("byte", "array"):
        assert "trailing bytes" in message
        assert (
            main(
                [
                    "codec",
                    "benchmark",
                    str(source),
                    "--codec",
                    "lossless_stream",
                    "--backend",
                    "python",
                ]
            )
            == 1
        )
        assert json.loads(capsys.readouterr().err)["error"] == message
    assert not packet.exists()


@pytest.mark.parametrize("outer", [False, True])
def test_pcm_inspection_requires_available_frames(tmp_path: Path, outer: bool) -> None:
    """Refuse dimensions that extend beyond the physical file or its RIFF container."""
    source = tmp_path / "stereo.wav"
    with wave.open(str(source), "wb") as writer:
        writer.setparams((2, 2, 24000, 4, "NONE", "uncompressed"))
        writer.writeframes(bytes(16))
    wav = source.read_bytes()
    if outer:
        source.write_bytes(wav[:4] + (len(wav) - 12).to_bytes(4, "little") + wav[8:])
    else:
        source.write_bytes(wav[:-3])
    options = RecordingOptions(codec="lossless_stream", variant="lossless")
    available = 12 if outer else 13
    reason = f"{available} data bytes available, 16 declared, 4 bytes per frame"
    with (
        pytest.raises(ValueError, match=reason),
        open_recording_source(source, options),
    ):
        pass


def test_pcm_shrink_after_inspection(tmp_path: Path) -> None:
    """Keep detecting a recording that shrinks after its geometry was accepted."""
    source = tmp_path / "changing.wav"
    with wave.open(str(source), "wb") as writer:
        writer.setparams((2, 2, 24000, 65536, "NONE", "uncompressed"))
        writer.writeframes(bytes(65536 * 4))
    options = RecordingOptions(codec="lossless_stream", variant="lossless")
    with open_recording_source(source, options) as samples:
        assert samples.rows == 65536
        with source.open("r+b") as stream:
            stream.truncate(source.stat().st_size - 1)
        with pytest.raises(ValueError, match="truncated PCM16 recording"):
            list(samples.windows([32768, 32768]))


@pytest.mark.parametrize("header", ["channel,sample", "sample,channel".ljust(64) + "0,0"])
def test_csv_header_before_inspection(tmp_path: Path, header: str) -> None:
    """Refuse invalid headers before Studio can report the caller's dimensions."""
    source = tmp_path / "events.csv"
    source.write_text(header + "\n1,1\n", encoding="utf-8")
    options = RecordingOptions(codec="aer", rows=20, channels=3)
    with (
        pytest.raises(ValueError, match="sample,channel header"),
        open_recording_source(source, options),
    ):
        pass
