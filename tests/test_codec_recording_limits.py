# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Recording byte limits

"""Check recording limits against real encoded files and exported arrays."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from examples.codec_batch import main as convert_batch
from sc_neurocore.cli import main
from sc_neurocore.cli.codec.file import iter_codec_packets, read_codec_header
from sc_neurocore.cli.codec.recording import RecordingOptions, decode_recording, encode_recording
from sc_neurocore.cli.codec.routes import make_file_decoder
from sc_neurocore.spike_codec import list_codec_descriptors, probe_codec
from sc_neurocore.spike_codec.recording_refusals import RecordingRefusal
from tools.installed_codec_cases import acquisition

_VARIANTS = tuple(
    (description.name, variant.name, description.input_kind)
    for description in list_codec_descriptors()
    for variant in description.variants
)


@pytest.mark.parametrize(("codec", "variant", "input_kind"), _VARIANTS)
def test_each_decoded_limit_counts_all_exported_arrays(
    tmp_path: Path, codec: str, variant: str, input_kind: str
) -> None:
    """Measure the arrays in an unbounded export and retry at that exact size.

    Parameters
    ----------
    tmp_path : Path
        Storage for a complete recording and the export that must survive refusal.
    codec : str
        Catalogue family used for this recording.
    variant : str
        Coding mode selected within the family.
    input_kind : str
        Acquisition type accepted by the encoder.
    """
    raster, waveform, rate = acquisition(None)
    source, packet = tmp_path / "source.npy", tmp_path / "signal.sc-codec"
    archive, selected = tmp_path / "all.npz", tmp_path / "selected.npy"
    np.save(source, raster if input_kind == "binary_raster" else waveform, allow_pickle=False)
    options = RecordingOptions(codec, variant, frame_rows=257, sample_rate_hz=rate)
    encode_recording(source, packet, options, backend="python")
    decode_recording(packet, archive, backend="python")
    with np.load(archive, allow_pickle=False) as arrays:
        fields = {name: arrays[name] for name in arrays.files}
    total = sum(array.nbytes for array in fields.values())
    name = min(fields, key=lambda key: fields[key].nbytes)
    np.save(selected, np.array([9, 7], dtype=np.int16), allow_pickle=False)
    previous = selected.read_bytes()
    before = set(tmp_path.iterdir())
    availability = probe_codec(codec, variant)
    backends = availability.backend_choices + availability.decoder_only_backends
    assert "python" in backends
    preferred = "rust" if "rust" in backends else "python"
    for backend in backends:
        calls: list[int] = []
        with pytest.raises(RecordingRefusal) as caught:
            decode_recording(
                packet,
                selected,
                backend=backend,
                field_name=name,
                overwrite=True,
                progress=lambda done, _rows: calls.append(done),
                preview=lambda start, _fields: calls.append(start),
                max_decoded_bytes=total - 1,
            )
        assert caught.value.reason == "decoded_limit"
        assert f"needs {total} bytes" in str(caught.value)
        assert calls == []
        assert selected.read_bytes() == previous
        assert set(tmp_path.iterdir()) == before
        verified = decode_recording(packet, backend=backend, max_decoded_bytes=total)
        assert {field.name for field in verified.fields} == fields.keys()
        result = decode_recording(
            packet,
            selected,
            backend=backend,
            field_name=name,
            overwrite=True,
            max_decoded_bytes=total,
        )
        assert verified.backend == result.backend == (preferred if backend == "auto" else backend)
        assert [field.name for field in result.fields] == [name]
        np.testing.assert_array_equal(np.load(selected, allow_pickle=False), fields[name])
        previous = selected.read_bytes()


@pytest.mark.parametrize(
    ("rows", "total"), [(16, 0), (17, 6), (50, 12), (51, 26), (241, 116), (255, 130)]
)
def test_event_limit_counts_bins_across_packet_boundaries(
    tmp_path: Path, rows: int, total: int
) -> None:
    """Count complete bins and power periods once across nonaligned frames.

    Parameters
    ----------
    tmp_path : Path
        Directory for a sample-timed recording and its band power export.
    rows : int
        Input length before, at or beyond a bin or power boundary.
    total : int
        Bytes from two channels at three bytes per bin and four per power period.
    """
    source, packet, export = (
        tmp_path / "input.npy",
        tmp_path / "events.sc-codec",
        tmp_path / "p.npy",
    )
    np.save(source, np.arange(rows * 2, dtype=np.int16).reshape(rows, 2), allow_pickle=False)
    options = RecordingOptions(
        "spike_events",
        "sample",
        frame_rows=13,
        sample_rate_hz=20000,
        codec_options={"bin_samples": 17, "power_bins": 3},
    )
    encode_recording(source, packet, options, backend="python")
    if total:
        with pytest.raises(RecordingRefusal) as over:
            decode_recording(packet, export, field_name="power", max_decoded_bytes=total - 1)
        assert over.value.reason == "decoded_limit"
        assert not export.exists()
    decode_recording(packet, export, field_name="power", max_decoded_bytes=max(total, 1))
    power = np.load(export, allow_pickle=False)
    assert power.shape == (rows // 51, 2)
    assert power.nbytes == (rows // 51) * 8


def test_packet_reader_uses_the_layout_it_checked(tmp_path: Path) -> None:
    """Compare the advertised layout with the arrays decoded from real packets.

    Parameters
    ----------
    tmp_path : Path
        Directory for a two-channel recording with a partial last packet.
    """
    source, packet = tmp_path / "input.npy", tmp_path / "recording.sc-codec"
    np.save(source, np.arange(2000, dtype=np.int16).reshape(1000, 2), allow_pickle=False)
    options = RecordingOptions("waveform", "full", frame_rows=257, sample_rate_hz=19531)
    encode_recording(source, packet, options, backend="python")
    with packet.open("rb") as stream:
        header, prefix = read_codec_header(stream)
        with pytest.raises(RecordingRefusal) as refused:
            make_file_decoder(header, "python", max_decoded_bytes=9999)
        assert refused.value.reason == "decoded_limit"
        decoder = make_file_decoder(header, "python", max_decoded_bytes=10000)
        frames = [
            decoder.decode(data, rows) for rows, data in iter_codec_packets(stream, header, prefix)
        ]
    assert {field.name for field in decoder.fields} == {"waveform", "spikes"}
    for field in decoder.fields:
        assert (field.rows, field.channels) == (1000, 2)
        for frame, count in zip(frames, (257, 257, 257, 229), strict=True):
            values = frame[field.name]
            assert values.shape == (count, field.channels)
            assert values.dtype.str == field.dtype
    assert sum(array.nbytes for frame in frames for array in frame.values()) == 10000


@pytest.mark.parametrize("limit", [0, -1, True, 1.5, "64"])
def test_verification_requires_a_positive_integer(tmp_path: Path, limit: Any) -> None:
    """Reject ambiguous or nonpositive limits even when no export is requested.

    Parameters
    ----------
    tmp_path : Path
        Directory containing a valid packet file.
    limit : Any
        Invalid Python argument for the byte ceiling.
    """
    source, packet = tmp_path / "input.npy", tmp_path / "recording.sc-codec"
    np.save(source, np.ones((1, 1), dtype=np.int8), allow_pickle=False)
    encode_recording(source, packet, RecordingOptions("aer"), backend="python")
    with pytest.raises(ValueError, match="decoded recording limit must be a positive integer"):
        decode_recording(packet, max_decoded_bytes=limit)


def test_header_limit_precedes_backend_and_frame_checks(tmp_path: Path) -> None:
    """Reject a large layout at the header while still verifying every admitted file.

    Parameters
    ----------
    tmp_path : Path
        Directory for the recording truncated immediately after its header.
    """
    source, packet = tmp_path / "input.npy", tmp_path / "recording.sc-codec"
    np.save(source, np.ones((17, 3), dtype=np.int8), allow_pickle=False)
    encode_recording(source, packet, RecordingOptions("aer"), backend="python")
    with packet.open("rb") as stream:
        _, prefix = read_codec_header(stream)
    packet.write_bytes(prefix)
    with pytest.raises(RecordingRefusal) as over:
        decode_recording(packet, max_decoded_bytes=50, backend="unknown")
    assert over.value.reason == "decoded_limit"
    with pytest.raises(RecordingRefusal) as damaged:
        decode_recording(packet, max_decoded_bytes=51, backend="python")
    assert damaged.value.reason == "codec_file_truncated"


def test_console_limits_preserve_outputs_and_continue_verification(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Limit complete files and logical arrays independently through the parser.

    Parameters
    ----------
    tmp_path : Path
        Source arrays and retained destinations for replacement attempts.
    capsys : pytest.CaptureFixture[str]
        Ordered verification receipts and single-file diagnostics.
    """
    source, larger = tmp_path / "input.npy", tmp_path / "large.sc-codec"
    smaller, export = tmp_path / "small.sc-codec", tmp_path / "export.npy"
    raster = np.zeros((512, 8), dtype=np.int8)
    raster[0, 2] = raster[-1, -1] = 1
    np.save(source, raster, allow_pickle=False)
    encode = ["codec", "encode", str(source), str(larger), "--codec", "aer", "--backend", "python"]
    assert main(encode) == 0
    size = json.loads(capsys.readouterr().out)["bytes"]
    assert size == larger.stat().st_size < raster.nbytes
    np.save(source, raster[:8], allow_pickle=False)
    encode_recording(source, smaller, RecordingOptions("aer"), backend="python")
    earlier = smaller.read_bytes()
    larger.write_bytes(earlier)
    np.save(source, raster, allow_pickle=False)
    limited = [*encode, "--force", "--max-output-bytes"]
    assert main([*limited, str(size - 1)]) == 1
    assert "encoded recording exceeds" in json.loads(capsys.readouterr().err)["error"]
    assert larger.read_bytes() == earlier
    assert main([*limited, str(size)]) == 0
    assert json.loads(capsys.readouterr().out)["bytes"] == size
    assert main(["codec", "verify", str(larger), "--max-decoded-bytes", "64"]) == 1
    assert "4096 bytes" in json.loads(capsys.readouterr().err)["error"]
    np.save(export, raster[:8], allow_pickle=False)
    decode = ["codec", "decode", str(larger), str(export), "--force", "--max-decoded-bytes"]
    assert main([*decode, "4095"]) == 1
    assert "4096 bytes" in json.loads(capsys.readouterr().err)["error"]
    np.testing.assert_array_equal(np.load(export, allow_pickle=False), raster[:8])
    assert main([*decode, "4096"]) == 0
    assert json.loads(capsys.readouterr().out)["verified"]
    np.testing.assert_array_equal(np.load(export, allow_pickle=False), raster)

    files = [str(smaller), str(larger), str(smaller)]
    assert main(["codec", "verify-many", *files, "--max-decoded-bytes", "64"]) == 1
    results = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [row["input"] for row in results] == files
    assert [row["verified"] for row in results] == [True, False, True]
    assert "4096 bytes" in results[1]["error"]


def test_conversion_example_applies_each_limit_per_input(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Retain a smaller conversion after a refusal in each direction.

    Parameters
    ----------
    tmp_path : Path
        Distinct paths for calibration files and batch outputs.
    capsys : pytest.CaptureFixture[str]
        One receipt for each conversion in input order.
    """
    output = tmp_path / "output"
    output.mkdir()
    options = RecordingOptions("isi", "lossless")
    small, large = tmp_path / "s.npy", tmp_path / "l.npy"
    first, second = tmp_path / "large.sc-codec", tmp_path / "small.sc-codec"
    values = np.ones((256, 2), dtype=np.int8)
    np.save(large, values, allow_pickle=False)
    np.save(small, values[:5], allow_pickle=False)
    bigger = encode_recording(large, first, options, backend="python")
    smaller = encode_recording(small, second, options, backend="python")
    assert bigger.size_bytes > smaller.size_bytes
    shared = ["--output-dir", str(output), "--backend", "python"]
    encode = ["encode", *shared, "--codec", "isi", "--variant", "lossless", "--max-output-bytes"]
    assert convert_batch([*encode, str(smaller.size_bytes), str(large), str(small)]) == 1
    writes = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [row["ok"] for row in writes] == [False, True]
    assert (output / "s.npy.sc-codec").read_bytes() == second.read_bytes()
    assert not (output / "l.npy.sc-codec").exists()
    decode = ["decode", *shared, "--max-decoded-bytes", "10", str(first), str(second)]
    assert convert_batch(decode) == 1
    reads = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [row["ok"] for row in reads] == [False, True]
    assert not (output / "large.sc-codec.npz").exists()
    with np.load(output / "small.sc-codec.npz", allow_pickle=False) as arrays:
        np.testing.assert_array_equal(arrays["raster"], values[:5])
