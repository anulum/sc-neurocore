# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Indexed auditory recording conversion

"""Verify SHD conversion against actual HDF5 rows and reopened codec files."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import runpy
import sys

import h5py
import numpy as np
import pytest

from examples.shd_codec_recording import (
    MAX_REPORT_BYTES,
    _nesting_exceeds,
    convert,
    rasterize,
    verify_report,
)
from sc_neurocore.cli.codec.recording import decode_recording

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/shd_codec_recording.py"


@pytest.fixture
def source(tmp_path: Path) -> Path:
    """Write a silent row and a row spanning two frames with a collision in the first bin."""
    path = tmp_path / "digits.h5"
    with h5py.File(path, "w") as file:
        for key, values in (
            ("times", [0.127, 0.0, 0.00075, 0.001]),
            ("units", [699, 3, 3, 3]),
        ):
            records = file.create_dataset(f"spikes/{key}", (2,), dtype=h5py.vlen_dtype(np.float64))
            records[0] = np.array([], dtype=np.float64)
            records[1] = np.array(values, dtype=np.float64)
        file["labels"] = np.array([17, 4], dtype=np.uint8)
    return path


def test_command_reports_projection_and_publishes_a_reusable_file(
    source: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep the full declared window and distinguish timing loss from coalesced events."""
    output = source.with_suffix(".sc-codec")
    monkeypatch.setattr(
        sys, "argv", [str(EXAMPLE), str(source), str(output), "--index", "1", "--rows", "130"]
    )
    runpy.run_path(str(EXAMPLE), run_name="__main__")
    report = json.loads(capsys.readouterr().out)
    saved_report = source.with_suffix(".json")
    saved_report.write_text(json.dumps(report), encoding="utf-8")
    assert verify_report(source, 1, 130, output, saved_report, decoder="python")["report"] == report
    restored = source.with_suffix(".npy")
    decoded = decode_recording(output, restored, backend="python", field_name="raster")
    assert decoded.header.sample_rate_hz == 1000
    assert list(decoded.header.frame_sizes()) == [127, 3]
    expected = np.zeros((130, 700), dtype=np.int8)
    expected[[0, 1, 127], [3, 3, 699]] = 1
    np.testing.assert_array_equal(np.load(restored, allow_pickle=False), expected)
    assert report == {
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "index": 1,
        "label": 4,
        "rows": 130,
        "channels": 700,
        "sample_rate_hz": 1000,
        "source_events": 4,
        "occupied_cells": 3,
        "merged_events": 1,
        "off_grid_events": 1,
        "codec": "aer/lossless",
        "encoder": "python",
        "decoder": "python",
        "file_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "raster_sha256": hashlib.sha256(expected.tobytes()).hexdigest(),
    }
    original = output.read_bytes()
    with pytest.raises(SystemExit) as failure:
        runpy.run_path(str(EXAMPLE), run_name="__main__")
    assert failure.value.code == 2
    assert output.read_bytes() == original
    assert not capsys.readouterr().out


def test_silent_recording_keeps_label_and_shape(source: Path) -> None:
    """Reopen the selected empty row as a nonempty interval of silence."""
    output = source.with_suffix(".sc-codec")
    report = convert(
        source, 0, 9, output, codec="streaming/lossless", encoder="python", decoder="python"
    )
    assert report["label"] == 17
    assert report["source_events"] == report["occupied_cells"] == report["merged_events"] == 0
    assert report["off_grid_events"] == 0
    saved_report = source.with_suffix(".json")
    saved_report.write_text(json.dumps(report), encoding="utf-8")
    assert verify_report(source, 0, 9, output, saved_report, decoder="python")["report"] == report
    restored = source.with_suffix(".npy")
    decode_recording(output, restored, backend="python", field_name="raster")
    np.testing.assert_array_equal(
        np.load(restored, allow_pickle=False), np.zeros((9, 700), dtype=np.int8)
    )


@pytest.mark.parametrize(
    ("field", "value", "rows", "message"),
    [
        ("times", 0.0, 0, "rows must"),
        ("times", 0.0, 65536, "rows must"),
        ("times", 0.127, 127, "time window"),
        ("times", -0.0001, 130, "time window"),
        ("times", np.nan, 130, "time window"),
        ("units", 0.5, 130, "unit IDs"),
        ("units", np.inf, 130, "unit IDs"),
        ("units", -1, 130, "unit IDs"),
        ("units", 700, 130, "unit IDs"),
    ],
)
def test_invalid_coordinate_or_extent_publishes_nothing(
    source: Path, field: str, value: float, rows: int, message: str
) -> None:
    """Reject out-of-window events and invalid channel IDs before integer conversion."""
    with h5py.File(source, "a") as file:
        records = file[f"spikes/{field}"]
        values = records[1]
        values[0] = value
        records[1] = values
    output = source.with_suffix(".sc-codec")
    with pytest.raises(ValueError, match=message):
        convert(source, 1, rows, output, codec="aer/lossless", encoder="python", decoder="python")
    assert list(source.parent.iterdir()) == [source]


@pytest.fixture
def saved(source: Path) -> tuple[Path, Path]:
    """Save a real conversion report and the two-frame file it describes."""
    packet = source.with_suffix(".sc-codec")
    report = source.with_suffix(".json")
    fields = convert(
        source, 1, 130, packet, codec="streaming/lossless", encoder="python", decoder="python"
    )
    report.write_text(json.dumps(fields), encoding="utf-8")
    return packet, report


def test_replay_command_is_read_only(
    source: Path,
    saved: tuple[Path, Path],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replay both frames and reject accidental conversion flags without rewriting files."""
    packet, report = saved
    before = {p: p.read_bytes() for p in source.parent.iterdir()}
    args = [
        str(EXAMPLE),
        str(source),
        str(packet),
        "--index",
        "1",
        "--rows",
        "130",
        "--verify-report",
        str(report),
    ]
    monkeypatch.setattr(sys, "argv", args)
    runpy.run_path(str(EXAMPLE), run_name="__main__")
    assert json.loads(capsys.readouterr().out) == {
        "verified": True,
        "replay_decoder": "python",
        "report": json.loads(before[report]),
    }
    for option in (["--codec", "aer/lossless"], ["--encoder", "python"]):
        monkeypatch.setattr(sys, "argv", args + option)
        with pytest.raises(SystemExit) as failure:
            runpy.run_path(str(EXAMPLE), run_name="__main__")
        assert failure.value.code == 2
        assert "conversion options" in capsys.readouterr().err
    assert {p: p.read_bytes() for p in source.parent.iterdir()} == before


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("index", True, "index"),
        ("label", 7, "label"),
        ("merged_events", 0, "merged_events"),
        ("source_sha256", "0" * 64, "source_sha256"),
        ("file_sha256", "0" * 64, "file_sha256"),
        ("raster_sha256", "0" * 64, "raster_sha256"),
        ("rows", 130.0, "rows"),
        ("codec", "aer/lossless", "header"),
        ("codec", "isi/lossy", "lossless"),
        ("encoder", "auto", "encoder"),
        ("decoder", None, "decoder"),
        ("extra", 0, "fields"),
    ],
)
def test_report_disagreement(
    source: Path, saved: tuple[Path, Path], field: str, value: object, message: str
) -> None:
    """Reject unsupported declarations and mismatched metadata, including numeric aliases."""
    packet, report = saved
    fields = json.loads(report.read_bytes())
    fields[field] = value
    report.write_text(json.dumps(fields), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        verify_report(source, 1, 130, packet, report, decoder="python")


@pytest.mark.parametrize("payload", ['{"label": 4, "label": 4}', "[]", "{}"])
def test_malformed_report(source: Path, saved: tuple[Path, Path], payload: str) -> None:
    """Require a single unambiguous conversion record."""
    packet, report = saved
    report.write_text(payload, encoding="utf-8")
    with pytest.raises(ValueError, match="report|encoder"):
        verify_report(source, 1, 130, packet, report, decoder="python")


def test_substituted_second_frame(source: Path, saved: tuple[Path, Path]) -> None:
    """A valid packet and an updated file hash cannot hide a changed late event."""
    _, report = saved
    other = source.with_name("alternate.h5")
    other.write_bytes(source.read_bytes())
    with h5py.File(other, "r+") as split:
        split["spikes/units"][1] = np.array([698, 3, 3, 3], dtype=np.float64)
    replacement = other.with_suffix(".sc-codec")
    actual = convert(
        other, 1, 130, replacement, codec="streaming/lossless", encoder="python", decoder="python"
    )
    fields = json.loads(report.read_bytes())
    fields["file_sha256"] = actual["file_sha256"]
    report.write_text(json.dumps(fields), encoding="utf-8")
    with pytest.raises(ValueError, match="frame at row 127"):
        verify_report(source, 1, 130, replacement, report, decoder="python")


def test_source_label_change_with_unchanged_raster(source: Path, saved: tuple[Path, Path]) -> None:
    """Bind even unprojected metadata to the original split."""
    packet, report = saved
    with h5py.File(source, "r+") as split:
        split["labels"][0] = 5
    with pytest.raises(ValueError, match="source_sha256"):
        verify_report(source, 1, 130, packet, report, decoder="python")


@pytest.mark.parametrize(("index", "rows", "field"), [(0, 130, "index"), (1, 129, "rows")])
def test_stale_selection_precedes_data_reads(
    saved: tuple[Path, Path], index: int, rows: int, field: str
) -> None:
    """Diagnose the wrong sample or interval even when neither data file is mounted."""
    packet, report = saved
    with pytest.raises(ValueError, match=f"SHD report mismatch for {field}"):
        verify_report(
            packet.with_suffix(".missing"),
            index,
            rows,
            packet.with_suffix(".offline"),
            report,
            decoder="python",
        )


def test_report_byte_limit_and_recovery(source: Path, saved: tuple[Path, Path]) -> None:
    """Accept the byte limit, refuse one extra byte and replay the unmodified recording."""
    packet, report = saved
    original = report.read_bytes()
    before = packet.read_bytes()
    padded = original.ljust(MAX_REPORT_BYTES, b" ")
    report.write_bytes(padded)
    expected = verify_report(source, 1, 130, packet, report, decoder="python")
    assert expected["verified"] is True
    report.write_bytes(padded + b" ")
    with pytest.raises(ValueError, match="SHD report exceeds"):
        verify_report(source, 1, 130, packet, report, decoder="python")
    assert packet.read_bytes() == before
    assert report.read_bytes() == padded + b" "
    report.write_bytes(original)
    assert verify_report(source, 1, 130, packet, report, decoder="python") == expected


def test_excessive_report_nesting(saved: tuple[Path, Path]) -> None:
    """Refuse a deeply nested report by the reader's own bound, on every Python version."""
    packet, report = saved
    report.write_bytes(b"[" * 16000 + b"]" * 16000)
    with pytest.raises(ValueError, match="SHD report nesting"):
        verify_report(packet.with_suffix(".missing"), 1, 130, packet, report, decoder="python")


@pytest.mark.parametrize(
    ("updates", "reason"),
    [
        ({"source_sha256": None}, "source_sha256"),
        ({"raster_sha256": "a" * 63}, "raster_sha256"),
        ({"file_sha256": "F" * 64}, "file_sha256"),
        ({"label": False}, "label"),
        ({"label": 2**63}, "label"),
        ({"index": -1}, "index"),
        ({"rows": 65536}, "rows"),
        ({"source_events": 2**21 + 1, "merged_events": 2**21 - 2}, "source_events"),
        ({"source_events": 4.0}, "source_events"),
        ({"occupied_cells": True}, "occupied_cells"),
        ({"merged_events": -1}, "merged_events"),
        ({"off_grid_events": 5}, "off_grid_events"),
        ({"occupied_cells": 0, "merged_events": 4}, "occupied_cells"),
        ({"occupied_cells": 91001, "source_events": 91002}, "occupied_cells"),
        ({"merged_events": 2}, "merged_events"),
        ({"extra": 1}, "fields"),
    ],
)
def test_offline_report_consistency(
    saved: tuple[Path, Path], updates: dict[str, object], reason: str
) -> None:
    """Reject impossible results even when both the HDF5 split and recording are offline."""
    packet, report = saved
    fields = json.loads(report.read_bytes())
    fields.update(updates)
    report.write_text(json.dumps(fields), encoding="utf-8")
    with pytest.raises(ValueError, match=reason):
        verify_report(
            packet.with_suffix(".missing"),
            fields["index"],
            fields["rows"],
            packet.with_suffix(".offline"),
            report,
            decoder="python",
        )


@pytest.mark.parametrize(
    ("text", "limit", "exceeds"),
    [
        ('{"a": [[1], {"b": []}]}', 4, False),
        ('{"a": [[1], {"b": []}]}', 3, True),
        ('{"note": "[[[[\\"[[[{{{"}', 1, False),
        ("[]" * 64, 1, False),
        ("]" * 8 + "[" * 3, 2, False),
        ('"' + r"\"" * 20_000, 1, False),
        ('"' + r"\"" * 20_000 + '"[[', 1, True),
    ],
    ids=[
        "within",
        "beyond",
        "brackets-in-a-string",
        "siblings",
        "unbalanced",
        "unterminated-escaped-quotes",
        "closed-escaped-quotes-then-nesting",
    ],
)
def test_report_nesting_is_counted_outside_strings(text: str, limit: int, exceeds: bool) -> None:
    """The nesting bound counts open brackets only, whatever the interpreter's recursion depth.

    Parameters
    ----------
    text : str
        JSON text, or a malformed text the parser refuses afterwards.
    limit : int
        Deepest nesting accepted.
    exceeds : bool
        Whether the text nests deeper than the limit.
    """
    assert _nesting_exceeds(text, limit) is exceeds


@pytest.mark.parametrize("column", [0, 3])
def test_missing_shd_coordinate_requires_recovery(column: int) -> None:
    """Only observed unit IDs and timestamps may create a raster cell."""
    values = np.array([[0.0, 0.0, 0.0, 0.0], [699.0, 0.0, 0.0, 1.75]])
    events = np.ma.array(values, mask=np.zeros_like(values, dtype=bool))
    events[1, column] = np.ma.masked
    with pytest.raises(ValueError, match="masked"):
        rasterize(events, 2)
    events.mask = False
    raster, shifted = rasterize(events, 2)
    assert shifted == 1
    assert np.argwhere(raster).tolist() == [[0, 0], [1, 699]]


@pytest.mark.parametrize("shape", [(4,), (1, 3), (1, 5), (1, 4, 1)])
def test_shd_coordinates_require_an_event_matrix(shape: tuple[int, ...]) -> None:
    """Never infer the coordinate columns of a different event layout."""
    with pytest.raises(ValueError, match="four columns"):
        rasterize(np.zeros(shape, dtype=np.float64), 2)


def test_exact_shd_selection_before_publication(source: Path) -> None:
    """A truth value must not silently select the first millisecond of silence."""
    packet = source.with_suffix(".sc-codec")
    with pytest.raises(ValueError, match="rows must"):
        convert(source, 0, True, packet, codec="aer/lossless", encoder="python", decoder="python")
    assert not packet.exists()
    report = convert(source, 0, 1, packet, codec="aer/lossless", encoder="python", decoder="python")
    saved = source.with_suffix(".json")
    saved.write_text(json.dumps(report), encoding="utf-8")
    for index, rows in ((False, 1), (0, True)):
        with pytest.raises(ValueError, match="invalid SHD report index or rows"):
            verify_report(source, index, rows, packet, saved, decoder="python")
    assert verify_report(source, 0, 1, packet, saved, decoder="python")["verified"] is True
