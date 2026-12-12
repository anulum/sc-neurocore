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

from examples.shd_codec_recording import convert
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
