# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Verified camera occupancy recording checks

"""Exercise the camera example with genuine files and independent cell expectations."""

import hashlib
import json
from pathlib import Path
import runpy
import sys

import numpy as np
import pytest

from examples.dvs_codec_recording import (
    CROP_BLOCK_EVENTS,
    Window,
    _nesting_exceeds,
    check_frames,
    main,
    project,
)
from sc_neurocore.datasets.dvs_projection import open_dvs_projection
from sc_neurocore.datasets.dvs_projection_receipt import DvsProjectionLimits


def camera(root: Path, negative: int, *, repeats: int = 0) -> str:
    """Write two ordered Bridge batches with a collision across the boundary."""
    files = []
    for i, rows in enumerate(
        (
            [[1, 1, 1, 0.5], [1, 1, negative, 1], [1, 1, 1, 1]] + [[1, 1, 1, 1.25]] * repeats,
            [[1, 1, 1, 1.9], [3, 1, 1, 2], [1, 3, 1, 3], [2, 2, negative, 128], [1, 1, 1, 129]],
        )
    ):
        batch = root / f"batch-{i:06d}.npy"
        np.save(batch, np.array(rows, dtype="<f8"), allow_pickle=False)
        raw = batch.read_bytes()
        files.append(
            {
                "path": batch.name,
                "digest": "sha256:" + hashlib.sha256(raw).hexdigest(),
                "digest_basis": "raw_bytes",
                "media_type": "application/x-npy",
                "byte_length": str(len(raw)),
                "records": str(len(rows)),
            }
        )
    ref = {"digest": "sha256:" + "3" * 64, "digest_basis": "raw_bytes"}
    receipt = json.dumps(
        {
            "scope": "verified_npy_dvs_projection",
            "status": "projected",
            "columns": ["x", "y", "polarity", "milliseconds_from_origin"],
            "inventory_ref": ref,
            "source_ref": ref,
            "target_ref": ref,
            "conversion_ref": dict(ref, digest_basis="jcs_content"),
            "stream_id": 5,
            "width": 4,
            "height": 4,
            "origin_ticks": "-7",
            "clock_identity": "camera clock",
            "source_unit": "ticks",
            "milliseconds_per_tick": "1/1000",
            "polarity": "zero_one" if negative == 0 else "minus_plus",
            "source_records": str(8 + repeats),
            "projected_records": str(8 + repeats),
            "files": files,
        }
    ).encode()
    (root / "projection.json").write_bytes(receipt)
    return "sha256:" + hashlib.sha256(receipt).hexdigest()


@pytest.mark.parametrize("negative", [0, -1])
def test_camera_replay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    negative: int,
) -> None:
    """Retain edge pixels, both signs and exact half-open bounds across two frames."""
    pin = camera(tmp_path, negative)
    path = tmp_path / "video.sc-codec"
    args = [
        "camera",
        str(tmp_path),
        str(path),
        "--receipt-digest",
        pin,
        "--crop",
        "1",
        "1",
        "2",
        "2",
        "--ms",
        "1",
        "129",
    ]
    monkeypatch.setattr(sys, "argv", args)
    runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "examples" / "dvs_codec_recording.py"),
        run_name="__main__",
    )
    text = capsys.readouterr().out
    saved = tmp_path / "report.json"
    saved.write_text(text, encoding="utf8")
    report = json.loads(text)
    assert (
        report["selected_events"],
        report["off_grid_events"],
        report["merged_events"],
        report["occupied_cells"],
    ) == (4, 1, 1, 3)
    expected = np.zeros((128, 8), dtype=np.int8)
    expected[0, :2] = 1
    expected[127, 6] = 1
    assert report["raster_sha256"] == hashlib.sha256(expected.tobytes()).hexdigest()
    assert report["origin_ticks"] == "-7"
    assert check_frames(path, expected, "python") == report["file_sha256"]
    with pytest.raises(SystemExit, match="2"):
        main()
    args.extend(["--verify-report", str(saved)])
    main()
    assert capsys.readouterr().out == text
    saved.write_text(text.replace('"merged_events": 1', '"merged_events": 0'), encoding="utf8")
    with pytest.raises(SystemExit, match="2"):
        main()
    assert "saved camera report differs" in capsys.readouterr().err
    for ending in (b"", b"\r\n"):
        saved.write_bytes(text.rstrip("\n").encode() + ending)
        main()
        assert capsys.readouterr().out == text
    saved.write_bytes(text.encode() + b" ")
    with pytest.raises(SystemExit, match="2"):
        main()
    assert "saved camera report differs" in capsys.readouterr().err
    saved.write_bytes(text.encode())
    (tmp_path / "batch-000001.npy").write_bytes(b"damaged")
    with pytest.raises(SystemExit, match="2"):
        main()
    assert "batch-000001" in capsys.readouterr().err
    with pytest.raises(ValueError, match="header"):
        check_frames(path, expected[:-1], "python")
    expected[-1, 6] = 0
    with pytest.raises(ValueError, match="row 127"):
        check_frames(path, expected, "python")


def test_full_source_required(tmp_path: Path) -> None:
    """Refuse invalid regions and a damaged later batch even after a silent selection."""
    source = open_dvs_projection(
        tmp_path,
        expected_receipt_digest=camera(tmp_path, 0),
        limits=DvsProjectionLimits(1 << 20),
        scratch=tmp_path,
        backend="numpy",
    )
    with pytest.raises(ValueError, match="crop"):
        project(source, Window(3, 0, 2, 1, 0, 1))
    with pytest.raises(ValueError, match="time window"):
        project(source, Window(0, 0, 2, 1, 1, 65537))
    silent = Window(0, 0, 1, 1, 0, 1)
    raster, report = project(source, silent)
    assert raster.tolist() == [[0, 0]] and report["selected_events"] == 0
    (tmp_path / "batch-000001.npy").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="batch-000001"):
        project(source, silent)


def test_saved_selection_before_projection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Reject a stale selection without a mounted camera projection or recording."""
    report = tmp_path / "saved.json"
    pin = "sha256:" + "1" * 64
    args = [
        "camera",
        str(tmp_path / "offline"),
        str(tmp_path / "missing"),
        "--receipt-digest",
        pin,
        "--crop",
        "1",
        "1",
        "2",
        "2",
        "--ms",
        "1",
        "129",
        "--verify-report",
        str(report),
    ]
    monkeypatch.setattr(sys, "argv", args)
    fields = {"receipt_digest": pin, "crop_xywh": [1, 1, 2, 2], "interval_ms": [1, 129]}
    for change, reason in (
        ({"receipt_digest": "sha256:" + "2" * 64}, "projection receipt"),
        ({"crop_xywh": [0, 1, 2, 2]}, "crop_xywh"),
        ({"crop_xywh": [True, 1, 2, 2]}, "crop_xywh"),
        ({"interval_ms": [1, 130]}, "interval_ms"),
        ({"interval_ms": [1.0, 129]}, "interval_ms"),
    ):
        report.write_text(json.dumps({**fields, **change}), encoding="utf-8")
        with pytest.raises(SystemExit) as failure:
            main()
        assert failure.value.code == 2
        assert reason in capsys.readouterr().err
    duplicate = b'{"interval_ms":null,' + json.dumps(fields).encode()[1:]
    for raw, reason in (
        (duplicate, "duplicate field"),
        (b"[" * 16000 + b"]" * 16000, "nesting"),
        (b" " * ((4 << 20) + 1), "exceeds"),
    ):
        report.write_bytes(raw)
        with pytest.raises(SystemExit, match="2"):
            main()
        assert reason in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == [report]


def test_crop_across_blocks_and_batches(tmp_path: Path) -> None:
    """Keep half-open bounds, full dense identity and collisions across block edges."""
    repeats = 2 * CROP_BLOCK_EVENTS + 1
    source = open_dvs_projection(
        tmp_path,
        expected_receipt_digest=camera(tmp_path, -1, repeats=repeats),
        limits=DvsProjectionLimits(8 << 20),
        scratch=tmp_path,
        backend="numpy",
    )
    dense = hashlib.sha256()
    for path in sorted(tmp_path.glob("batch-*.npy")):
        dense.update(np.load(path, allow_pickle=False).astype("<f8").tobytes())
    for window, hits, fractional in (
        (Window(1, 1, 1, 1, 1, 2), repeats + 3, repeats + 1),
        (Window(1, 1, 1, 1, 0, 1), 1, 1),
        (Window(0, 0, 1, 1, 1, 2), 0, 0),
        (Window(1, 1, 1, 1, 130, 131), 0, 0),
    ):
        raster, report = project(source, window)
        expected = [[int(hits > 1), int(hits > 0)]]
        assert raster.tolist() == expected
        assert report["dense_digest"] == "sha256:" + dense.hexdigest()
        assert report["raster_sha256"] == hashlib.sha256(bytes(expected[0])).hexdigest()
        assert report["selected_events"] == hits
        assert report["off_grid_events"] == fractional
        assert report["merged_events"] == hits - sum(expected[0])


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


@pytest.mark.parametrize("negative", [0, -1])
def test_camera_tiles(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    negative: int,
) -> None:
    """Match every clipped tile and report to an independent call, including silent cells."""
    from zipfile import ZipFile

    pin = camera(tmp_path, negative, repeats=CROP_BLOCK_EVENTS + 1)
    dest = tmp_path / "all.zip"
    base = ["camera", str(tmp_path), str(dest), "--receipt-digest", pin, "--ms", "1", "129"]
    monkeypatch.setattr(sys, "argv", base + ["--tiles", "3", "3"])
    main()
    summary = json.loads(capsys.readouterr().out)
    assert summary["tiles"] == 4
    total = 0
    with ZipFile(dest) as bundle:
        assert len(bundle.namelist()) == 8
        for i, crop in enumerate(((0, 0, 3, 3), (3, 0, 1, 3), (0, 3, 3, 1), (3, 3, 1, 1))):
            name = f"tile-{i:03d}"
            target = tmp_path / (name + ".sc-codec")
            monkeypatch.setattr(
                sys, "argv", [*base[:2], str(target), *base[3:], "--crop", *map(str, crop)]
            )
            main()
            text = capsys.readouterr().out
            assert bundle.read(name + ".json") == text.encode()
            assert bundle.read(target.name) == target.read_bytes()
            report = json.loads(text)
            assert report["dense_digest"] == summary["dense_digest"]
            total += report["selected_events"]
    assert total == summary["selected_events"] == CROP_BLOCK_EVENTS + 7
    before = dest.read_bytes()
    monkeypatch.setattr(sys, "argv", base + ["--tiles", "4", "4"])
    with pytest.raises(SystemExit, match="2"):
        main()
    assert dest.read_bytes() == before


@pytest.mark.parametrize(
    "options",
    [
        ["--tiles", "0", "1", "--ms", "0", "1"],
        ["--tiles", "2", "2", "--ms", "0", "65536"],
        ["--tiles", "2", "2", "--ms", "0", "1", "--verify-report", "bad"],
    ],
)
def test_tile_refusals(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, options: list[str]) -> None:
    """Reject unusable dimensions or verification mode without publishing an archive."""
    pin = camera(tmp_path, 0)
    dest = tmp_path / "refused.zip"
    monkeypatch.setattr(
        sys, "argv", ["camera", str(tmp_path), str(dest), "--receipt-digest", pin, *options]
    )
    with pytest.raises(SystemExit, match="2"):
        main()
    assert not dest.exists()


def test_verify_all_tiles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify every byte including silent tiles, reports and ZIP metadata without extraction."""
    pin = camera(tmp_path, 0)
    dest = tmp_path / "tiles.zip"
    base = ["camera", str(tmp_path), str(dest), "--receipt-digest", pin, "--ms", "0", "130"]
    verify = base + ["--verify-tiles", "3", "3"]
    monkeypatch.setattr(sys, "argv", verify)
    with pytest.raises(SystemExit, match="2"):
        main()
    assert "existing file" in capsys.readouterr().err
    monkeypatch.setattr(sys, "argv", base + ["--tiles", "3", "3"])
    main()
    summary = json.loads(capsys.readouterr().out)
    before = dest.read_bytes()
    names = set(tmp_path.iterdir())
    monkeypatch.setattr(sys, "argv", verify)
    main()
    assert json.loads(capsys.readouterr().out) == dict(summary, verified=True)
    assert dest.read_bytes() == before
    changed = before.replace(b'"occupied_cells": ', b'"occupied_cellX": ', 1)
    assert changed != before
    for invalid in (changed, before[:-1], before + b"extra"):
        dest.write_bytes(invalid)
        with pytest.raises(SystemExit, match="2"):
            main()
        assert "archive differs" in capsys.readouterr().err
        assert dest.read_bytes() == invalid
        assert set(tmp_path.iterdir()) == names


@pytest.mark.parametrize("field", range(6))
def test_exact_camera_coordinates(field: int) -> None:
    """A boolean must not stand in for a crop coordinate, extent or tick."""
    fields = [0, 0, 1, 1, 0, 1]
    fields[field] = bool(fields[field])
    with pytest.raises(ValueError, match="integer"):
        Window(*fields)
