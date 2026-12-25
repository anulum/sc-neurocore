# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Batch recording conversion

"""Check batch file conversion through ordered command invocations."""

from __future__ import annotations

import json
from pathlib import Path
import runpy
import sys
import wave
from typing import Any

import numpy as np
import pytest

from examples.codec_batch import main

SCRIPT = Path(__file__).resolve().parents[1] / "examples/codec_batch.py"


def receipts(capsys: pytest.CaptureFixture[str]) -> list[dict[str, Any]]:
    """Read every output line, including errors, in command order."""
    captured = capsys.readouterr()
    assert not captured.err
    return [json.loads(line) for line in captured.out.splitlines()]


def test_recovery(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Preserve good neighbors across input errors, corrupt tails and retries."""
    opts = ["--output-dir", str(tmp_path), "--backend", "python"]
    first, second, broken = [
        tmp_path / name for name in ("first sample.npy", "second.npy", "broken.npy")
    ]
    a = np.eye(9, dtype=np.int8)
    b = np.zeros((7, 3), dtype=np.int8)
    b[-1, -1] = 1
    np.save(first, a)
    np.save(second, b)
    broken.write_bytes(b"broken")
    enc = [
        "encode",
        *opts,
        "--codec",
        "isi",
        "--variant",
        "lossless",
        "--frame-rows",
        "4",
        "--option",
        "entropy=varint",
        "--option",
        "timing_precision=1",
    ]
    assert main([*enc, str(first), str(broken), str(second)]) == 1
    records = receipts(capsys)
    assert [(r["index"], r["ok"]) for r in records] == [(0, True), (1, False), (2, True)]
    left, missing, right = [Path(r["output"]) for r in records]
    assert not missing.exists()
    assert records[0]["file"]["options"] == {"entropy": "varint", "timing_precision": 1}
    assert records[2]["file"]["rows"] == 7
    original = left.read_bytes()
    missing.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    assert main(["decode", *opts, str(left), str(missing), str(right)]) == 1
    replies = receipts(capsys)
    assert replies[1]["error"] == "codec file checksum mismatch"
    assert not Path(replies[1]["output"]).exists()
    for row, values in [(replies[0], a), (replies[2], b)]:
        assert row["verified"] and row["backend"] == "python"
        with np.load(row["output"], allow_pickle=False) as export:
            np.testing.assert_array_equal(export["raster"], values, strict=True)
    missing.unlink()
    np.save(broken, b)
    assert main([*enc, str(first), str(broken)]) == 1
    collision, retry = receipts(capsys)
    assert collision["type"] == "FileExistsError" and left.read_bytes() == original
    assert retry["ok"] and missing.read_bytes() == right.read_bytes()
    assert not list(tmp_path.glob(".sc-neurocore-codec-*"))


def test_csv_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify the shell entry point and a successful sparse conversion."""
    src = tmp_path / "events.csv"
    src.write_text("sample,channel\n1,0\n3,1\n")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(SCRIPT),
            "encode",
            "--codec",
            "aer",
            "--variant",
            "lossless",
            "--rows",
            "4",
            "--channels",
            "2",
            "--output-dir",
            str(tmp_path),
            str(src),
        ],
    )
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(SCRIPT), run_name="__main__")
    assert result.value.code == 0
    (saved,) = receipts(capsys)
    assert main(["decode", "--output-dir", str(tmp_path), saved["output"]]) == 0
    (loaded,) = receipts(capsys)
    with np.load(loaded["output"], allow_pickle=False) as export:
        np.testing.assert_array_equal(export["raster"], [[0, 0], [1, 0], [0, 0], [0, 1]])


@pytest.mark.parametrize(
    "args",
    [
        ["a.npy", "a.npy"],
        ["a.npy", "a.npy.sc-codec"],
        ["a.npy", "folder/a.npy"],
        ["--option", "x", "a.npy"],
        ["--option", "x=no", "a.npy"],
        ["--option", "x=1", "--option", "x=2", "a.npy"],
        ["a.npy", "bad\x00name"],
        [f"{index}.npy" for index in range(257)],
    ],
)
def test_preflight(
    args: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Reject conflicting paths and invalid settings before converting the first file."""
    monkeypatch.chdir(tmp_path)
    np.save("a.npy", np.eye(3, dtype=np.int8))
    with pytest.raises(SystemExit) as error:
        main(["encode", "--codec", "aer", "--variant", "lossless", "--output-dir", ".", *args])
    assert error.value.code == 2 and not capsys.readouterr().out
    assert not list(tmp_path.glob("*.sc-codec"))


def test_no_directory(tmp_path: Path) -> None:
    """Refuse absent output directories before opening a recording."""
    with pytest.raises(SystemExit) as error:
        main(["decode", "--output-dir", str(tmp_path / "absent"), "file"])
    assert error.value.code == 2


def test_incomplete_pcm_in_batch(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Keep both good recordings when a stereo input ends on one channel."""
    paths = [tmp_path / f"sample{i}.wav" for i in range(3)]
    for path, size in zip(paths, (16, 18, 20), strict=True):
        with wave.open(str(path), "wb") as writer:
            writer.setparams((2, 2, 8000, size // 4, "NONE", "uncompressed"))
            writer.writeframes(bytes(size))
    command = [
        "encode",
        "--output-dir",
        str(tmp_path),
        "--backend",
        "python",
        "--codec",
        "lossless_stream",
        "--variant",
        "lossless",
        *map(str, paths),
    ]
    assert main(command) == 1
    rows = receipts(capsys)
    assert [(r["index"], r["ok"]) for r in rows] == [(0, True), (1, False), (2, True)]
    assert "18 data bytes" in rows[1]["error"] and "4 bytes per frame" in rows[1]["error"]
    assert [Path(r["output"]).exists() for r in rows] == [True, False, True]
    assert [rows[i]["file"]["rows"] for i in (0, 2)] == [4, 5]


@pytest.mark.parametrize("mode", ["encode", "decode"])
@pytest.mark.parametrize("linked_to", ["input", "output"])
def test_hard_link_conflict_before_first_conversion(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    mode: str,
    linked_to: str,
) -> None:
    """Reject a later hard-link collision without publishing an earlier result."""
    inputs = [tmp_path / f"source{i}.npy" for i in range(3)]
    for path in inputs:
        np.save(path, np.eye(4, dtype=np.int8))
    common = ["--output-dir", str(tmp_path), "--backend", "python"]
    command = ["encode", *common, "--codec", "isi", "--variant", "lossless"]
    suffix = ".sc-codec"
    if mode == "decode":
        assert main([*command, *map(str, inputs)]) == 0
        inputs = [Path(row["output"]) for row in receipts(capsys)]
        command = ["decode", *common]
        suffix = ".npz"
    outputs = [tmp_path / (path.name + suffix) for path in inputs]
    other = inputs[0]
    if linked_to == "output":
        other = outputs[1]
        other.write_bytes(b"existing result")
    outputs[2].hardlink_to(other)
    before = {path: path.read_bytes() for path in tmp_path.iterdir()}
    with pytest.raises(SystemExit) as error:
        main([*command, *map(str, inputs)])
    assert error.value.code == 2
    captured = capsys.readouterr()
    assert "outputs must be distinct" in captured.err
    assert not captured.out
    assert {path: path.read_bytes() for path in tmp_path.iterdir()} == before
    assert outputs[2].samefile(other)
