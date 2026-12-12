# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Spike Log logical replay to framed raster

"""Check the Spike Log example at the delivery and standalone codec file boundaries."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import runpy
import struct
import sys
from typing import Any

import numpy as np
import pytest

from examples.spike_log_recording import convert, verify_report
from sc_neurocore.cli.codec.recording import decode_recording
from sc_neurocore.spike_codec import list_codec_descriptors

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/spike_log_recording.py"
EVENTS = ((101, 9), (101, 2), (107, 2), (488, 9))


def delivery(
    root: Path,
    events: tuple[tuple[int, int], ...] = EVENTS,
    *,
    plan_changes: dict[str, Any] | None = None,
    row_changes: dict[str, Any] | None = None,
) -> Path:
    """Write a nonzero source clock and a silent channel in declared population order."""
    plan = root / "plan.json"
    description = {
        "plan_version": "logical-spike-capture-plan.author-r2",
        "window": {"start_step": "5", "stop_step": "135"},
        "population": {"unit_ids": ["9", "4", "2"]},
        "time_mapping": {
            "kind": "ordinal_convention",
            "native_tick_origin": "98",
            "source_step_origin": "4",
            "ticks_per_source_step": "3",
        },
    }
    description.update(plan_changes or {})
    plan.write_bytes(json.dumps(description).encode())
    lines = []
    for ordinal, (tick, unit) in enumerate(events):
        row = {
            "authenticity": "unsigned",
            "ordinal": ordinal,
            "record": {"stream_id": 0, "event": {"tick": tick, "unit_id": unit}},
        }
        row.update(row_changes or {})
        lines.append(json.dumps(row).encode() + b"\n")
    data = b"".join(lines)
    (root / "events.jsonl").write_bytes(data)
    receipt = {
        "authenticity": "unsigned",
        "acknowledged": len(events),
        "source_verification": {
            "authenticity": "unsigned",
            "common": "eligible",
            "current": "refused",
            "domain": "not_evaluated",
        },
        "capture_window": {
            "timed_event_count": len(events),
            "plan_ref": {
                "digest_basis": "raw_bytes",
                "byte_length": str(plan.stat().st_size),
                "digest": "sha256:" + hashlib.sha256(plan.read_bytes()).hexdigest(),
            },
        },
        "output_digest": "sha256:" + hashlib.sha256(data).hexdigest(),
    }
    (root / "receipt.json").write_bytes(json.dumps(receipt).encode())
    return plan


def test_command_reopens_every_absolute_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check the final partial frame and nonnumeric ordering of simultaneous unit IDs."""
    plan = delivery(tmp_path)
    packet = tmp_path / "spikes.sc-codec"
    args = [str(EXAMPLE), str(tmp_path), str(plan), str(packet)]
    monkeypatch.setattr(sys, "argv", args)
    runpy.run_path(str(EXAMPLE), run_name="__main__")
    report = json.loads(capsys.readouterr().out)
    output = tmp_path / "restored.npy"
    decoded = decode_recording(packet, output, field_name="raster", backend="python")
    assert decoded.header.sample_rate_hz is None
    assert list(decoded.header.frame_sizes()) == [127, 3]
    raster = np.load(output, allow_pickle=False)
    assert raster.shape == (130, 3)
    assert report["unit_ids"] == [9, 4, 2]
    assert report["clock_kind"] == "ordinal_convention"
    assert report["authenticity"] == "unsigned"
    assert report["source_events"] == report["selected_events"] == 4
    assert report["file_sha256"] == hashlib.sha256(packet.read_bytes()).hexdigest()
    assert [
        (report["first_tick"] + int(i) * report["ticks_per_row"], report["unit_ids"][j])
        for i, j in np.argwhere(raster)
    ] == list(EVENTS)
    original = packet.read_bytes()
    with pytest.raises(SystemExit) as refused:
        runpy.run_path(str(EXAMPLE), run_name="__main__")
    assert refused.value.code == 2
    assert not capsys.readouterr().out
    assert packet.read_bytes() == original


@pytest.mark.parametrize("events", [(), EVENTS])
def test_empty_window_preserves_geometry(
    tmp_path: Path, events: tuple[tuple[int, int], ...]
) -> None:
    """Distinguish a selected quiet interval from a missing capture."""
    plan = delivery(tmp_path, events)
    packet = tmp_path / "silent.sc-codec"
    report = convert(tmp_path, plan, packet, steps=(8, 20), codec="streaming/lossless")
    assert report["selected_events"] == 0
    assert report["source_events"] == len(events)
    assert report["first_tick"] == 110
    output = tmp_path / "silent.npy"
    decode_recording(packet, output, field_name="raster", backend="python")
    np.testing.assert_array_equal(np.load(output, allow_pickle=False), np.zeros((12, 3)))


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"plan_version": "other"}, "unsupported"),
        ({"window": None}, "JSON object"),
        ({"population": {"unit_ids": []}}, "inventory"),
        ({"population": {"unit_ids": ["2", "2"]}}, "duplicate unit"),
        ({"population": {"unit_ids": ["-1"]}}, "decimal string"),
        ({"time_mapping": {"kind": "other"}}, "clock"),
        ({"window": {"start_step": "5", "stop_step": "400000"}}, "raster size"),
    ],
)
def test_incompatible_plan(tmp_path: Path, changes: dict[str, Any], message: str) -> None:
    """Refuse invalid geometry and clocks even when the plan digest matches."""
    plan = delivery(tmp_path, plan_changes=changes)
    with pytest.raises(ValueError, match=message):
        convert(tmp_path, plan, tmp_path / "bad")


@pytest.mark.parametrize(
    ("events", "message"),
    [
        (((102, 9),), "clock"),
        (((98, 2),), "clock"),
        (((491, 2),), "clock"),
        (((101, 0),), "inventory"),
        (((101, 2), (101, 9)), "order"),
        (((101, 9), (101, 9)), "repeated"),
        (((107, 2), (101, 2)), "order"),
        (((101, True),), "unsigned integer"),
        (((True, 9),), "signed 64-bit"),
        (((-(1 << 63) - 1, 9),), "signed 64-bit"),
    ],
)
def test_invalid_events_outside_selection(
    tmp_path: Path, events: tuple[tuple[int, int], ...], message: str
) -> None:
    """Reject bad coordinates or lossy ordering anywhere in a digest-matched input."""
    plan = delivery(tmp_path, events)
    with pytest.raises(ValueError, match=message):
        convert(tmp_path, plan, tmp_path / "bad", steps=(8, 20))
    assert not (tmp_path / "bad").exists()


def test_refuse_changed_inputs_and_bad_requests(tmp_path: Path) -> None:
    """Hold the destination absent after a failed integrity, scope or resource check."""
    plan = delivery(tmp_path, row_changes={"ordinal": 1})
    packet = tmp_path / "bad"
    with pytest.raises(ValueError, match="consecutive"):
        convert(tmp_path, plan, packet)
    delivery(tmp_path)
    with pytest.raises(ValueError, match="lossless"):
        convert(tmp_path, plan, packet, codec="waveform/lossy")
    with pytest.raises(ValueError, match="window"):
        convert(tmp_path, plan, packet, steps=(4, 8))
    path = tmp_path / "receipt.json"
    receipt = json.loads(path.read_bytes())
    cases: list[tuple[dict[str, object], str]] = [
        ({"authenticity": "signed"}, "historical"),
        ({"output_digest": "sha256:" + "0" * 64}, "digest"),
        ({"acknowledged": 2}, "complete delivery"),
    ]
    for updates, message in cases:
        path.write_bytes(json.dumps({**receipt, **updates}).encode())
        with pytest.raises(ValueError, match=message):
            convert(tmp_path, plan, packet)
    path.write_bytes(b'{"acknowledged":4,"acknowledged":4}')
    with pytest.raises(ValueError, match="duplicate JSON"):
        convert(tmp_path, plan, packet)
    delivery(tmp_path)
    plan.write_bytes(plan.read_bytes().replace(b"135", b"136"))
    with pytest.raises(ValueError, match="digest"):
        convert(tmp_path, plan, packet)
    plan.write_bytes(b" " * ((1 << 20) + 1))
    with pytest.raises(ValueError, match="input limit"):
        convert(tmp_path, plan, packet)
    assert not packet.exists()


@pytest.mark.parametrize("steps", [None, (5, 8), (8, 20)])
def test_read_only_replay(
    tmp_path: Path,
    steps: tuple[int, int] | None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Replay a source window without overwriting any input, even for a silent selection."""
    plan = delivery(tmp_path)
    packet = tmp_path / "source.sc-codec"
    report = convert(tmp_path, plan, packet, steps=steps, codec="streaming/lossless")
    saved = tmp_path / "source.json"
    saved.write_text(json.dumps(report, sort_keys=True), encoding="utf-8")
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    args = [str(EXAMPLE), str(tmp_path), str(plan), str(packet), "--verify-report", str(saved)]
    if steps:
        args.extend(["--steps", *map(str, steps)])
    monkeypatch.setattr(sys, "argv", args)
    runpy.run_path(str(EXAMPLE), run_name="__main__")
    assert json.loads(capsys.readouterr().out) == {
        "verified": True,
        "replay_decoder": "python",
        "report": report,
    }
    for flag, value in (("--encoder", "python"), ("--codec", "aer/lossless")):
        monkeypatch.setattr(sys, "argv", [*args, flag, value])
        with pytest.raises(SystemExit) as refused:
            runpy.run_path(str(EXAMPLE), run_name="__main__")
        assert refused.value.code == 2
        assert not capsys.readouterr().out
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_replay_requires_the_original_window_and_map(tmp_path: Path) -> None:
    """Reject a changed interval, report field, digest or type even with a valid packet."""
    plan = delivery(tmp_path)
    packet, saved = tmp_path / "source.sc-codec", tmp_path / "source.json"
    report = convert(tmp_path, plan, packet, steps=(8, 20))
    saved.write_text(json.dumps(report), encoding="utf-8")
    for steps in (None, (9, 21)):
        with pytest.raises(ValueError, match="report differs"):
            verify_report(tmp_path, plan, packet, saved, steps=steps)
    for changes, message in (
        ({"encoder": False}, "recorded encoder"),
        ({"decoder": "auto"}, "recorded decoder"),
        ({"codec": "unknown"}, "lossless"),
        ({"codec": "streaming/lossless"}, "header"),
        ({"first_tick": 111}, "report differs"),
        ({"unit_ids": [9, 4.0, 2]}, "report differs"),
        ({"selected_events": False}, "report differs"),
        ({"receipt_sha256": "0" * 64}, "report differs"),
        ({"file_sha256": "0" * 64}, "report differs"),
        ({"extra": 1}, "report differs"),
    ):
        saved.write_text(json.dumps({**report, **changes}), encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            verify_report(tmp_path, plan, packet, saved, steps=(8, 20))
    saved.write_bytes(b'{"first_tick":110,"first_tick":110}')
    with pytest.raises(ValueError, match="duplicate JSON"):
        verify_report(tmp_path, plan, packet, saved, steps=(8, 20))


def test_replay_checks_the_final_frame_even_if_the_file_digest_matches(tmp_path: Path) -> None:
    """Catch another valid packet with the same geometry, count and a different last cell."""
    plan = delivery(tmp_path)
    packet, saved = tmp_path / "source.sc-codec", tmp_path / "source.json"
    report = convert(tmp_path, plan, packet)
    other = tmp_path / "other"
    other.mkdir()
    other_plan = delivery(other, (*EVENTS[:-1], (488, 2)))
    substitute = other / "other.sc-codec"
    other_report = convert(other, other_plan, substitute)
    report["file_sha256"] = other_report["file_sha256"]
    saved.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="raster mismatch in frame at row 127"):
        verify_report(tmp_path, plan, substitute, saved, logical_payload=tmp_path / "bad.bin")
    assert not (tmp_path / "bad.bin").exists()


@pytest.mark.parametrize(
    ("steps", "events"),
    [(None, EVENTS), ((6, 135), EVENTS[2:])],
)
def test_return_logical_payload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    steps: tuple[int, int] | None,
    events: tuple[tuple[int, int], ...],
) -> None:
    """Recover absolute ticks, tied units and a tail-frame event from verified cells."""
    plan = delivery(tmp_path)
    packet, saved, output = (
        tmp_path / name for name in ("capture.sc-codec", "report.json", "events.bin")
    )
    report = convert(tmp_path, plan, packet, steps=steps)
    saved.write_text(json.dumps(report), encoding="utf-8")
    args = [str(EXAMPLE), str(tmp_path), str(plan), str(packet), "--logical-payload", str(output)]
    if steps:
        args.extend(["--steps", *map(str, steps)])
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit) as refused:
        runpy.run_path(str(EXAMPLE), run_name="__main__")
    assert refused.value.code == 2
    assert "--logical-payload requires --verify-report" in capsys.readouterr().err
    assert not output.exists()
    monkeypatch.setattr(sys, "argv", [*args, "--verify-report", str(saved)])
    runpy.run_path(str(EXAMPLE), run_name="__main__")
    result = json.loads(capsys.readouterr().out)
    data = output.read_bytes()
    assert tuple(struct.iter_unpack("<qQ", data)) == events
    assert result["logical_payload_sha256"] == hashlib.sha256(data).hexdigest()
    assert result["report"] == report
    output.write_bytes(b"prior result")
    with pytest.raises(FileExistsError):
        verify_report(tmp_path, plan, packet, saved, steps=steps, logical_payload=output)
    assert output.read_bytes() == b"prior result"


def test_logical_field_widths(tmp_path: Path) -> None:
    """Keep the largest signed tick and unsigned unit exact and refuse the next tick."""
    last = (1 << 63) - 1
    unit = (1 << 64) - 1
    timing = {
        "kind": "ordinal_convention",
        "native_tick_origin": str(last - 129),
        "source_step_origin": "5",
        "ticks_per_source_step": "1",
    }
    changes = {"population": {"unit_ids": [str(unit)]}, "time_mapping": timing}
    plan = delivery(tmp_path, ((last, unit),), plan_changes=changes)
    packet, saved, output = tmp_path / "packet", tmp_path / "report", tmp_path / "payload"
    saved.write_text(json.dumps(convert(tmp_path, plan, packet)), encoding="utf-8")
    verify_report(tmp_path, plan, packet, saved, logical_payload=output)
    assert output.read_bytes() == b"\xff" * 7 + b"\x7f" + b"\xff" * 8
    timing["native_tick_origin"] = str(last - 128)
    plan = delivery(tmp_path, ((last + 1, unit),), plan_changes=changes)
    with pytest.raises(ValueError, match="signed 64-bit"):
        convert(tmp_path, plan, tmp_path / "invalid", steps=(5, 6))
    assert not (tmp_path / "invalid").exists()


def test_silent_replay_has_no_timed_payload(tmp_path: Path) -> None:
    """Verify silence without publishing a misleading empty timed file."""
    plan = delivery(tmp_path)
    packet, saved, output = tmp_path / "packet", tmp_path / "report", tmp_path / "payload"
    report = convert(tmp_path, plan, packet, steps=(8, 20))
    saved.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="silent window"):
        verify_report(tmp_path, plan, packet, saved, steps=(8, 20), logical_payload=output)
    assert not output.exists()


@pytest.mark.parametrize(
    "codec",
    [
        f"{descriptor.name}/{variant.name}"
        for descriptor in list_codec_descriptors()
        if descriptor.input_kind == "binary_raster"
        for variant in descriptor.variants
        if variant.fidelity != "lossy"
    ],
)
def test_complete_silent_delivery(tmp_path: Path, codec: str) -> None:
    """Recover every row of an event-free capture and reject a missing source."""
    plan = delivery(tmp_path, ())
    events = tmp_path / "events.jsonl"
    assert events.read_bytes() == b""
    packet = tmp_path / "complete.sc-codec"
    report = convert(tmp_path, plan, packet, codec=codec)
    assert report["source_events"] == report["selected_events"] == 0
    assert (report["start_step"], report["stop_step"]) == (5, 135)
    assert (report["first_tick"], report["ticks_per_row"]) == (101, 3)
    assert report["unit_ids"] == [9, 4, 2]
    saved = tmp_path / "report.json"
    saved.write_text(json.dumps(report), encoding="utf-8")
    verified = verify_report(tmp_path, plan, packet, saved)
    assert verified["verified"] is True and verified["report"] == report
    restored = tmp_path / "restored.npy"
    decode_recording(packet, restored, field_name="raster", backend="python")
    np.testing.assert_array_equal(np.load(restored, allow_pickle=False), np.zeros((130, 3)))
    payload = tmp_path / "events.bin"
    with pytest.raises(ValueError, match="silent window"):
        verify_report(tmp_path, plan, packet, saved, logical_payload=payload)
    assert not payload.exists()
    events.unlink()
    with pytest.raises(FileNotFoundError):
        verify_report(tmp_path, plan, packet, saved)


@pytest.mark.parametrize(
    ("origin", "zero", "first", "steps"),
    [
        (-(1 << 63), 5, -(1 << 63), None),
        (-381, 5, -381, None),
        (0, 7, -6, (6, 9)),
        (-24, -1, -6, (6, 9)),
    ],
)
def test_signed_capture_clock(
    tmp_path: Path, origin: int, zero: int, first: int, steps: tuple[int, int] | None
) -> None:
    """Preserve absolute ticks across zero, simultaneous events and frame boundaries."""
    clock = {
        "kind": "ordinal_convention",
        "native_tick_origin": str(origin),
        "source_step_origin": str(zero),
        "ticks_per_source_step": "3",
    }
    events = tuple(
        (first + row * 3, unit) for row in (0, 1, 2, 3, 126, 127, 129) for unit in (9, 2)
    )
    plan = delivery(tmp_path, events, plan_changes={"time_mapping": clock})
    packet, saved, payload = (tmp_path / name for name in ("capture", "report", "payload"))
    report = convert(tmp_path, plan, packet, steps=steps)
    start, stop = steps or (5, 135)
    assert report["first_tick"] == first + (start - 5) * 3
    saved.write_text(json.dumps(report), encoding="utf-8")
    verify_report(tmp_path, plan, packet, saved, steps=steps, logical_payload=payload)
    expected = [(tick, unit) for tick, unit in events if start <= 5 + (tick - first) // 3 < stop]
    assert list(struct.iter_unpack("<qQ", payload.read_bytes())) == expected


@pytest.mark.parametrize(
    ("origin", "zero", "message"),
    [
        ("-0", "5", "decimal string"),
        ("-01", "5", "decimal string"),
        (str(-(1 << 63) - 1), "5", "signed 64-bit"),
        (str(1 << 63), "135", "signed 64-bit"),
        (str(-(1 << 63)), "6", "signed 64-bit"),
        (str((1 << 63) - 129), "5", "signed 64-bit"),
    ],
)
def test_invalid_silent_clock(tmp_path: Path, origin: str, zero: str, message: str) -> None:
    """Reject an invalid origin or grid endpoint even outside the selected silent rows."""
    clock = {
        "kind": "ordinal_convention",
        "native_tick_origin": origin,
        "source_step_origin": zero,
        "ticks_per_source_step": "1",
    }
    plan = delivery(tmp_path, (), plan_changes={"time_mapping": clock})
    packet = tmp_path / "capture"
    with pytest.raises(ValueError, match=message):
        convert(tmp_path, plan, packet, steps=(6, 7))
    assert not packet.exists()


def test_stale_replay_precedes_event_and_packet_reads(tmp_path: Path) -> None:
    """Reject unrelated reports offline, then verify even unselected events on retry."""
    plan = delivery(tmp_path)
    packet, saved = tmp_path / "packet", tmp_path / "saved.json"
    payload, events = tmp_path / "logical.bin", tmp_path / "events.jsonl"
    steps = (5, 8)
    report = convert(tmp_path, plan, packet, steps=steps)
    original = events.read_bytes()
    events.unlink()
    offline = tmp_path / "offline"
    for changes, requested in (
        ({"receipt_sha256": "0" * 64}, steps),
        ({"plan_sha256": "0" * 64}, steps),
        ({"start_step": 5.0}, steps),
        ({"stop_step": 9}, steps),
        ({}, None),
        ({}, (6, 9)),
    ):
        saved.write_text(json.dumps({**report, **changes}), encoding="utf-8")
        with pytest.raises(ValueError, match="report differs"):
            verify_report(tmp_path, plan, offline, saved, steps=requested, logical_payload=payload)
        assert not payload.exists()
    saved.write_text(json.dumps(report), encoding="utf-8")
    events.write_bytes(original.replace(b"488", b"489"))
    with pytest.raises(ValueError, match="digest"):
        verify_report(tmp_path, plan, packet, saved, steps=steps, logical_payload=payload)
    assert not payload.exists()
    events.write_bytes(original)
    result = verify_report(tmp_path, plan, packet, saved, steps=steps, logical_payload=payload)
    assert result["verified"] is True
    assert tuple(struct.iter_unpack("<qQ", payload.read_bytes())) == EVENTS[:-1]
