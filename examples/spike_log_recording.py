# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Spike Log logical replay to framed raster

"""Convert or verify a Spike Log logical delivery or a window within it."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import struct
from tempfile import TemporaryDirectory

import numpy as np
from numpy.typing import NDArray

from sc_neurocore.cli.codec.file import CodecFileHeader, read_codec_header
from sc_neurocore.cli.codec.recording import decode_recording, encode_recording_windows
from sc_neurocore.spike_codec import list_codec_descriptors


def _read(path: Path, limit: int) -> bytes:
    """Read one bounded snapshot for both identity checks and parsing."""
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"{path.name} exceeds the example's input limit")
    return data


def _unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Refuse ambiguous duplicate fields at every level."""
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON field")
    return result


def _object(value: object) -> dict[str, object]:
    """Require an object before accessing a nested field."""
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    return value


def _unsigned(value: object) -> int:
    """Accept unsigned 64-bit integers without boolean or float coercion."""
    if type(value) is not int or not 0 <= value < 1 << 64:
        raise ValueError("expected an unsigned integer")
    return value


def _decimal(value: object) -> int:
    """Read exact unsigned decimal strings from the capture plan."""
    if not isinstance(value, str) or not re.fullmatch(r"0|[1-9][0-9]{0,19}", value):
        raise ValueError("expected a decimal string")
    return _unsigned(int(value))


def _tick(value: object) -> int:
    """Require an exact signed 64-bit Spike Log time coordinate."""
    if type(value) is not int or not -(1 << 63) <= value < 1 << 63:
        raise ValueError("expected a signed 64-bit logical tick")
    return value


def _origin(value: object) -> int:
    """Accept canonical negative origins without changing unsigned plan fields."""
    if isinstance(value, str) and re.fullmatch(r"-[1-9][0-9]{0,18}", value):
        return _tick(int(value))
    return _decimal(value)


def _check_delivery(
    receipt: dict[str, object], plan_size: int, plan_digest: str, events: bytes
) -> int:
    """Bind the original plan and the complete unsigned event stream to its receipt."""
    scope = _object(receipt["source_verification"])
    if (
        receipt["authenticity"] != "unsigned"
        or scope["authenticity"] != "unsigned"
        or scope["common"] != "eligible"
        or scope["current"] != "refused"
        or scope["domain"] != "not_evaluated"
    ):
        raise ValueError("expected an unsigned historical replay")
    capture = _object(receipt["capture_window"])
    ref = _object(capture["plan_ref"])
    if (
        ref["digest_basis"] != "raw_bytes"
        or ref["byte_length"] != str(plan_size)
        or ref["digest"] != "sha256:" + plan_digest
        or receipt["output_digest"] != "sha256:" + hashlib.sha256(events).hexdigest()
    ):
        raise ValueError("delivery digest or plan length mismatch")
    count = _unsigned(receipt["acknowledged"])
    if (
        (events and not events.endswith(b"\n"))
        or count != _unsigned(capture["timed_event_count"])
        or events.count(b"\n") != count
    ):
        raise ValueError("expected a complete delivery of the original capture")
    return count


def _coordinate(line: bytes, ordinal: int) -> tuple[int, int]:
    """Read a single logical event on stream zero in delivery order."""
    row = _object(json.loads(line.decode("utf-8"), object_pairs_hook=_unique))
    record = _object(row["record"])
    event = _object(record["event"])
    if (
        row["authenticity"] != "unsigned"
        or _unsigned(row["ordinal"]) != ordinal
        or _unsigned(record["stream_id"]) != 0
        or set(event) != {"tick", "unit_id"}
    ):
        raise ValueError("expected consecutive unsigned logical events on stream zero")
    return _tick(event["tick"]), _unsigned(event["unit_id"])


def _raster(
    plan: dict[str, object], events: bytes, bounds: tuple[int, int], steps: tuple[int, int]
) -> tuple[NDArray[np.int8], dict[str, object]]:
    """Check the full capture before selecting an optional half-open source interval."""
    if plan["plan_version"] != "logical-spike-capture-plan.author-r2":
        raise ValueError("unsupported logical capture plan")
    raw_units = _object(plan["population"])["unit_ids"]
    if not isinstance(raw_units, list) or not 1 <= len(raw_units) <= 65535:
        raise ValueError("invalid unit inventory")
    units = [_decimal(unit) for unit in raw_units]
    columns = {unit: i for i, unit in enumerate(units)}
    if len(columns) != len(units):
        raise ValueError("duplicate unit ID")
    clock = _object(plan["time_mapping"])
    if clock["kind"] not in ("modeled_seconds", "ordinal_convention"):
        raise ValueError("unknown capture clock")
    stride = _decimal(clock["ticks_per_source_step"])
    origin = _tick(_origin(clock["native_tick_origin"]))
    zero = _origin(clock["source_step_origin"])
    first, end = bounds
    start, stop = steps
    if not stride or not first <= start < stop <= end or (stop - start) * len(units) > 1 << 20:
        raise ValueError("invalid stride, window or raster size")
    _tick(origin + (first - zero) * stride)
    _tick(origin + (end - 1 - zero) * stride)
    raster = np.zeros((stop - start, len(units)), dtype=np.int8)
    previous = (-1, -1)
    for ordinal, line in enumerate(BytesIO(events)):
        tick, unit = _coordinate(line, ordinal)
        offset, remainder = divmod(tick - origin, stride)
        step = zero + offset
        if remainder or not first <= step < end or unit not in columns:
            raise ValueError("event outside the declared clock or inventory")
        column = columns[unit]
        if (step, column) <= previous:
            raise ValueError("repeated or out-of-order cell cannot preserve the event sequence")
        previous = (step, column)
        if start <= step < stop:
            raster[step - start, column] = 1
    return raster, {
        "start_step": start,
        "stop_step": stop,
        "unit_ids": units,
        "clock_kind": clock["kind"],
        "first_tick": origin + (start - zero) * stride,
        "ticks_per_row": stride,
        "selected_events": int(raster.sum()),
    }


def _variants() -> list[str]:
    """List the installed lossless raster choices."""
    return [
        f"{codec.name}/{variant.name}"
        for codec in list_codec_descriptors()
        if codec.input_kind == "binary_raster"
        for variant in codec.variants
        if variant.fidelity != "lossy"
    ]


def _project(
    delivery: Path,
    plan: Path,
    steps: tuple[int, int] | None,
    *,
    saved: Mapping[str, object] | None = None,
) -> tuple[NDArray[np.int8], dict[str, object]]:
    """Derive geometry, event counts and input identities from the original capture."""
    receipt = _read(delivery / "receipt.json", 1 << 20)
    source = _read(plan, 1 << 20)
    identities = {
        "receipt_sha256": hashlib.sha256(receipt).hexdigest(),
        "plan_sha256": hashlib.sha256(source).hexdigest(),
    }
    if saved is not None and any(saved.get(key) != value for key, value in identities.items()):
        raise ValueError("report differs from the capture receipt or plan")
    description = _object(json.loads(source, object_pairs_hook=_unique))
    window = _object(description["window"])
    bounds = _decimal(window["start_step"]), _decimal(window["stop_step"])
    start, stop = bounds if steps is None else steps
    selected = _unsigned(start), _unsigned(stop)
    if saved is not None:
        for key, step in zip(("start_step", "stop_step"), selected, strict=True):
            if type(saved.get(key)) is not int or saved[key] != step:
                raise ValueError("report differs from the requested capture window")
    events = _read(delivery / "events.jsonl", 8 << 20)
    count = _check_delivery(
        _object(json.loads(receipt, object_pairs_hook=_unique)),
        len(source),
        identities["plan_sha256"],
        events,
    )
    raster, report = _raster(description, events, bounds, selected)
    report.update(source_events=count, authenticity="unsigned", **identities)
    return raster, report


def _digest(packet: Path) -> str:
    """Identify the complete recording, including its framing and checksum."""
    with packet.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _check_frames(
    recording: Path,
    header: CodecFileHeader,
    raster: NDArray[np.int8],
    decoder: str,
    expected: Mapping[str, object],
    *,
    emit_payload: bool,
) -> bytearray:
    """Compare every frame with its source rows during conversion and saved replay."""
    with recording.open("rb") as stream:
        if read_codec_header(stream)[0] != header:
            raise ValueError("recording header differs from the report")

    payload = bytearray()
    units = expected["unit_ids"]
    assert isinstance(units, list)
    first_tick = _tick(expected["first_tick"])
    stride = _unsigned(expected["ticks_per_row"])

    def compare(offset: int, fields: Mapping[str, NDArray[np.generic]]) -> None:
        """Require exact agreement with the source cells at this frame's row offset."""
        frame = fields["raster"]
        if not np.array_equal(frame, raster[offset : offset + len(frame)]):
            raise ValueError(f"raster mismatch in frame at row {offset}")

        if emit_payload:
            for row, column in zip(*np.nonzero(frame), strict=True):
                tick = first_tick + (offset + int(row)) * stride
                payload.extend(struct.pack("<qQ", tick, units[column]))

    decoded = decode_recording(recording, backend=decoder, preview=compare)
    np.testing.assert_equal((decoded.header, decoded.backend), (header, decoder))
    return payload


def convert(
    delivery: Path,
    plan: Path,
    destination: Path,
    *,
    steps: tuple[int, int] | None = None,
    codec: str = "aer/lossless",
    encoder: str = "python",
    decoder: str = "python",
) -> dict[str, object]:
    """Publish a new recording only after a matching decode of every selected cell."""
    if codec not in _variants():
        raise ValueError("a lossless raster codec is required")
    raster, report = _project(delivery, plan, steps)
    name, variant = codec.split("/")
    header = CodecFileHeader(
        name, variant, raster.shape[0], raster.shape[1], min(127, len(raster)), None, {}
    )
    raster.setflags(write=False)
    windows = (raster[i : i + header.frame_rows] for i in range(0, len(raster), header.frame_rows))
    with TemporaryDirectory(dir=destination.parent) as directory:
        packet = Path(directory) / "recording.sc-codec"
        encoded = encode_recording_windows(packet, header, windows, backend=encoder)
        np.testing.assert_equal(encoded.backend, encoder)
        _check_frames(packet, header, raster, decoder, report, emit_payload=False)
        report.update(codec=codec, encoder=encoder, decoder=decoder, file_sha256=_digest(packet))
        destination.hardlink_to(packet)
    return report


def verify_report(
    delivery: Path,
    plan: Path,
    recording: Path,
    report_path: Path,
    *,
    steps: tuple[int, int] | None = None,
    decoder: str = "python",
    logical_payload: Path | None = None,
) -> dict[str, object]:
    """Reconstruct the requested source window and check a saved report and every frame."""
    report = _object(json.loads(_read(report_path, 2 << 20), object_pairs_hook=_unique))
    for key in ("encoder", "decoder"):
        if report.get(key) not in ("python", "rust"):
            raise ValueError(f"invalid recorded {key}")
    codec = report.get("codec")
    if not isinstance(codec, str) or codec not in _variants():
        raise ValueError("expected a lossless raster codec")
    raster, expected = _project(delivery, plan, steps, saved=report)
    expected.update(
        codec=codec,
        encoder=report["encoder"],
        decoder=report["decoder"],
        file_sha256=_digest(recording),
    )
    # JSON distinguishes nested booleans and floats from integer unit IDs.
    if json.dumps(report, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError("report differs from the requested capture or recording")
    name, variant = codec.split("/")
    rows, channels = raster.shape
    header = CodecFileHeader(name, variant, rows, channels, min(127, rows), None, {})
    payload = _check_frames(
        recording, header, raster, decoder, expected, emit_payload=logical_payload is not None
    )
    result: dict[str, object] = {"verified": True, "replay_decoder": decoder, "report": expected}
    if logical_payload is not None:
        if not payload:
            raise ValueError("a silent window has no timed logical payload")
        np.testing.assert_equal(len(payload), 16 * _unsigned(expected["selected_events"]))
        with TemporaryDirectory(dir=logical_payload.parent) as directory:
            staged = Path(directory) / "logical.bin"
            staged.write_bytes(payload)
            result["logical_payload_sha256"] = _digest(staged)
            logical_payload.hardlink_to(staged)
    return result


def main() -> None:
    """Convert a delivery or replay a saved recording against the same source window."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("delivery", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("destination", type=Path, help="new recording or existing file to verify")
    parser.add_argument("--steps", type=int, nargs=2, metavar=("START", "STOP"))
    parser.add_argument("--codec", choices=_variants())
    parser.add_argument("--encoder", choices=("python", "rust"))
    parser.add_argument("--decoder", choices=("python", "rust"), default="python")
    parser.add_argument(
        "--verify-report", type=Path, metavar="JSON", help="check an existing recording and report"
    )
    parser.add_argument(
        "--logical-payload",
        type=Path,
        metavar="FILE",
        help="write a new Spike Log timed payload after successful verification",
    )
    args = parser.parse_args()
    try:
        if args.verify_report is not None:
            if args.encoder or args.codec:
                parser.error("--encoder and --codec are conversion options")
            report = verify_report(
                args.delivery,
                args.plan,
                args.destination,
                args.verify_report,
                steps=args.steps,
                decoder=args.decoder,
                logical_payload=args.logical_payload,
            )
        else:
            if args.logical_payload is not None:
                parser.error("--logical-payload requires --verify-report")
            report = convert(
                args.delivery,
                args.plan,
                args.destination,
                steps=args.steps,
                codec=args.codec or "aer/lossless",
                encoder=args.encoder or "python",
                decoder=args.decoder,
            )
    except (KeyError, OSError, ValueError, RecursionError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
