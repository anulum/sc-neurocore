#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Installed stateful codec stream reset acceptance

"""Verify independent acquisition boundaries through the installed streaming codecs."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from sc_neurocore.spike_codec import (
    LosslessStreamDecoder,
    LosslessStreamEncoder,
    SpikeEventDecoder,
    SpikeEventEncoder,
)

if TYPE_CHECKING:
    from installed_codec_cases import Output, Samples

BIN_SAMPLES = 20
POWER_BINS = 3
WARMUP_ROWS = 77


@dataclass(frozen=True)
class Capture:
    """Packets and decoded fields retained across one independent acquisition."""

    packet_sha256: tuple[str, ...]
    decoded_sha256: tuple[str | None, ...]
    events: int = 0
    bins: int = 0
    periods: int = 0


def _packet_hashes(packets: list[bytes]) -> tuple[str, ...]:
    """Fingerprint each transmitted packet in order."""
    return tuple(hashlib.sha256(packet).hexdigest() for packet in packets)


def _field_hashes(fields: Output) -> tuple[str | None, ...]:
    """Use the historical replay field identity for a new capture."""
    from installed_codec_wire import output_fingerprints

    return tuple(output_fingerprints(fields))


def _require_backends(actual: tuple[str, str], requested: tuple[str, str]) -> None:
    """Require the explicit encoder and decoder directions to be exercised."""
    if actual != requested:
        raise ValueError(f"requested endpoints {requested} but resolved {actual}")


def _refuse(
    decoder: LosslessStreamDecoder | SpikeEventDecoder,
    packet: bytes,
    rows: int,
    reason: str,
) -> None:
    """Require the same public failure category at either installed endpoint."""
    try:
        decoder.decode(packet, rows)
    except ValueError as error:
        if reason in str(error):
            return
        raise
    raise ValueError(f"decoder accepted a packet despite {reason}")


def _check_framing(
    decoder: LosslessStreamDecoder | SpikeEventDecoder, packet: bytes, rows: int
) -> None:
    """Interrupt the second group before retrying the original on the same decoder."""
    boundary = 4 + int.from_bytes(packet[:4], "big")
    _refuse(decoder, packet[:boundary], rows, "missing group length")
    _refuse(decoder, packet[: boundary + 3], rows, "missing group length")
    _refuse(decoder, packet[:-1], rows, "group longer than packet")
    _refuse(decoder, packet[:boundary] + b"\xff" * 4, rows, "group longer than packet")
    body = boundary + 4
    _refuse(decoder, packet[:body] + b"\x01" + packet[body + 1 :], rows, "bad range-coder start")
    _refuse(decoder, packet + packet[boundary:], rows, "trailing bytes")


def _check_broken(decoder: LosslessStreamDecoder | SpikeEventDecoder, empty: bytes) -> None:
    """Damage the final range tail, then require refusal until the caller resets."""
    _refuse(decoder, empty[:-1] + b"\x01", 0, "invalid range-coder tail")
    _refuse(decoder, empty, 0, "earlier corrupted packet")


def _lossless_capture(
    prefix: Samples | None,
    windows: tuple[Samples, ...],
    backends: tuple[str, str],
    *,
    recover: bool = False,
) -> Capture:
    """Prime and reset streaming waveform endpoints before reading the next capture."""
    channels = windows[0].shape[1]
    encoder = LosslessStreamEncoder(channels, groups=2, backend=backends[0])
    decoder = LosslessStreamDecoder(channels, groups=2, backend=backends[1])
    _require_backends((encoder.backend, decoder.backend), backends)
    if prefix is not None:
        primed = decoder.decode(encoder.encode(prefix), len(prefix))
        np.testing.assert_array_equal(primed, prefix)
        if recover:
            _check_broken(decoder, encoder.encode(prefix[:0]))
        encoder.reset()
        decoder.reset()
    packets = []
    fields = []
    for window in windows:
        packet = encoder.encode(window)
        if recover:
            _check_framing(decoder, packet, len(window))
        decoded = decoder.decode(packet, len(window))
        np.testing.assert_array_equal(decoded, window)
        packets.append(packet)
        fields.append(decoded)
    return Capture(_packet_hashes(packets), _field_hashes(tuple(fields)))


def _event_capture(
    prefix: Samples | None,
    windows: tuple[Samples, ...],
    rate: int,
    timing: str,
    backends: tuple[str, str],
    *,
    recover: bool = False,
) -> Capture:
    """Reset event and power epochs with a partial interval held at each endpoint."""
    channels = windows[0].shape[1]
    encoder = SpikeEventEncoder(
        channels,
        rate,
        bin_samples=BIN_SAMPLES,
        warmup_samples=20,
        threshold_sigma=2.0,
        timing=timing,
        power_bins=POWER_BINS,
        groups=2,
        backend=backends[0],
    )
    decoder = SpikeEventDecoder(
        channels, BIN_SAMPLES, timing=timing, power_bins=POWER_BINS, groups=2, backend=backends[1]
    )
    _require_backends((encoder.backend, decoder.backend), backends)
    period_samples = BIN_SAMPLES * POWER_BINS
    if prefix is not None:
        prefix_window = decoder.decode(encoder.encode(prefix), len(prefix))
        if (
            len(prefix_window.events) != len(prefix) // BIN_SAMPLES
            or len(prefix_window.power) != len(prefix) // period_samples
        ):
            raise ValueError("the priming capture did not exercise both event intervals")
        if recover:
            _check_broken(decoder, encoder.encode(prefix[:0]))
        encoder.reset()
        decoder.reset()
    packets = []
    fields: list[Output] = []
    consumed = events = 0
    for window in windows:
        packet = encoder.encode(window)
        if recover:
            _check_framing(decoder, packet, len(window))
        decoded = decoder.decode(packet, len(window))
        first = (consumed // BIN_SAMPLES, consumed // period_samples)
        consumed += len(window)
        end = (consumed // BIN_SAMPLES, consumed // period_samples)
        if (decoded.first_bin, decoded.first_period) != first or (
            len(decoded.events),
            len(decoded.power),
        ) != (end[0] - first[0], end[1] - first[1]):
            raise ValueError("reset did not restart event and power intervals at sample zero")
        packets.append(packet)
        fields.append((decoded.events, decoded.offsets, decoded.power))
        events += int(np.sum(decoded.events))
    hashes = tuple(value for field in fields for value in _field_hashes(field))
    return Capture(
        _packet_hashes(packets), hashes, events, consumed // BIN_SAMPLES, consumed // period_samples
    )


def _require_same(observed: Capture, expected: Capture) -> None:
    """Require packet and decoded-field identity with an independent acquisition."""
    if observed != expected:
        raise ValueError("reset capture differs from an acquisition with no preceding samples")


def _checks(profile: str) -> list[dict[str, object]]:
    """Exercise both stateful families in every admitted endpoint direction."""
    from installed_codec_cases import acquisition

    _, samples, rate = acquisition(None)
    prefix = samples[:WARMUP_ROWS]
    restart = samples[WARMUP_ROWS:]
    windows = (restart[:1], restart[:0], restart[1:38], restart[38:])
    reference = ("python", "python")
    wave = _lossless_capture(None, windows, reference)
    modes = ("bin", "sample")
    event_references = {
        mode: _event_capture(None, windows, rate, mode, reference) for mode in modes
    }
    choices = ("python", "rust") if profile == "native" else ("python",)
    reports: list[dict[str, object]] = []
    for sender, receiver in product(choices, repeat=2):
        directions = (sender, receiver)
        lossless = _lossless_capture(prefix, windows, directions)
        _require_same(lossless, wave)
        _require_same(_lossless_capture(prefix, windows, directions, recover=True), wave)
        reports.append(
            {
                "codec": "lossless_stream",
                "variant": "lossless",
                "encoder": sender,
                "decoder": receiver,
                **asdict(lossless),
            }
        )
        for mode in modes:
            event = _event_capture(prefix, windows, rate, mode, directions)
            _require_same(event, event_references[mode])
            recovered = _event_capture(prefix, windows, rate, mode, directions, recover=True)
            _require_same(recovered, event_references[mode])
            if event.events == 0:
                raise ValueError("the restarted capture did not exercise detection and offsets")
            reports.append(
                {
                    "codec": "spike_events",
                    "variant": mode,
                    "encoder": sender,
                    "decoder": receiver,
                    **asdict(event),
                }
            )
    return reports


def main() -> None:
    """Bind installed-stream reset evidence to the wheel acceptance receipt."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--acceptance", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not sys.flags.isolated or Path.cwd().resolve().is_relative_to(args.checkout.resolve()):
        parser.error("run with python -I from outside the checkout")
    accepted_bytes = args.acceptance.read_bytes()
    accepted = json.loads(accepted_bytes)
    profile = accepted["profile"]
    if profile not in ("python", "native"):
        raise ValueError("stream reset checks need Python-only or matched native acceptance")
    if accepted["abi"] != sys.implementation.cache_tag or accepted["python"] != sys.version:
        raise ValueError("the acceptance report is from a different Python interpreter")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    reports = _checks(profile)
    receipt = {
        "schema": 1,
        "profile": profile,
        "acceptance_sha256": hashlib.sha256(accepted_bytes).hexdigest(),
        "prefix_samples": WARMUP_ROWS,
        "recovery": ["framing_retry", "content_failure_reset"],
        "cases": reports,
    }
    args.output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"{len(reports)} installed stream reset cases ({profile})")


if __name__ == "__main__":
    main()
