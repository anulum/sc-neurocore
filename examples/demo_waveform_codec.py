#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Synthetic electrode waveform compression and reconstruction

"""Measure one complete waveform packet against a hypothetical payload budget.

Run python examples/demo_waveform_codec.py --channels 1024 --duration 0.0125.
The input contains seeded noise and artificial pulses. The full mode stores
detected events exactly and reconstructs the signal approximately. Link
overhead, acquisition hardware and processing latency are outside the model.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from fractions import Fraction
from hashlib import sha256
import json
import math

import numpy as np
from numpy.typing import NDArray

from sc_neurocore.spike_codec import WaveformCodec
from sc_neurocore.spike_codec.waveform_codec import WAVEFORM_CODEC_MAX_DECODE_SAMPLES

_SNIPPET = 48
_MARGIN = 100


@contextmanager
def _float32_range(field: str) -> Iterator[None]:
    """Reject an unrepresentable signal or threshold before reporting a budget."""
    try:
        with np.errstate(over="raise", invalid="raise"):
            yield
    except FloatingPointError as exc:
        raise ValueError(f"{field} exceeds the float32 range") from exc


def _pulse_shapes() -> NDArray[np.float32]:
    """Recreate the three fixed 48-sample pulses of the original example in microvolts."""
    shapes = np.zeros((3, _SNIPPET), dtype=np.float32)
    shapes[0, 18:28] = np.repeat([-250, 150, -40], [4, 4, 2])
    shapes[1, 16:36] = np.repeat([-180, 120, -50, 20], [6, 6, 4, 4])
    shapes[2, 14:34] = np.repeat([30, -220, 160, -80, 30], 4)
    return shapes


def _frame_count(n_channels: int, duration_s: float, fs: float) -> int:
    """Count complete frames on the requested decimal grid before allocating the input."""
    if isinstance(n_channels, bool) or n_channels < 1:
        raise ValueError("channels must be positive")
    if not math.isfinite(fs) or fs <= 0:
        raise ValueError("sample rate must be finite and positive")
    if not math.isfinite(duration_s) or duration_s <= 0:
        raise ValueError("duration must be finite and positive")
    rows = int(Fraction(str(duration_s)) * Fraction(str(fs)))
    if not rows:
        raise ValueError("duration must contain at least one sample per channel")
    if rows * n_channels > WAVEFORM_CODEC_MAX_DECODE_SAMPLES:
        raise ValueError("recording exceeds the default waveform decoder sample limit")
    return rows


def generate_realistic_waveform(
    n_channels: int,
    duration_s: float,
    fs: float = 20000.0,
    noise_uv: float = 50.0,
    firing_rate_range: tuple[float, float] = (0.5, 5.0),
    seed: int = 42,
) -> tuple[NDArray[np.float32], int]:
    """Draw Gaussian noise and add reproducible pulses for the waveform example.

    Parameters
    ----------
    n_channels : int
        Positive number of simultaneous channels.
    duration_s : float
        Requested seconds. Only complete samples are generated.
    fs : float, default=20000.0
        Positive sampling frequency in hertz.
    noise_uv : float, default=50.0
        Background standard deviation in microvolts, representable in float32.
    firing_rate_range : tuple[float, float], default=(0.5, 5.0)
        Lower and upper pulse rates in hertz. Each positive rate gives at
        least one pulse when there is room between the two 100-row margins.
    seed : int, default=42
        Seed of a local generator. Other random streams are unaffected.

    Returns
    -------
    tuple[NDArray[np.float32], int]
        Time by channel matrix in microvolts and the number of pulses added.
        Pulses may overlap and noise may trigger additional detections.

    Raises
    ------
    ValueError
        For an invalid grid, noise level, rate interval or seed.
    """
    rows = _frame_count(n_channels, duration_s, fs)
    if not math.isfinite(noise_uv) or noise_uv < 0:
        raise ValueError("noise must be finite and nonnegative")
    low, high = firing_rate_range
    if not 0 <= low <= high < math.inf:
        raise ValueError("expected finite, ordered, nonnegative pulse rates")
    rng = np.random.RandomState(seed)
    with _float32_range("noise"):
        noise = np.float32(noise_uv)
        if noise_uv > 0 and noise == 0:
            raise ValueError("noise rounds to zero in float32")
        waveform = rng.randn(rows, n_channels).astype(np.float32) * noise
    available = rows - 2 * _MARGIN
    if available <= 0:
        return waveform, 0

    shapes = _pulse_shapes()
    injected = 0
    for channel in range(n_channels):
        rate = rng.uniform(low, high)
        count = max(int(rate > 0), int(min(available, rate * (rows / fs))))
        pulse = shapes[channel % len(shapes)] * rng.uniform(0.7, 1.3)
        starts = rng.choice(available, size=count, replace=False) + (_MARGIN - _SNIPPET // 2)
        for start in starts:
            waveform[start : start + _SNIPPET, channel] += pulse
        injected += count
    return waveform, injected


def _detections(samples: NDArray[np.float32], sigma: float) -> NDArray[np.int8]:
    """Compute the example's reference raster from falling samples below threshold."""
    with _float32_range("detection threshold"):
        scale = np.maximum(np.median(np.abs(samples), axis=0) / np.float32(0.6745), 1e-6)
        thresholds = -np.float32(sigma) * scale
    if np.any(thresholds == 0):
        raise ValueError("detection threshold rounds to zero in float32")
    raster = np.zeros(samples.shape, dtype=np.int8)
    gap = _SNIPPET // 2
    for column, values in enumerate(samples.T):
        below = values[1:] < thresholds[column]
        falling = values[1:] < values[:-1]
        last = -gap
        for index in np.flatnonzero(below & falling):
            row = int(index) + 1
            if row - last > gap:
                raster[row, column] = 1
                last = row
    return raster


def check_packet(
    samples: NDArray[np.float32], packet: bytes, *, threshold_sigma: float, backend: str
) -> tuple[float, float, int]:
    """Verify a full packet against the example detector and measure sample error.

    Parameters
    ----------
    samples : NDArray[np.float32]
        Original time by channel recording in microvolts.
    packet : bytes
        Complete full-mode packet made with 48-sample snippets.
    threshold_sigma : float
        Encoder threshold in multiples of the estimated channel noise.
        Each resulting threshold must be finite and negative in float32.
    backend : str
        Requested reader, independent of the writer.

    Returns
    -------
    tuple[float, float, int]
        Root mean square and peak absolute errors in microvolts, followed
        by the number of recovered events at verified sample positions.

    Raises
    ------
    ValueError
        For missing or nonfinite samples, an invalid threshold, a rejected
        packet, wrong mode or dimensions, or a difference at any event position.
    """
    if not math.isfinite(threshold_sigma) or threshold_sigma <= 0:
        raise ValueError("detection threshold must be finite and positive")
    if np.ma.is_masked(samples) or not np.isfinite(samples).all():
        raise ValueError("comparison requires fully observed finite samples")
    decoded = WaveformCodec.decompress(packet, backend=backend)
    restored, raster = decoded.waveform, decoded.spike_raster
    if restored is None or raster is None or decoded.mode != "full":
        raise ValueError("expected a full waveform packet")
    if restored.shape != samples.shape:
        raise ValueError("reconstructed dimensions differ from the input")
    if not np.array_equal(_detections(samples, threshold_sigma), raster):
        raise ValueError("decoded events differ from the reference detector")
    errors = np.subtract(restored, samples, dtype=np.float64)
    np.square(errors, out=errors)
    return math.sqrt(float(errors.mean())), math.sqrt(float(errors.max())), int(raster.sum())


def _measure(
    codec: WaveformCodec, channels: int, duration: float, fs: float, budget_mbps: float
) -> dict[str, int | float | str]:
    """Use the entire packet and actual sample count for the sole budget decision."""
    if not math.isfinite(budget_mbps) or budget_mbps <= 0:
        raise ValueError("budget must be finite and positive")
    samples, injected = generate_realistic_waveform(channels, duration, fs)
    with _float32_range("waveform or detection threshold"):
        packet, stats = codec.compress(samples)
    rms, peak, detected = check_packet(
        samples, packet, threshold_sigma=codec.threshold_sigma, backend=codec.backend
    )
    frames = samples.shape[0]
    energy = float(np.einsum("ij,ij->", samples, samples, dtype=np.float64))
    clock = Fraction(str(fs))
    mbps = len(packet) * 8 * clock / (frames * 1_000_000)
    sections = stats.spike_bytes + stats.snippet_bytes + stats.background_bytes
    return {
        "backend": codec.effective_backend,
        "native_scope": codec.native_scope,
        "channels": channels,
        "frames": frames,
        "sample_rate_hz": fs,
        "duration_s": float(frames / clock),
        "float32_bytes": samples.nbytes,
        "input_sha256": sha256(np.ascontiguousarray(samples, dtype="<f4")).hexdigest(),
        "packed_10bit_mbps": float(channels * clock * 10 / 1_000_000),
        "reference_16bit_bytes": stats.original_bytes,
        "reference_16bit_mbps": float(channels * clock * 16 / 1_000_000),
        "ratio_16bit": stats.compression_ratio,
        "packet_bytes": len(packet),
        "packet_sha256": sha256(packet).hexdigest(),
        "event_bytes": stats.spike_bytes,
        "snippet_bytes": stats.snippet_bytes,
        "background_bytes": stats.background_bytes,
        "framing_bytes": len(packet) - sections,
        "threshold_sigma": codec.threshold_sigma,
        "quantize_bits": codec.quantize_bits,
        "templates": stats.n_templates,
        "injected_pulses": injected,
        "verified_detections": detected,
        "input_rms_uv": math.sqrt(energy / samples.size),
        "rmse_uv": rms,
        "peak_error_uv": peak,
        "payload_mbps": float(mbps),
        "budget_mbps": budget_mbps,
        "fits_budget": mbps <= Fraction(str(budget_mbps)),
    }


def main(argv: Sequence[str] | None = None) -> None:
    """Print the full-mode packet report or exit with a command-line error.

    Parameters
    ----------
    argv : Sequence[str] | None, default=None
        Options without the script name. By default read the command line.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channels", type=int, default=128, help="Simultaneous channels")
    parser.add_argument("--duration", type=float, default=1.0, help="Requested seconds")
    parser.add_argument("--fs", type=float, default=20000.0, help="Sampling rate in Hz")
    parser.add_argument("--quantize", type=int, default=4, help="Background bits (1 to 8)")
    parser.add_argument("--threshold", type=float, default=4.5, help="Detection threshold in sigma")
    parser.add_argument("--backend", choices=("auto", "python", "rust"), default="auto")
    parser.add_argument("--budget-mbps", type=float, default=15.0, help="Payload budget in Mbit/s")
    parser.add_argument("--json", action="store_true", help="Write the report as one JSON object")
    args = parser.parse_args(argv)
    try:
        codec = WaveformCodec(
            mode="full",
            backend=args.backend,
            threshold_sigma=args.threshold,
            snippet_samples=_SNIPPET,
            max_templates=16,
            quantize_bits=args.quantize,
        )
        report = _measure(codec, args.channels, args.duration, args.fs, args.budget_mbps)
    except (ValueError, OverflowError) as exc:
        parser.error(str(exc))

    if args.json:
        print(json.dumps(report, allow_nan=False))
        return
    print(
        "Synthetic recording, full mode, {backend} (native scope {native_scope})\n"
        "{frames} frames, {channels} channels, {sample_rate_hz} Hz, {duration_s} s\n"
        "Input in memory (float32)  {float32_bytes} bytes\n"
        "Packed 10-bit reference    {packed_10bit_mbps} Mbit/s\n"
        "16-bit reference           {reference_16bit_bytes} bytes, {reference_16bit_mbps} Mbit/s\n"
        "Complete packet            {packet_bytes} bytes, {ratio_16bit:.4f}x against 16 bits\n"
        "Threshold {threshold_sigma} sigma, background {quantize_bits} bits\n"
        "Events {event_bytes} B, snippets {snippet_bytes} B, background {background_bytes} B, "
        "framing {framing_bytes} B\n"
        "Injected pulses {injected_pulses}, verified detections {verified_detections}, "
        "templates {templates}\n"
        "Lossy reconstruction, input RMS {input_rms_uv:.4f} uV, "
        "RMS error {rmse_uv:.4f} uV, peak error {peak_error_uv:.4f} uV\n"
        "Packet rate {payload_mbps} Mbit/s, budget {budget_mbps} Mbit/s\n"
        "Fits payload budget (excluding transport overhead)  {fits_budget}".format_map(report)
    )


if __name__ == "__main__":
    main()
