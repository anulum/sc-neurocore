# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — BCI Studio

"""BCI Studio orchestrator for real-time closed-loop brain-computer interfaces.

The pipeline extracts spikes from electrophysiology samples, preserves the
binary mask with run-length coding and uses the mask for decoding and online
learning. It also supports FPGA feedback serialisation and latency profiling.
"""

from __future__ import annotations

import struct
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List

import numpy as np
import numpy.typing as npt


@dataclass
class SessionMetrics:
    """Track frame counts, spike counts, adaptations and latency for a BCI session."""

    total_frames: int = 0
    total_spikes: int = 0
    latency_history: List[float] = field(default_factory=list)
    adaptation_events: int = 0

    @property
    def mean_latency_ms(self) -> float:
        """Return the mean frame latency in milliseconds, or zero before the first frame."""
        return float(np.mean(self.latency_history)) if self.latency_history else 0.0

    @property
    def p95_latency_ms(self) -> float:
        """Return the 95th percentile of session latency in milliseconds, or zero if empty."""
        return float(np.percentile(self.latency_history, 95)) if self.latency_history else 0.0

    @property
    def spike_rate(self) -> float:
        """Return the mean number of spikes per frame, or zero before the first frame."""
        return self.total_spikes / max(1, self.total_frames)

    def summary(self) -> str:
        """Summarise frame counts, firing rate, latency and adaptations for this session."""
        return (
            f"Frames: {self.total_frames}, "
            f"Spikes: {self.total_spikes}, "
            f"Rate: {self.spike_rate:.2f}/frame, "
            f"Latency: {self.mean_latency_ms:.3f} ms (p95={self.p95_latency_ms:.3f} ms), "
            f"Adaptations: {self.adaptation_events}"
        )


class SpikeCodec:
    """Preserve a one-dimensional binary train with legacy BCI run-length coding."""

    def encode(self, spikes: npt.ArrayLike) -> bytes:
        """Encode binary samples without rounding or masking their values.

        Parameters
        ----------
        spikes : npt.ArrayLike
            One-dimensional boolean or real numeric array, or a list, of zeros and ones.

        Returns
        -------
        bytes
            Empty bytes for an empty train. Otherwise a little-endian uint32
            sample count followed by pairs of unsigned value and count bytes.

        Raises
        ------
        ValueError
            If samples are masked, nonbinary or outside the format limits,
            or if the train has more than one dimension.
        """
        samples = np.asanyarray(spikes)
        if samples.ndim != 1 or samples.size > 0xFFFFFFFF or samples.dtype.kind not in "buif":
            raise ValueError("legacy RLE requires a one-dimensional binary train")
        if not samples.size:
            return b""
        if np.ma.is_masked(samples):
            raise ValueError("legacy RLE cannot represent masked samples")
        if not np.all((samples == 0) | (samples == 1)):
            raise ValueError("legacy RLE requires binary values")
        data = bytearray(struct.pack("<I", samples.size))
        values = iter(samples.astype(np.uint8, copy=False).tobytes())
        current = next(values)
        count = 1
        for value in values:
            if value == current and count < 255:
                count += 1
            else:
                data.append(current)
                data.append(count)
                current, count = value, 1
        data.append(current)
        data.append(count)
        return bytes(data)

    def decode(self, data: bytes) -> np.ndarray[Any, Any]:
        """Validate complete runs before expanding the spike train.

        Parameters
        ----------
        data : bytes
            Legacy BCI run-length bytes.

        Returns
        -------
        np.ndarray[Any, Any]
            A one-dimensional uint8 array. Inputs shorter than four bytes
            retain the historical empty result.

        Raises
        ------
        ValueError
            If a complete header precedes a partial or invalid run, or the
            counts do not add up to the declared length.
        """
        if len(data) < 4:
            return np.array([], dtype=np.uint8)
        total = struct.unpack_from("<I", data)[0]
        if len(data) % 2:
            raise ValueError("truncated legacy RLE run")
        runs = np.frombuffer(data, dtype=np.uint8, offset=4)
        values, counts = runs[::2], runs[1::2]
        if np.any(values > 1) or np.any(counts == 0):
            raise ValueError("invalid legacy RLE run")
        if int(counts.sum(dtype=np.uint64)) != total:
            raise ValueError("legacy RLE runs do not match the declared length")
        return np.repeat(values, counts)

    def compression_ratio(self, original: np.ndarray[Any, Any]) -> float:
        """Return compression ratio (original_bytes / compressed_bytes)."""
        compressed = self.encode(original)
        if len(compressed) == 0:
            return 1.0
        return len(original) / len(compressed)


class OnlineLearner:
    """Local STDP-inspired weight update rule (pure Python fallback)."""

    def __init__(
        self,
        num_weights: int,
        lr: float = 0.01,
        decay: float = 0.999,
    ) -> None:
        self.weights = np.ones(num_weights, dtype=np.float32)
        self.lr = lr
        self.decay = decay
        self.updates = 0

    def step(
        self,
        spikes: np.ndarray[Any, Any],
        reward: float,
    ) -> np.ndarray[Any, Any]:
        """Apply reward-modulated STDP update.

        Spikes that contributed to a positive reward get potentiated;
        non-spiking channels get depressed toward baseline.
        """
        self.weights *= self.decay

        spike_mask = spikes.astype(bool)
        self.weights[spike_mask] += self.lr * reward
        self.weights[~spike_mask] -= self.lr * reward * 0.1

        np.clip(self.weights, 0.01, 10.0, out=self.weights)
        self.updates += 1
        return self.weights


class FPGAFeedbackController:
    """Serializes BCI commands for DMA push to FPGA feedback register."""

    COMMAND_NOP = 0
    COMMAND_STIM = 1
    COMMAND_INHIBIT = 2

    def serialize(
        self,
        command: int,
        channel: int = 0,
        amplitude: float = 1.0,
        timestamp_us: float = 0.0,
    ) -> bytes:
        """Pack a feedback command into a 16-byte DMA-aligned struct.

        Layout: [cmd:u8, chan:u16, amp:f32, ts:f64, pad:1]
        """
        return struct.pack("<BHfdx", command, channel, amplitude, timestamp_us)

    def deserialize(self, data: bytes) -> Dict[str, float]:
        """Unpack a feedback command."""
        cmd, chan, amp, ts = struct.unpack("<BHfdx", data[:16])
        return {"command": cmd, "channel": chan, "amplitude": amp, "timestamp_us": ts}


class LatencyProfiler:
    """Rolling window latency tracker with percentile reporting."""

    def __init__(self, window_size: int = 1000) -> None:
        self.window: deque[float] = deque(maxlen=window_size)

    def record(self, latency_ms: float) -> None:
        """Append a frame latency in milliseconds to the rolling window."""
        self.window.append(latency_ms)

    @property
    def mean(self) -> float:
        """Return the rolling mean latency in milliseconds, or zero for an empty window."""
        return float(np.mean(list(self.window))) if self.window else 0.0

    @property
    def p50(self) -> float:
        """Return the median latency in milliseconds, or zero for an empty window."""
        return float(np.percentile(list(self.window), 50)) if self.window else 0.0

    @property
    def p95(self) -> float:
        """Return the 95th percentile latency in milliseconds, or zero for an empty window."""
        return float(np.percentile(list(self.window), 95)) if self.window else 0.0

    @property
    def p99(self) -> float:
        """Return the 99th percentile latency in milliseconds, or zero for an empty window."""
        return float(np.percentile(list(self.window), 99)) if self.window else 0.0

    @property
    def budget_met(self) -> bool:
        """True if p95 latency is under 10 ms BCI hard real-time target."""
        return self.p95 < 10.0


class BCIStudio:
    """End-to-end BCI closed-loop orchestrator."""

    def __init__(
        self,
        channels: int = 1024,
        lr: float = 0.01,
    ) -> None:
        self.channels = channels
        self.codec = SpikeCodec()
        self.learner = OnlineLearner(channels, lr=lr)
        self.feedback = FPGAFeedbackController()
        self.profiler = LatencyProfiler()
        self.metrics = SessionMetrics()
        self._running = False

    def start_session(self) -> None:
        """Start a session with fresh metrics and retain the learned weights."""
        self._running = True
        self.metrics = SessionMetrics()

    def stop_session(self) -> SessionMetrics:
        """Stop the session and return its accumulated metrics."""
        self._running = False
        return self.metrics

    def process_frame(
        self,
        raw_ephys: np.ndarray[Any, Any],
        reward: float = 0.0,
    ) -> Dict[str, float]:
        """Extract spikes and update the session from a complete frame.

        Parameters
        ----------
        raw_ephys : np.ndarray[Any, Any]
            One finite, unmasked sample per channel.
        reward : float, default=0.0
            Feedback for the online learner.

        Returns
        -------
        Dict[str, float]
            Command, latency, spike count, compression ratio, weight change
            and feedback packet size.

        Raises
        ------
        ValueError
            If a sample is masked or nonfinite. The session stays unchanged.
        """
        t0 = time.perf_counter()

        # Differencing with a prepended zero can discard a NumPy mask.
        if np.ma.is_masked(raw_ephys) or not np.isfinite(raw_ephys).all():
            raise ValueError("BCI frames require finite, unmasked samples")

        # Spike extraction (threshold on diff)
        spikes = (np.abs(np.diff(raw_ephys, prepend=0)) > 0.5).astype(np.uint8)

        # Compression (for telemetry/logging)
        compressed = self.codec.encode(spikes)
        comp_ratio = len(raw_ephys) / max(1, len(compressed))

        # SC decode: weighted vote
        total_voltage = float(np.dot(spikes, self.learner.weights))

        # Online learning
        old_weights = self.learner.weights.copy()
        self.learner.step(spikes, reward)
        weight_delta = float(np.sum(np.abs(self.learner.weights - old_weights)))
        if weight_delta > 0.01 * self.channels:
            self.metrics.adaptation_events += 1

        # Command decision
        command = (
            FPGAFeedbackController.COMMAND_STIM
            if total_voltage > self.channels * 0.1
            else FPGAFeedbackController.COMMAND_NOP
        )

        # Feedback serialisation
        feedback_packet = self.feedback.serialize(
            command, channel=0, amplitude=min(total_voltage / self.channels, 1.0)
        )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        self.profiler.record(latency_ms)

        # Update session metrics
        n_spikes = int(np.sum(spikes))
        self.metrics.total_frames += 1
        self.metrics.total_spikes += n_spikes
        self.metrics.latency_history.append(latency_ms)

        return {
            "command": command,
            "latency_ms": latency_ms,
            "spikes": n_spikes,
            "compression_ratio": comp_ratio,
            "weight_delta": weight_delta,
            "feedback_bytes": len(feedback_packet),
        }
