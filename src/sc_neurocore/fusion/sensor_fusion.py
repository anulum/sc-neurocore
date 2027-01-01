# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — In-Sensor Multi-Modal Event Fusion

"""Multi-modal event fusion primitives for SC-domain sensor processing.

Fuses heterogeneous event streams (DVS, tactile, cochlea, proprioceptive)
using SC-domain cross-modal attention kernels with on-the-fly bitstream
decorrelation.  All operations use stochastic computing arithmetic
(AND = multiply, MUX = scaled add) for sub-milliwatt fusion on FPGA.
"""

from __future__ import annotations

import time
import zlib
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Tuple

import numpy as np
import scipy.stats.qmc as qmc

from sc_neurocore.core.sc_correlation import estimate_scc


class SensorModality(Enum):
    """Enumeration of the supported sensor modalities."""

    DVS = "dvs"
    TACTILE = "tactile"
    COCHLEA = "cochlea"
    PROPRIOCEPTIVE = "proprioceptive"
    CUSTOM = "custom"


@dataclass
class EventStream:
    """Timestamped event stream from a single sensor modality."""

    modality: SensorModality
    timestamps: np.ndarray[Any, Any]  # microsecond timestamps
    addresses: np.ndarray[Any, Any]  # spatial/channel addresses
    polarities: np.ndarray[Any, Any]  # +1 / -1 for ON/OFF events
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def num_events(self) -> int:
        """Return the number of events in the stream."""
        return len(self.timestamps)

    @property
    def duration_us(self) -> float:
        """Return the stream duration in microseconds."""
        if self.num_events < 2:
            return 0.0
        return float(self.timestamps[-1] - self.timestamps[0])

    @property
    def event_rate(self) -> float:
        """Return the mean event rate in events per second."""
        dur = self.duration_us
        return self.num_events / (dur * 1e-6) if dur > 0 else 0.0

    def to_bitstream(self, length: int, num_channels: int) -> np.ndarray[Any, Any]:
        """Convert event stream to SC bitstream matrix (channels × length)."""
        bs = np.zeros((num_channels, length), dtype=np.uint8)
        if self.num_events == 0:
            return bs
        dur = max(1.0, self.duration_us)
        t0 = float(self.timestamps[0])
        for i in range(self.num_events):
            ch = int(self.addresses[i]) % num_channels
            pos = int((float(self.timestamps[i]) - t0) / dur * (length - 1))
            pos = max(0, min(length - 1, pos))
            if self.polarities[i] > 0:
                bs[ch, pos] = 1
        return bs


class BitstreamDecorrelator:
    """Breaks the correlation between bitstreams and keeps what each of them says.

    The value of a stream is its share of ones. Every stream gets its own order of the bits,
    the same for all its channels, so the ones of each channel stay and meet the ones of
    another stream by chance: the AND of two streams has the product of their shares.

    Parameters
    ----------
    seed : int, default=44257
        Seed of the orders.
    """

    def __init__(self, seed: int = 0xACE1):
        self._base_seed = seed

    def decorrelate(
        self,
        streams: List[np.ndarray[Any, Any]],
        method: str = "lfsr",
    ) -> List[np.ndarray[Any, Any]]:
        """Give each stream an order of its own.

        Parameters
        ----------
        streams : List[np.ndarray[Any, Any]]
            Bitstreams with time as the last axis. They may differ in shape.
        method : str, default="lfsr"
            ``"lfsr"`` takes pseudo-random orders, ``"sobol"`` the order of one Sobol dimension
            for each stream, which spreads the ones more evenly.

        Returns
        -------
        List[np.ndarray[Any, Any]]
            The reordered streams as bytes, each channel with as many ones as before.
        """
        orders = self._orders([stream.shape[-1] for stream in streams], method)
        return [
            stream[..., order].astype(np.uint8)
            for stream, order in zip(streams, orders, strict=True)
        ]

    def _orders(self, lengths: List[int], method: str) -> List[np.ndarray[Any, Any]]:
        """Return one order of the bits for each stream."""
        seed = self._base_seed & 0xFFFFFFFF
        if method == "lfsr":
            return [np.random.default_rng([seed, i]).permutation(n) for i, n in enumerate(lengths)]
        if method != "sobol":
            raise ValueError(f"method must be 'lfsr' or 'sobol', got {method!r}")
        if not lengths:
            return []
        # SciPy still accepts seed, though its signatures name only rng.
        seeded: Dict[str, Any] = {"seed": seed}
        exponent = max(max(lengths) - 1, 0).bit_length()
        points = qmc.Sobol(d=len(lengths), **seeded).random_base2(exponent)
        return [np.argsort(points[:n, i], kind="stable") for i, n in enumerate(lengths)]

    def measure_scc(self, a: np.ndarray[Any, Any], b: np.ndarray[Any, Any]) -> float:
        """Compute the stochastic cross-correlation between two bitstreams.

        Parameters
        ----------
        a : np.ndarray[Any, Any]
            Stream of zeros and ones in any shape.
        b : np.ndarray[Any, Any]
            Second stream, with the same number of elements.

        Returns
        -------
        float
            The correlation in [-1, 1]; 0.0 where it is not defined, as for a
            stream of equal bits.

        Raises
        ------
        ValueError
            If a stream is empty or holds a value other than 0 or 1, or if the
            streams differ in the number of their elements.
        """
        return estimate_scc(np.ravel(a), np.ravel(b))


class CrossModalAttention:
    """SC-domain cross-modal attention kernel.

    Implements query-key-value attention using stochastic arithmetic:
      - Q·K similarity: SC-AND (bitwise AND = multiplication)
      - Weighted V: SC-MUX (bitwise multiplexer = scaled addition)
    """

    def __init__(self, num_channels: int, seed: int = 42):
        self.num_channels = num_channels
        rng = np.random.default_rng(seed)
        self.W_q = rng.integers(0, 2, (num_channels, num_channels), dtype=np.uint8)
        self.W_k = rng.integers(0, 2, (num_channels, num_channels), dtype=np.uint8)
        self.W_v = rng.integers(0, 2, (num_channels, num_channels), dtype=np.uint8)

    def _sc_and(self, a: np.ndarray[Any, Any], b: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        result: np.ndarray[Any, Any] = (a & b).astype(np.uint8)
        return result

    def _sc_mux(
        self, a: np.ndarray[Any, Any], b: np.ndarray[Any, Any], sel: np.ndarray[Any, Any]
    ) -> np.ndarray[Any, Any]:
        result: np.ndarray[Any, Any] = ((a & sel) | (b & ~sel & 1)).astype(np.uint8)
        return result

    def attend(
        self,
        query_stream: np.ndarray[Any, Any],
        key_stream: np.ndarray[Any, Any],
        value_stream: np.ndarray[Any, Any],
    ) -> np.ndarray[Any, Any]:
        """Compute cross-modal attention in SC domain.

        All inputs are (channels × bitstream_length).
        Returns attended value stream of same shape.
        """
        q = self._project(query_stream, self.W_q)
        k = self._project(key_stream, self.W_k)
        v = self._project(value_stream, self.W_v)

        similarity = self._sc_and(q, k)
        attended = self._sc_mux(v, np.zeros_like(v, dtype=np.uint8), similarity)
        return attended

    def _project(
        self, stream: np.ndarray[Any, Any], weights: np.ndarray[Any, Any]
    ) -> np.ndarray[Any, Any]:
        ch, length = stream.shape
        result = np.zeros_like(stream, dtype=np.uint8)
        for c in range(ch):
            for c2 in range(ch):
                if weights[c, c2]:
                    result[c] |= stream[c2]
        return result


@dataclass
class FusionMetrics:
    """Metrics from a sensor fusion pass."""

    num_streams: int = 0
    total_events: int = 0
    fused_popcount: int = 0
    cross_modal_scc: float = 0.0
    latency_us: float = 0.0


class SensorFusionLayer:
    """Multi-stream sensor fusion with per-modality weighting."""

    def __init__(
        self,
        num_channels: int = 64,
        bitstream_length: int = 256,
        seed: int = 42,
    ):
        self.num_channels = num_channels
        self.bitstream_length = bitstream_length
        self.attention = CrossModalAttention(num_channels, seed)
        self.decorrelator = BitstreamDecorrelator(seed)
        self._modality_weights: Dict[SensorModality, float] = {}

    def set_weight(self, modality: SensorModality, weight: float) -> None:
        """Set the fusion weight for a modality, clipped to ``[0, 1]``."""
        self._modality_weights[modality] = max(0.0, min(1.0, weight))

    def fuse(
        self,
        streams: List[EventStream],
        use_attention: bool = True,
    ) -> Tuple[np.ndarray[Any, Any], FusionMetrics]:
        """Fuse multiple event streams into a single SC bitstream.

        Returns (fused_bitstream, metrics).
        """
        t0 = time.perf_counter()

        bitstreams = []
        for s in streams:
            bs = s.to_bitstream(self.bitstream_length, self.num_channels)
            w = self._modality_weights.get(s.modality, 1.0)
            if w < 1.0:
                mask = (
                    np.random.default_rng(zlib.crc32(s.modality.value.encode())).random(bs.shape)
                    < w
                ).astype(np.uint8)
                bs = bs & mask
            bitstreams.append(bs)

        if not bitstreams:
            empty = np.zeros((self.num_channels, self.bitstream_length), dtype=np.uint8)
            return empty, FusionMetrics()

        decorrelated = self.decorrelator.decorrelate(bitstreams)

        if use_attention and len(decorrelated) >= 2:
            fused = decorrelated[0].copy()
            for i in range(1, len(decorrelated)):
                fused = self.attention.attend(fused, decorrelated[i], decorrelated[i])
        else:
            fused = decorrelated[0].copy()
            for bs in decorrelated[1:]:
                fused = (fused | bs).astype(np.uint8)

        cross_scc = 0.0
        if len(decorrelated) >= 2:
            cross_scc = self.decorrelator.measure_scc(
                decorrelated[0].flatten(), decorrelated[1].flatten()
            )

        elapsed = (time.perf_counter() - t0) * 1e6

        metrics = FusionMetrics(
            num_streams=len(streams),
            total_events=sum(s.num_events for s in streams),
            fused_popcount=int(np.sum(fused)),
            cross_modal_scc=cross_scc,
            latency_us=elapsed,
        )

        return fused, metrics


# ── Hyperdimensional / VSA Cross-Modal Binding ──────────────────────


class HDCBinding:
    """Hyperdimensional computing for cross-modal representation binding.

    Uses binary hypervectors for modality-independent representation.
    Binding: XOR (permutation-invariant association).
    Bundling: majority vote (superposition).
    """

    def __init__(self, dim: int = 1024, seed: int = 42):
        self.dim = dim
        self.seed = seed
        self._codebooks: Dict[str, np.ndarray[Any, Any]] = {}

    def get_hypervector(self, key: str) -> np.ndarray[Any, Any]:
        """Return the random hypervector of a key.

        Parameters
        ----------
        key : str
            Any name.

        Returns
        -------
        np.ndarray[Any, Any]
            Zeros and ones that depend on the seed and the key alone.
        """
        if key not in self._codebooks:
            rng = np.random.default_rng([self.seed & 0xFFFFFFFF, zlib.crc32(key.encode())])
            self._codebooks[key] = rng.integers(0, 2, self.dim, dtype=np.uint8)
        return self._codebooks[key]

    def bind(self, a: np.ndarray[Any, Any], b: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """XOR binding: associate two representations."""
        bound: np.ndarray[Any, Any] = np.bitwise_xor(a, b).astype(np.uint8)
        return bound

    def bundle(self, vectors: List[np.ndarray[Any, Any]]) -> np.ndarray[Any, Any]:
        """Majority-vote bundling: superpose multiple vectors."""
        if not vectors:
            return np.zeros(self.dim, dtype=np.uint8)
        stacked = np.stack(vectors).astype(np.int32)
        majority: np.ndarray[Any, Any] = (np.sum(stacked, axis=0) > len(vectors) / 2).astype(
            np.uint8
        )
        return majority

    def similarity(self, a: np.ndarray[Any, Any], b: np.ndarray[Any, Any]) -> float:
        """Cosine-like similarity via Hamming distance."""
        matches = np.sum(a == b)
        return float(matches / len(a))

    def encode_stream(self, stream: EventStream, num_channels: int = 64) -> np.ndarray[Any, Any]:
        """Encode an event stream as a single hypervector.

        An event is the hypervector of its channel, rotated by its place in time. The majority
        of all events, bound to the modality, is the code of the stream, so streams with many
        events in common have similar codes.

        Parameters
        ----------
        stream : EventStream
            The events.
        num_channels : int, default=64
            Channels of the sensor.

        Returns
        -------
        np.ndarray[Any, Any]
            Zeros and ones. A stream without events gives the vector of its modality.
        """
        bits = stream.to_bitstream(min(self.dim, 256), num_channels)
        votes = np.zeros(self.dim, dtype=np.int64)
        for channel in np.flatnonzero(bits.any(axis=1)):
            code = self.get_hypervector(f"channel {channel}")
            for place in np.flatnonzero(bits[channel]):
                votes += np.roll(code, place)
        events = int(bits.sum())
        if events and events % 2 == 0:  # an extra vote, so that no majority ends in a tie
            votes += self.get_hypervector("tie")
        majority = (votes > events / 2).astype(np.uint8)
        return self.bind(self.get_hypervector(stream.modality.value), majority)


# ── Per-Modality Sensor Adapters ────────────────────────────────────


class DVSAdapter:
    """Adapter for Dynamic Vision Sensor (event camera)."""

    @staticmethod
    def encode_events(
        timestamps: np.ndarray[Any, Any],
        x: np.ndarray[Any, Any],
        y: np.ndarray[Any, Any],
        polarities: np.ndarray[Any, Any],
        resolution: Tuple[int, int] = (128, 128),
    ) -> EventStream:
        """Encode DVS camera events into an EventStream of AER addresses.

        The address of an event is its row times the width plus its column.

        Parameters
        ----------
        timestamps : np.ndarray[Any, Any]
            Time of each event in microseconds.
        x : np.ndarray[Any, Any]
            Column of each event, counted from 0.
        y : np.ndarray[Any, Any]
            Row of each event, counted from 0.
        polarities : np.ndarray[Any, Any]
            Polarity of each event.
        resolution : Tuple[int, int], default=(128, 128)
            Width and height of the sensor in pixels.

        Returns
        -------
        EventStream
            The events of modality ``DVS`` with their addresses.

        Raises
        ------
        ValueError
            If a column or a row is no whole number or lies outside the sensor.
        """
        width, height = resolution
        whole = (x == np.floor(x)) & (y == np.floor(y))
        inside = whole & (x >= 0) & (x < width) & (y >= 0) & (y < height)
        if not inside.all():
            first = int(np.argmin(inside))
            raise ValueError(
                f"event {first} at x={x[first]}, y={y[first]} is no pixel of the "
                f"{width} x {height} sensor"
            )
        addresses = y.astype(np.int64) * width + x.astype(np.int64)
        return EventStream(
            modality=SensorModality.DVS,
            timestamps=timestamps,
            addresses=addresses,
            polarities=polarities,
            metadata={"resolution": resolution},
        )


class CochleaAdapter:
    """Adapter for silicon cochlea (frequency-to-channel mapping)."""

    def __init__(
        self, num_channels: int = 64, freq_min_hz: float = 20.0, freq_max_hz: float = 20000.0
    ):
        self.num_channels = num_channels
        self.freq_min = freq_min_hz
        self.freq_max = freq_max_hz

    def freq_to_channel(self, freq_hz: float) -> int:
        """Log-scale frequency to channel mapping (tonotopic)."""
        if freq_hz <= self.freq_min:
            return 0
        if freq_hz >= self.freq_max:
            return self.num_channels - 1
        log_pos = (np.log2(freq_hz) - np.log2(self.freq_min)) / (
            np.log2(self.freq_max) - np.log2(self.freq_min)
        )
        return int(log_pos * (self.num_channels - 1))

    def encode_spikes(
        self, timestamps: np.ndarray[Any, Any], frequencies: np.ndarray[Any, Any]
    ) -> EventStream:
        """Encode cochlear spike timestamps and frequencies into an EventStream."""
        channels = np.array([self.freq_to_channel(f) for f in frequencies])
        return EventStream(
            modality=SensorModality.COCHLEA,
            timestamps=timestamps,
            addresses=channels,
            polarities=np.ones(len(timestamps), dtype=np.int8),
            metadata={"freq_range": (self.freq_min, self.freq_max)},
        )


class TactileAdapter:
    """Adapter for e-skin / tactile sensor arrays."""

    @staticmethod
    def encode_pressure(
        timestamps: np.ndarray[Any, Any],
        taxel_ids: np.ndarray[Any, Any],
        pressures: np.ndarray[Any, Any],
        threshold: float = 0.1,
    ) -> EventStream:
        """Convert pressure readings to ON/OFF events."""
        polarities = np.where(pressures > threshold, 1, -1).astype(np.int8)
        return EventStream(
            modality=SensorModality.TACTILE,
            timestamps=timestamps,
            addresses=taxel_ids,
            polarities=polarities,
            metadata={"threshold": threshold},
        )


class IMUAdapter:
    """Adapter for IMU / proprioceptive streams."""

    @staticmethod
    def encode_angular_rate(
        timestamps: np.ndarray[Any, Any],
        axis_id: np.ndarray[Any, Any],
        rates_dps: np.ndarray[Any, Any],
        deadzone_dps: float = 5.0,
    ) -> EventStream:
        """Convert angular rate to events (above deadzone)."""
        polarities = np.where(rates_dps > 0, 1, -1).astype(np.int8)
        mask = np.abs(rates_dps) > deadzone_dps
        return EventStream(
            modality=SensorModality.PROPRIOCEPTIVE,
            timestamps=timestamps[mask],
            addresses=axis_id[mask],
            polarities=polarities[mask],
            metadata={"deadzone_dps": deadzone_dps},
        )


# ── Temporal Alignment ──────────────────────────────────────────────


class TemporalAligner:
    """Aligns heterogeneous event streams to a common time window."""

    def __init__(self, window_us: float = 1000.0):
        if not window_us > 0.0:
            raise ValueError(f"window_us must be positive, got {window_us}")
        self.window_us = window_us

    def align(self, streams: List[EventStream]) -> List[EventStream]:
        """Cut all streams to the time that they have in common.

        Parameters
        ----------
        streams : List[EventStream]
            Streams with rising timestamps of one clock. An empty one has no say.

        Returns
        -------
        List[EventStream]
            The cut streams, or the given ones when they have no time in common.
        """
        active = [s for s in streams if s.num_events > 0]
        if not active:
            return streams
        t_min = max(float(s.timestamps[0]) for s in active)
        t_max = min(float(s.timestamps[-1]) for s in active)
        if t_min >= t_max:
            return streams

        aligned = []
        for s in streams:
            mask = (s.timestamps >= t_min) & (s.timestamps <= t_max)
            aligned.append(
                EventStream(
                    modality=s.modality,
                    timestamps=s.timestamps[mask],
                    addresses=s.addresses[mask],
                    polarities=s.polarities[mask],
                    metadata=s.metadata,
                )
            )
        return aligned

    def slice_windows(self, stream: EventStream) -> List[EventStream]:
        """Slice a stream into fixed-width time windows.

        Parameters
        ----------
        stream : EventStream
            Events with rising timestamps.

        Returns
        -------
        List[EventStream]
            One stream for each window that holds events, counted from the first event. Every
            event is in exactly one of them.
        """
        if stream.num_events < 2:
            return [stream]
        place = np.floor((stream.timestamps - stream.timestamps[0]) / self.window_us)
        return [
            EventStream(
                modality=stream.modality,
                timestamps=stream.timestamps[mask],
                addresses=stream.addresses[mask],
                polarities=stream.polarities[mask],
                metadata=stream.metadata,
            )
            for mask in (place == window for window in np.unique(place))
        ]


# ── Fusion Verilog Emitter ──────────────────────────────────────────


_FUSION_MODULE = """\
// SC-NeuroCore — Auto-Generated Multi-Modal Fusion
// Streams: {streams}, Bitstream: {width}b
// The answer to a word follows two clock cycles after it. The word of stream 0 stands in the
// lowest bits of aer_data_in.

module {name} #(
    parameter STREAMS      = {streams},
    parameter BITSTREAM_W  = {width}
)(
    input  logic clk,
    input  logic rst_n,
    input  logic [STREAMS-1:0]     aer_valid_in,
    input  logic [STREAMS*BITSTREAM_W-1:0] aer_data_in,
    output logic                   aer_valid_out,
    output logic [BITSTREAM_W-1:0] fused_data_out
);

    // LFSR decorrelation: every stream is rotated by an amount of its own, which keeps
    // its ones and breaks their match with the ones of another stream.
    logic [15:0] lfsr [0:STREAMS-1];
    logic [BITSTREAM_W-1:0] decorr [0:STREAMS-1];
    logic [STREAMS-1:0] valid_q;
    logic [BITSTREAM_W-1:0] fused;

    integer i;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (i = 0; i < STREAMS; i = i + 1) begin
                lfsr[i] <= 16'hACE1 + i[15:0];
                decorr[i] <= '0;
            end
            valid_q <= '0;
        end else begin
            for (i = 0; i < STREAMS; i = i + 1) begin
                lfsr[i] <= {{lfsr[i][14:0], lfsr[i][15] ^ lfsr[i][13] ^ lfsr[i][12] ^ lfsr[i][10]}};
                decorr[i] <= aer_valid_in[i]
                    ? BITSTREAM_W'({{2{{aer_data_in[i*BITSTREAM_W +: BITSTREAM_W]}}}} >> (lfsr[i] % BITSTREAM_W))
                    : '0;
            end
            valid_q <= aer_valid_in;
        end
    end

    // {comment}
    integer k;
    always_comb begin
        fused = decorr[0];
        for (k = 1; k < STREAMS; k = k + 1) fused = fused {operator} decorr[k];
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            aer_valid_out <= 1'b0;
            fused_data_out <= '0;
        end else begin
            aer_valid_out <= {operator}valid_q;
            fused_data_out <= fused;
        end
    end

endmodule
"""


class FusionVerilogEmitter:
    """Generates SystemVerilog for configurable multi-modal fusion."""

    @staticmethod
    def emit(
        module_name: str = "sc_multimodal_fusion",
        num_streams: int = 4,
        bitstream_width: int = 16,
        use_attention: bool = True,
    ) -> str:
        """Emit configurable multi-modal fusion SystemVerilog as a string.

        Parameters
        ----------
        module_name : str, default="sc_multimodal_fusion"
            Name of the module.
        num_streams : int, default=4
            Number of sensors, at least one.
        bitstream_width : int, default=16
            Bits of one word, at least two.
        use_attention : bool, default=True
            Whether a word needs every sensor and is the AND of all words, the product of their
            shares of ones. Otherwise it is the OR of the words that are valid.

        Returns
        -------
        str
            The module. Its answer to a word follows two clock cycles after it.

        Raises
        ------
        ValueError
            If there is no stream or a word is shorter than two bits.
        """
        if num_streams < 1 or bitstream_width < 2:
            raise ValueError(
                "num_streams must be at least 1 and bitstream_width at least 2, "
                f"got {num_streams} and {bitstream_width}"
            )
        return _FUSION_MODULE.format(
            name=module_name,
            streams=num_streams,
            width=bitstream_width,
            operator="&" if use_attention else "|",
            comment=(
                "Cross-modal attention (SC-AND coincidence)"
                if use_attention
                else "Simple OR fusion"
            ),
        )


# ── Energy Estimator ────────────────────────────────────────────────


@dataclass
class FusionEnergyEstimate:
    """Energy and power estimate of the fusion of one bitstream.

    Attributes
    ----------
    decorrelation_uw : float, default=0.0
        Power of the shift registers in microwatts.
    attention_uw : float, default=0.0
        Power of the attention in microwatts.
    routing_uw : float, default=0.0
        Power of the event routing in microwatts.
    total_uw : float, default=0.0
        Sum of the three.
    total_fj : float, default=0.0
        Energy of one inference in femtojoules.
    """

    decorrelation_uw: float = 0.0
    attention_uw: float = 0.0
    routing_uw: float = 0.0
    total_uw: float = 0.0
    total_fj: float = 0.0

    @property
    def total_mw(self) -> float:
        """Return the total estimated power in milliwatts."""
        return self.total_uw / 1000.0


class FusionEnergyEstimator:
    """Estimates per-inference energy for SC fusion on FPGA.

    The energy of a switch is a rough figure of 0.5 fJ at 7 nm, in proportion to the node and to
    the square of the supply voltage.

    Parameters
    ----------
    tech_node_nm : int, default=28
        Feature size of the process in nanometres.
    vdd_v : float, default=0.9
        Supply voltage; the figure above holds for 0.9 V.
    """

    def __init__(self, tech_node_nm: int = 28, vdd_v: float = 0.9):
        self.tech_node_nm = tech_node_nm
        self.vdd_v = vdd_v
        # Energy per LUT switch (fJ) — scales with tech node and squared voltage
        self._efj_per_lut = 0.5 * (tech_node_nm / 7.0) * (vdd_v / 0.9) ** 2

    def estimate(
        self,
        num_streams: int,
        num_channels: int,
        bitstream_length: int,
        use_attention: bool = True,
        clock_mhz: float = 100.0,
    ) -> FusionEnergyEstimate:
        """Estimate fusion energy from stream, channel, and timing parameters."""
        # LFSR: 16-bit per stream, 1 toggle/cycle over bitstream_length cycles
        lfsr_toggles = num_streams * 16 * bitstream_length
        decorr_fj = lfsr_toggles * self._efj_per_lut

        # Attention: AND per channel pair per bit
        if use_attention:
            attn_ops = num_channels * num_streams * bitstream_length
            attn_fj = attn_ops * self._efj_per_lut * 2
        else:
            attn_fj = 0.0

        # AER routing: 1 mux per stream per channel
        routing_fj = num_streams * num_channels * self._efj_per_lut

        total_fj = decorr_fj + attn_fj + routing_fj

        # Inference time = bitstream_length cycles at clock_mhz
        inference_time_us = bitstream_length / clock_mhz

        # Average power during inference: E / t
        decorr_uw = (
            (decorr_fj * 1e-15) / (inference_time_us * 1e-6) * 1e6 if inference_time_us > 0 else 0.0
        )
        attn_uw = (
            (attn_fj * 1e-15) / (inference_time_us * 1e-6) * 1e6 if inference_time_us > 0 else 0.0
        )
        routing_uw = (
            (routing_fj * 1e-15) / (inference_time_us * 1e-6) * 1e6
            if inference_time_us > 0
            else 0.0
        )
        total_uw = decorr_uw + attn_uw + routing_uw

        return FusionEnergyEstimate(
            decorrelation_uw=decorr_uw,
            attention_uw=attn_uw,
            routing_uw=routing_uw,
            total_uw=total_uw,
            total_fj=total_fj,
        )
