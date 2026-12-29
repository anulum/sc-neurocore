# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Raw waveform codec: spike detection + compression pipeline

"""End-to-end neural waveform compression.

The full mode converts a matrix of electrode samples into one packet.
    1. Threshold-crossing spike detection
    2. Spike timing → binary raster → ISI spike codec
    3. Spike waveform snippets → template library + per-snippet scale + residuals
    4. Background signal → downsampling + closed-loop delta quantisation

The ``spike``, ``waveform`` and ``full`` modes are lossy with respect to the
raw signal. They retain detected spike positions and selectively reconstruct
snippets and continuous background. Both lossless modes preserve every int16
sample. ``lossless`` uses the streaming range coder, and ``lossless_rice``
uses per-channel level maps and a fixed predictor with adaptive Rice codes.

Both the Python reference and the Rust engine encode and decode complete
waveform containers. The Rust API also runs independently of Python.
Wire format ``WFC2`` ends with a CRC-32 of everything before it, so a
corrupted stream is refused instead of decoded. The earlier ``WFCX`` streams
carry no checksum and lack per-snippet scales and the background's first row,
so only their spike raster is decoded.
"""

from __future__ import annotations

import importlib
import math
import operator
import struct
import zlib
from dataclasses import dataclass
from math import isfinite
from types import ModuleType
from typing import Any

import numpy as np

from ._observations import observed_array
from ._waveform_background import channel_codes, electrode_differences
from .waveform_compression import compress_section, section_method
from .waveform_compression import inflate as _inflate
from ._waveform_container import (
    NativeWaveformOptions,
    has_optional_module,
    native_container,
    waveform_scope,
)
from .codec import SpikeCodec
from .waveform_stream import LosslessStreamDecoder, LosslessStreamEncoder, detect_adc_bits

WAVEFORM_CODEC_MIN_SNIPPET_SAMPLES = 1
WAVEFORM_CODEC_MAX_SNIPPET_SAMPLES = 255
WAVEFORM_CODEC_MIN_TEMPLATES = 1
WAVEFORM_CODEC_MAX_HEADER_COUNT = 65535
WAVEFORM_CODEC_MAX_TEMPLATES = WAVEFORM_CODEC_MAX_HEADER_COUNT
WAVEFORM_CODEC_MIN_QUANTIZE_BITS = 1
WAVEFORM_CODEC_MAX_QUANTIZE_BITS = 8
WAVEFORM_CODEC_VALID_MODES = ("full", "waveform", "spike", "lossless", "lossless_rice")
WAVEFORM_CODEC_MODE_BYTES = {
    "full": 0,
    "waveform": 1,
    "spike": 2,
    "lossless_rice": 3,
    "lossless": 4,
}
WAVEFORM_CODEC_MODES_BY_BYTE = {value: key for key, value in WAVEFORM_CODEC_MODE_BYTES.items()}
# Background downsampling factor of the ``full`` mode.
WAVEFORM_CODEC_BACKGROUND_DOWNSAMPLE = 16
# Lossless mode: residuals per Rice block, largest Rice parameter, and the
# unary length that marks an escaped (verbatim 32-bit) residual.
WAVEFORM_CODEC_LOSSLESS_BLOCK = 256
WAVEFORM_CODEC_LOSSLESS_MAX_RICE_K = 24
WAVEFORM_CODEC_LOSSLESS_ESCAPE = 32
WAVEFORM_CODEC_LOSSLESS_MAX_ORDER = 3
# Decoding refuses streams declaring more samples than this unless the caller
# raises the limit (a corrupt header must not allocate tens of gigabytes).
WAVEFORM_CODEC_MAX_DECODE_SAMPLES = 1 << 28
_HEADER_FORMAT = "!IIHHBBBB"
# Kernel backends: "rust" (sc_neurocore_engine), "python" (NumPy reference),
# "auto" (Rust when the installed engine provides every kernel). Both write
# byte-identical streams.
WAVEFORM_CODEC_BACKENDS = ("auto", "python", "rust")
_NATIVE_KERNELS = (
    "waveform_codec_noise_thresholds",
    "waveform_codec_extract_background",
    "waveform_codec_detect_spikes",
    "waveform_codec_template_match",
    "waveform_codec_quantize_background",
    "waveform_codec_reconstruct_background",
    "waveform_codec_lossless_encode_channel",
    "waveform_codec_lossless_decode_channel",
)


@dataclass
class WaveformCompressionResult:
    """Describe a complete waveform packet and its reconstruction guarantees.

    Attributes
    ----------
    original_bytes : int
        Two bytes per input value, even for a float array or a narrower ADC.
    compressed_bytes : int
        Length of the complete packet including framing and checksum.
    compression_ratio : float
        The 16-bit reference size divided by the packet length. Compute
        the payload rate directly from the packet and sample clock.
    n_channels : int
        Number of simultaneously recorded columns.
    n_samples : int
        Number of sample times per channel.
    n_spikes_detected : int
        Number of events in the detection raster, zero in lossless modes.
    n_templates : int
        Number of templates selected by the encoder.
    spike_bytes : int
        Event section bytes excluding the length prefix, zero in lossless modes.
    snippet_bytes : int
        Template and residual section bytes excluding the length prefix,
        zero when the mode omits snippets.
    background_bytes : int
        Background section bytes excluding the length prefix, zero outside
        full mode.
    lossless_spikes : bool
        Whether the packet preserves the detector's sample and channel
        positions exactly. This says nothing about missed physical events.
    lossless_waveform : bool, default=False
        Whether decoding restores every input sample exactly.
    """

    original_bytes: int
    compressed_bytes: int
    compression_ratio: float
    n_channels: int
    n_samples: int
    n_spikes_detected: int
    n_templates: int
    spike_bytes: int
    snippet_bytes: int
    background_bytes: int
    lossless_spikes: bool
    lossless_waveform: bool = False


@dataclass
class WaveformDecodeResult:
    """Result of ``WaveformCodec.decompress``.

    Attributes
    ----------
    mode : str
        Mode the stream was written in.
    spike_raster : np.ndarray[Any, Any] | None
        Binary int8 detections with one row per sample and one column per
        channel. Neither lossless mode performs spike detection.
    waveform : np.ndarray[Any, Any] | None
        Both lossless modes return the original samples as an int16 matrix.
        The full and waveform modes return approximate float32 matrices
        with and without the background, respectively. Spike mode returns
        ``None`` because its packet carries only detected events.
    lossless_waveform : bool
        Whether the selected mode guarantees sample-for-sample reconstruction.
    """

    mode: str
    spike_raster: np.ndarray[Any, Any] | None
    waveform: np.ndarray[Any, Any] | None
    lossless_waveform: bool


class WaveformCodec:
    """Encode a sample-by-channel recording with a chosen reconstruction guarantee.

    Parameters
    ----------
    threshold_sigma : float, default=4.5
        Positive finite detection threshold in channel noise standard deviations.
    snippet_samples : int, default=48
        Number of samples around a spike peak, from 1 to 255.
    max_templates : int, default=16
        Maximum number of spike templates, from 1 to 65,535.
    template_threshold : float, default=0.9
        Minimum correlation for a template match, in the interval [0, 1].
    quantize_bits : int, default=6
        Bits per quantised background sample, from 1 to 8. At one bit the
        only signed increments are -1 and 0, so upward changes can saturate.
    mode : str, default="full"
        ``"full"`` keeps spike times, waveform templates and a quantised
        background. ``"waveform"`` omits the background. ``"spike"`` keeps
        only detected spike times. All three modes discard sample information.

        ``"lossless"`` preserves every integer sample using the streaming
        coder of ``waveform_stream``. ``"lossless_rice"`` preserves every
        integer sample using a fixed predictor per channel and Rice codes.
    backend : str, default="auto"
        ``"auto"`` prefers the installed Rust engine. ``"rust"`` requires
        complete native support and ``"python"`` uses the reference. For full
        mode with an older engine, automatic selection keeps the signal
        kernels and uses Python for feedback across electrodes.
    adc_bits : int | None, default=None
        ADC width for ``"lossless"``, from 1 to 16. With ``None`` the encoder
        finds the smallest width that maps the input levels one to one.

    Attributes
    ----------
    HEADER_MAGIC : bytes, default=b"WFC2"
        Signature of current packets with a checksum.
    LEGACY_HEADER_MAGIC : bytes, default=b"WFCX"
        Signature accepted for legacy recordings.

    Raises
    ------
    ValueError
        If the mode or settings are invalid or the requested backend is unavailable.

    Notes
    -----
    Compare packet sizes for the same source and reconstruction requirement.
    A raster of detected events has a one-bit baseline per cell. A recording
    of signed 16-bit samples has sixteen bits per sample per channel.
    """

    HEADER_MAGIC: bytes = b"WFC2"
    LEGACY_HEADER_MAGIC: bytes = b"WFCX"

    def __init__(
        self,
        threshold_sigma: float = 4.5,
        snippet_samples: int = 48,
        max_templates: int = 16,
        template_threshold: float = 0.9,
        quantize_bits: int = 6,
        mode: str = "full",
        backend: str = "auto",
        adc_bits: int | None = None,
    ):
        if mode not in WAVEFORM_CODEC_VALID_MODES:
            raise ValueError(
                "mode must be 'full', 'waveform', 'spike', 'lossless' or 'lossless_rice', "
                f"got {mode!r}"
            )
        if adc_bits is not None:
            self._require_int_range("adc_bits", adc_bits, minimum=1, maximum=16)
        self.adc_bits = adc_bits
        self.threshold_sigma = self._require_positive_float("threshold_sigma", threshold_sigma)
        self.snippet_samples = self._require_int_range(
            "snippet_samples",
            snippet_samples,
            minimum=WAVEFORM_CODEC_MIN_SNIPPET_SAMPLES,
            maximum=WAVEFORM_CODEC_MAX_SNIPPET_SAMPLES,
        )
        self.max_templates = self._require_int_range(
            "max_templates",
            max_templates,
            minimum=WAVEFORM_CODEC_MIN_TEMPLATES,
            maximum=WAVEFORM_CODEC_MAX_TEMPLATES,
        )
        self.template_threshold = self._require_float_range(
            "template_threshold", template_threshold, minimum=0.0, maximum=1.0
        )
        self.quantize_bits = self._require_int_range(
            "quantize_bits",
            quantize_bits,
            minimum=WAVEFORM_CODEC_MIN_QUANTIZE_BITS,
            maximum=WAVEFORM_CODEC_MAX_QUANTIZE_BITS,
        )
        self.mode = mode
        self.backend = backend
        self._native = _native_kernels(backend)
        self._container = native_container(self._native, backend, full_encoder=mode == "full")
        self.spike_codec = SpikeCodec(backend="python" if self._native is None else "auto")

    @property
    def effective_backend(self) -> str:
        """Return the selected implementation, including the older engine's signal kernels."""
        return "rust" if self._container is not None or self._native is not None else "python"

    @property
    def native_scope(self) -> str:
        """Return "container", "signal_kernels" or "none" for this writer."""
        return waveform_scope(self._native, self._container)

    @staticmethod
    def decoder_scope(backend: str = "auto") -> str:
        """Identify native decoding support independently of the writer.

        Parameters
        ----------
        backend : str, default="auto"
            The backend passed to ``decompress``. Backend selection raises
            ``ValueError`` for an unknown name or an unavailable Rust reader
            requested explicitly.

        Returns
        -------
        str
            "container", "signal_kernels" or "none" for the selected reader.
        """
        native = _native_kernels(backend)
        return waveform_scope(native, native_container(native, backend))

    @staticmethod
    def _require_positive_float(name: str, value: float) -> float:
        """Return a finite positive float or raise a field-specific error."""
        if isinstance(value, bool):
            raise ValueError(f"{name} must be a finite positive float, got {value!r}")
        numeric = float(value)
        if not isfinite(numeric) or numeric <= 0.0:
            raise ValueError(f"{name} must be a finite positive float, got {value!r}")
        return numeric

    @staticmethod
    def _require_float_range(
        name: str,
        value: float,
        *,
        minimum: float,
        maximum: float,
    ) -> float:
        """Return a finite float inside an inclusive range."""
        if isinstance(value, bool):
            raise ValueError(
                f"{name} must be a finite float in [{minimum}, {maximum}], got {value!r}"
            )
        numeric = float(value)
        if not isfinite(numeric) or numeric < minimum or numeric > maximum:
            raise ValueError(
                f"{name} must be a finite float in [{minimum}, {maximum}], got {value!r}"
            )
        return numeric

    @staticmethod
    def _require_int_range(
        name: str,
        value: int,
        *,
        minimum: int,
        maximum: int,
    ) -> int:
        """Return an integer inside an inclusive range."""
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}], got {value!r}")
        if value < minimum or value > maximum:
            raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}], got {value!r}")
        return value

    def compress(self, waveform: np.ndarray[Any, Any]) -> tuple[bytes, WaveformCompressionResult]:
        """Compress raw electrode waveform.

        Parameters
        ----------
        waveform : np.ndarray[Any, Any]
            Electrode samples of shape (time steps, channels). Both lossless
            modes require integer-valued samples in the signed 16-bit range.

        Returns
        -------
        bytes
            Complete recording packet, including the checksum.
        WaveformCompressionResult
            Packet size, per-section costs and reconstruction guarantees.

        Raises
        ------
        ValueError
            If any sample is masked, the matrix is empty or nonfinite, or
            a lossless mode receives a value outside the int16 integers.
        """
        waveform = observed_array(waveform)
        if self._container is not None:
            return self._compress_native(waveform)
        if self.mode == "lossless":
            return self._compress_lossless_stream(waveform)
        if self.mode == "lossless_rice":
            return self._compress_lossless(waveform)
        waveform = np.asarray(waveform, dtype=np.float32)
        waveform = self._validate_waveform(waveform)
        T, N = waveform.shape
        original_bytes = T * N * 2  # 16-bit raw

        # Step 1: Per-channel noise estimation (MAD estimator) → negative thresholds
        thresholds = self._noise_thresholds(waveform)

        # Step 2: Threshold-crossing spike detection
        spike_raster, spike_times_per_ch = self._detect_spikes(waveform, thresholds)
        n_spikes = int(spike_raster.sum())
        if n_spikes > WAVEFORM_CODEC_MAX_HEADER_COUNT:
            raise ValueError("spike snippet count exceeds WaveformCodec header capacity")

        # Step 3: Extract spike snippets
        snippets, _ = self._extract_snippets(waveform, spike_times_per_ch, N)

        # Step 4: Template matching on snippets
        templates, template_ids, scales, residuals = self._template_match(snippets)

        # Step 5: Compress spike timing (binary raster → ISI)
        spike_data, _ = self.spike_codec.compress(spike_raster)

        # Step 6: Compress templates + template IDs + residuals
        # (skipped in "spike" mode — only timing is kept)
        snippet_data = (
            self._compress_snippets(templates, template_ids, scales, residuals)
            if self.mode != "spike"
            else b""
        )

        # Step 7: Compress background (waveform minus spikes)
        # (only in "full" mode — BCI decoders rarely need LFP)
        if self.mode == "full":
            try:
                with np.errstate(over="raise", invalid="raise"):
                    background = self._extract_background(waveform, spike_times_per_ch)
                    bg_data = self._compress_background(background)
            except FloatingPointError as error:
                raise ValueError("non-finite WaveformCodec background") from error
        else:
            bg_data = b""

        # Pack everything
        header = self._header(T, N, len(templates), n_spikes, len(spike_data))
        # Length-prefixed sections
        parts = [
            header,
            struct.pack("!I", len(spike_data)),
            spike_data,
            struct.pack("!I", len(snippet_data)),
            snippet_data,
            struct.pack("!I", len(bg_data)),
            bg_data,
        ]
        encoded = _seal(b"".join(parts))

        return encoded, WaveformCompressionResult(
            original_bytes=original_bytes,
            compressed_bytes=len(encoded),
            compression_ratio=original_bytes / max(len(encoded), 1),
            n_channels=N,
            n_samples=T,
            n_spikes_detected=n_spikes,
            n_templates=len(templates),
            spike_bytes=len(spike_data),
            snippet_bytes=len(snippet_data),
            background_bytes=len(bg_data),
            lossless_spikes=True,
        )

    def _compress_native(
        self, waveform: np.ndarray[Any, Any]
    ) -> tuple[bytes, WaveformCompressionResult]:
        """Send a validated matrix and the reference preprocessing choices to Rust."""
        assert self._container is not None
        lossless = self.mode in ("lossless", "lossless_rice")
        if lossless:
            samples = self._lossless_samples(waveform).astype(np.int16)
        else:
            samples = self._validate_waveform(np.asarray(waveform, dtype=np.float32))
        options = NativeWaveformOptions(
            mode=self.mode,
            threshold_sigma=self.threshold_sigma,
            snippet_samples=self.snippet_samples,
            max_templates=self.max_templates,
            template_threshold=self.template_threshold,
            quantize_bits=self.quantize_bits,
            adc_bits=self.adc_bits,
            zstandard=(
                self.mode in ("full", "waveform")
                and self._container.WAVEFORM_CONTAINER_ZSTD
                and section_method() != "zlib"
            ),
            denoise_background=self.mode == "full" and has_optional_module("pywt"),
        )
        packet, spikes, templates, spike_bytes, snippet_bytes, background_bytes = (
            self._container.waveform_container_encode(np.ascontiguousarray(samples), options)
        )
        rows, channels = samples.shape
        if lossless:
            return packet, self._lossless_result(rows, channels, len(packet))
        size = rows * channels * 2
        return packet, WaveformCompressionResult(
            original_bytes=size,
            compressed_bytes=len(packet),
            compression_ratio=size / len(packet),
            n_channels=channels,
            n_samples=rows,
            n_spikes_detected=spikes,
            n_templates=templates,
            spike_bytes=spike_bytes,
            snippet_bytes=snippet_bytes,
            background_bytes=background_bytes,
            lossless_spikes=True,
        )

    @staticmethod
    def _validate_waveform(waveform: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Return a finite non-empty ``(time, channel)`` waveform matrix."""
        if waveform.ndim != 2 or waveform.shape[0] == 0 or waveform.shape[1] == 0:
            raise ValueError(
                "waveform must be a finite two-dimensional array with at least "
                "one sample and one channel"
            )
        if not bool(np.isfinite(waveform).all()):
            raise ValueError("waveform samples must be finite")
        return waveform

    def _noise_thresholds(self, waveform: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Return float32 thresholds ``-threshold_sigma * max(median(|x|) / 0.6745, 1e-6)`` per channel."""
        if self._native is not None:
            return np.asarray(
                self._native.waveform_codec_noise_thresholds(
                    np.ascontiguousarray(waveform, dtype=np.float32), -self.threshold_sigma
                ),
                dtype=np.float32,
            )
        noise_sigma = np.median(np.abs(waveform), axis=0) / 0.6745
        noise_sigma = np.maximum(noise_sigma, 1e-6)
        return np.asarray(-self.threshold_sigma * noise_sigma, dtype=np.float32)

    def _detect_spikes(
        self, waveform: np.ndarray[Any, Any], thresholds: np.ndarray[Any, Any]
    ) -> tuple[np.ndarray[Any, Any], list[list[int]]]:
        """Threshold-crossing spike detection with refractory period."""
        T, N = waveform.shape
        raster = np.zeros((T, N), dtype=np.int8)
        refractory = self.snippet_samples // 2
        if self._native is not None:
            native_times: list[list[int]] = self._native.waveform_codec_detect_spikes(
                np.ascontiguousarray(waveform, dtype=np.float32),
                np.ascontiguousarray(thresholds, dtype=np.float32),
                refractory,
            )
            for ch, channel_times in enumerate(native_times):
                raster[channel_times, ch] = 1
            return raster, native_times
        times_per_ch: list[list[int]] = [[] for _ in range(N)]

        for ch in range(N):
            last_spike = -refractory - 1
            for t in range(1, T):
                if (
                    waveform[t, ch] < thresholds[ch]
                    and waveform[t, ch] < waveform[t - 1, ch]
                    and (t - last_spike) > refractory
                ):
                    raster[t, ch] = 1
                    times_per_ch[ch].append(t)
                    last_spike = t

        return raster, times_per_ch

    def _extract_snippets(
        self, waveform: np.ndarray[Any, Any], times_per_ch: list[list[int]], N: int
    ) -> tuple[list[np.ndarray[Any, Any]], list[tuple[int, int]]]:
        """Extract waveform clips around detected spikes."""
        T = waveform.shape[0]
        half = self.snippet_samples // 2
        snippets = []
        indices = []

        for ch in range(N):
            for t in times_per_ch[ch]:
                start = max(0, t - half)
                end = min(T, t + half)
                clip = waveform[start:end, ch]
                if len(clip) < self.snippet_samples:
                    clip = np.pad(clip, (0, self.snippet_samples - len(clip)))
                else:
                    clip = clip[: self.snippet_samples]
                snippets.append(clip.astype(np.float32))
                indices.append((ch, t))

        return snippets, indices

    def _template_match(
        self, snippets: list[np.ndarray[Any, Any]]
    ) -> tuple[list[np.ndarray[Any, Any]], list[int], list[float], list[np.ndarray[Any, Any]]]:
        """Build template library and match snippets.

        Every snippet is ``scale * templates[template_id] + residual``; the
        scale is 1 except for a snippet matched above ``template_threshold``.
        """
        if not snippets:
            return [], [], [], []
        if self._native is not None:
            sources, native_ids, native_scales, native_residuals = (
                self._native.waveform_codec_template_match(
                    np.ascontiguousarray(np.stack(snippets), dtype=np.float32),
                    self.max_templates,
                    self.template_threshold,
                )
            )
            return (
                [snippets[i].copy() for i in sources],
                list(native_ids),
                list(native_scales),
                list(native_residuals),
            )

        templates = [snippets[0].copy()]
        template_ids = [0]
        scales = [1.0]
        residuals = [np.zeros_like(snippets[0])]

        for i in range(1, len(snippets)):
            s = snippets[i]
            best_corr = -1.0
            best_idx = -1

            for j, tmpl in enumerate(templates):
                norm_s = math.sqrt(_exact_dot(s, s))
                norm_t = math.sqrt(_exact_dot(tmpl, tmpl))
                if norm_s > 1e-6 and norm_t > 1e-6:
                    corr = _exact_dot(s, tmpl) / (norm_s * norm_t)
                    if corr > best_corr:
                        best_corr = corr
                        best_idx = j

            if best_corr >= self.template_threshold:
                template_ids.append(best_idx)
                scale = _exact_dot(s, templates[best_idx]) / max(
                    _exact_dot(templates[best_idx], templates[best_idx]), 1e-10
                )
                scales.append(float(scale))
                residuals.append(s - np.float32(scale) * templates[best_idx])
            elif len(templates) < self.max_templates:
                templates.append(s.copy())
                template_ids.append(len(templates) - 1)
                scales.append(1.0)
                residuals.append(np.zeros_like(s))
            else:
                # A snippet with no measurable correlation (zero norm) falls back
                # to template 0; ``best_idx`` would otherwise be -1.
                fallback = max(best_idx, 0)
                template_ids.append(fallback)
                scales.append(1.0)
                residuals.append(s - templates[fallback])

        return templates, template_ids, scales, residuals

    def _compress_snippets(
        self,
        templates: list[np.ndarray[Any, Any]],
        template_ids: list[int],
        scales: list[float],
        residuals: list[np.ndarray[Any, Any]],
    ) -> bytes:
        """Compress templates + IDs + per-snippet scales + quantised residuals."""
        parts = []

        # Templates: quantise float32 → int8 (4x savings per template)
        parts.append(struct.pack("!H", len(templates)))
        if templates:
            tmpl_arr = np.array(templates, dtype=np.float32)
            tmpl_max = max(float(np.abs(tmpl_arr).max()), 1e-6)
            tmpl_q = np.clip(tmpl_arr / tmpl_max * 127, -127, 127).astype(np.int8)
            parts.append(struct.pack("!f", tmpl_max))
            parts.append(tmpl_q.tobytes())
        else:
            parts.append(struct.pack("!f", 0.0))

        # Template IDs: varint per spike
        parts.append(struct.pack("!I", len(template_ids)))
        for tid in template_ids:
            parts.append(SpikeCodec._encode_varint(tid))

        # Per-snippet template scales (big-endian float32)
        parts.append(np.asarray(scales, dtype=">f4").tobytes())

        # Residuals: quantise to 4-bit, nibble-pack, then zstd
        if residuals:
            all_res = np.array(residuals)
            res_max = max(np.abs(all_res).max(), 1e-6)
            quantized = np.clip(np.round(all_res / res_max * 7), -7, 7).astype(np.int8)
            # Nibble-pack: two int4 values per byte
            flat = (quantized.flatten() + 8).astype(np.uint8)  # shift to 0-15
            if len(flat) % 2:
                flat = np.append(flat, np.uint8(8))  # pad with zero
            packed = (flat[0::2] << 4) | flat[1::2]
            compressed = compress_section(packed.tobytes(), section_method())
            parts.append(struct.pack("!fI", float(res_max), len(flat)))
            parts.append(compressed)
        else:
            parts.append(struct.pack("!fI", 0.0, 0))

        return b"".join(parts)

    def _extract_background(
        self, waveform: np.ndarray[Any, Any], times_per_ch: list[list[int]]
    ) -> np.ndarray[Any, Any]:
        """Zero spike windows and average the background over blocks of 16 rows.

        Each block average is the float32 sum of its rows in order divided by
        16 (the same operations as the Rust kernel); fewer than 16 rows are
        returned whole.
        """
        T, N = waveform.shape
        half = self.snippet_samples // 2
        if self._native is not None:
            return np.asarray(
                self._native.waveform_codec_extract_background(
                    np.ascontiguousarray(waveform, dtype=np.float32), times_per_ch, half
                ),
                dtype=np.float32,
            )
        bg = waveform.copy()
        for ch in range(N):
            for t in times_per_ch[ch]:
                start = max(0, t - half)
                end = min(T, t + half)
                bg[start:end, ch] = 0  # zero out spike regions

        # Downsample by 16 (the background does not need 20 kHz)
        ds = WAVEFORM_CODEC_BACKGROUND_DOWNSAMPLE
        if ds > T:
            return bg
        blocks = bg[: T - T % ds].reshape(-1, ds, N)
        acc = blocks[:, 0, :].copy()
        for k in range(1, ds):
            acc = acc + blocks[:, k, :]
        return np.asarray(acc / np.float32(ds), dtype=np.float32)

    def _compress_background(self, background: np.ndarray[Any, Any]) -> bytes:
        """Encode the initial differences and the closed-loop temporal corrections."""
        if background.size == 0:
            return b""

        background = electrode_differences(background)
        first = background[0].astype(np.float32)
        delta = np.diff(background, axis=0)
        # Rounded to float32 first: the decoder derives the step from the stored float32.
        dmax = float(np.float32(max(float(np.abs(delta).max()), 1e-6))) if delta.size else 1e-6
        half = (1 << self.quantize_bits) // 2
        step = _background_step(dmax, self.quantize_bits)
        if background.shape[1] > 1:
            quantized = channel_codes(background, step, half)
        elif self._native is not None:
            quantized = self._native.waveform_codec_quantize_background(
                np.ascontiguousarray(background, dtype=np.float32), float(step), half
            )
            # Older kernels return codes without checking decoder overflow.
            increments = np.asarray(quantized, dtype=np.float32) * step
            increments[0] = first
            np.cumsum(increments, axis=0, out=increments)
        else:
            quantized = np.zeros_like(background, dtype=np.int8)
            recon = first.copy()
            for t in range(1, background.shape[0]):
                q = np.clip(np.round((background[t] - recon) / step), -half, half - 1)
                quantized[t] = q.astype(np.int8)
                recon = recon + q.astype(np.float32) * step

        compressed = compress_section(quantized.tobytes(), section_method())
        header = struct.pack("!IIf", background.shape[0], background.shape[1], float(dmax))
        return header + bytes(first.astype(">f4").tobytes()) + compressed

    def _header(self, T: int, N: int, n_templates: int, n_snippets: int, spike_bytes: int) -> bytes:
        """Pack the stream header: magic, dimensions, counts and mode."""
        return self.HEADER_MAGIC + struct.pack(
            _HEADER_FORMAT,
            T,
            N,
            n_templates,
            n_snippets,
            self.snippet_samples,
            self.quantize_bits,
            spike_bytes.bit_length(),
            WAVEFORM_CODEC_MODE_BYTES[self.mode],
        )

    def _lossless_samples(self, waveform: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Return the input as int64 after checking it is a finite int16-range integer matrix."""
        checked = self._validate_waveform(np.asarray(waveform, dtype=np.float64))
        if not bool(np.all(checked == np.round(checked))):
            raise ValueError("lossless mode needs integer samples")
        if checked.min() < -32768 or checked.max() > 32767:
            raise ValueError("lossless mode needs samples in the int16 range")
        return checked.astype(np.int64)

    def _compress_lossless_stream(
        self, waveform: np.ndarray[Any, Any]
    ) -> tuple[bytes, WaveformCompressionResult]:
        """Encode every sample exactly with the streaming coder as one packet."""
        samples = self._lossless_samples(waveform).astype(np.int16)
        T, N = samples.shape
        bits = (
            self.adc_bits if self.adc_bits is not None else detect_adc_bits(samples, self.backend)
        )
        packet = LosslessStreamEncoder(N, bits, 1, self.backend).encode(samples)
        body = bytes([bits]) + packet
        encoded = _seal(self._header(T, N, 0, 0, 0) + struct.pack("!I", len(body)) + body)
        return encoded, self._lossless_result(T, N, len(encoded))

    def _lossless_result(self, T: int, N: int, size: int) -> WaveformCompressionResult:
        """Return the result record of a lossless stream of ``size`` bytes."""
        original_bytes = T * N * 2
        return WaveformCompressionResult(
            original_bytes=original_bytes,
            compressed_bytes=size,
            compression_ratio=original_bytes / max(size, 1),
            n_channels=N,
            n_samples=T,
            n_spikes_detected=0,
            n_templates=0,
            spike_bytes=0,
            snippet_bytes=0,
            background_bytes=0,
            lossless_spikes=False,
            lossless_waveform=True,
        )

    def _compress_lossless(
        self, waveform: np.ndarray[Any, Any]
    ) -> tuple[bytes, WaveformCompressionResult]:
        """Encode every sample exactly: lattice, fixed predictor, adaptive Rice codes."""
        samples = self._lossless_samples(waveform)
        T, N = samples.shape
        if self._native is not None:
            channels = [
                bytes(
                    self._native.waveform_codec_lossless_encode_channel(
                        np.ascontiguousarray(samples[:, ch], dtype=np.int64)
                    )
                )
                for ch in range(N)
            ]
        else:
            channels = [_encode_lossless_channel(samples[:, ch]) for ch in range(N)]
        body = b"".join(struct.pack("!I", len(c)) + c for c in channels)
        encoded = _seal(self._header(T, N, 0, 0, 0) + struct.pack("!I", len(body)) + body)
        return encoded, self._lossless_result(T, N, len(encoded))

    @classmethod
    def decompress(
        cls,
        data: bytes,
        *,
        max_samples: int = WAVEFORM_CODEC_MAX_DECODE_SAMPLES,
        backend: str = "auto",
    ) -> WaveformDecodeResult:
        """Decode a stream written by ``compress``.

        Parameters
        ----------
        data : bytes
            A ``WFC2`` stream, or a legacy ``WFCX`` stream (spike raster only).
        max_samples : int, default=WAVEFORM_CODEC_MAX_DECODE_SAMPLES
            Maximum number of samples across all channels, checked before
            allocating the output. The default is ``2**28``.
        backend : str, default="auto"
            Select ``"auto"``, ``"rust"`` or ``"python"`` as for the encoder.

        Returns
        -------
        WaveformDecodeResult
            Mode, spike raster and the reconstructed waveform (see the class).

        Raises
        ------
        ValueError
            If the stream is not a valid, intact WaveformCodec stream within
            ``max_samples``: wrong magic, checksum, mode, dimensions, section
            lengths or section contents.
        """
        try:
            max_samples = operator.index(max_samples)
        except TypeError as error:
            raise ValueError("max_samples must be an integer") from error
        if max_samples < 0:
            raise ValueError("max_samples must be nonnegative")
        native = _native_kernels(backend)
        container = native_container(native, backend)
        if container is not None:
            limit = min(max_samples, np.iinfo(np.uintp).max)
            mode, raster, waveform = container.waveform_container_decode(bytes(data), limit)
            return WaveformDecodeResult(
                mode, raster, waveform, mode in ("lossless", "lossless_rice")
            )
        try:
            return cls._decompress(bytes(data), max_samples, native, backend)
        except (IndexError, OverflowError, struct.error) as exc:
            raise ValueError(f"malformed WaveformCodec stream: {exc}") from exc

    @classmethod
    def _decompress(
        cls, data: bytes, max_samples: int, native: ModuleType | None, backend: str
    ) -> WaveformDecodeResult:
        """Decode an intact stream; ``decompress`` maps parse errors to ValueError."""
        header_size = 4 + struct.calcsize(_HEADER_FORMAT)
        if len(data) < header_size:
            raise ValueError("stream shorter than the WaveformCodec header")
        magic = data[:4]
        if magic not in (cls.HEADER_MAGIC, cls.LEGACY_HEADER_MAGIC):
            raise ValueError(f"not a WaveformCodec stream (magic {magic!r})")
        if magic == cls.HEADER_MAGIC:
            if len(data) < header_size + 4:
                raise ValueError("stream shorter than the WaveformCodec header and checksum")
            body, (crc,) = data[:-4], struct.unpack("!I", data[-4:])
            if zlib.crc32(body) != crc:
                raise ValueError("WaveformCodec checksum mismatch: the stream is corrupted")
            data = body
        (
            T,
            N,
            n_templates,
            n_snippets,
            snippet_samples,
            quantize_bits,
            spike_length_bits,
            mode_byte,
        ) = struct.unpack(_HEADER_FORMAT, data[4:header_size])
        mode = WAVEFORM_CODEC_MODES_BY_BYTE.get(mode_byte)
        if mode is None:
            raise ValueError(f"unknown WaveformCodec mode byte {mode_byte}")
        if T < 1 or N < 1 or max_samples < T * N:
            raise ValueError(
                f"stream declares {T} x {N} samples; at least one each and at most "
                f"max_samples={max_samples} in total"
            )
        reader = _SectionReader(data, header_size)
        if magic == cls.HEADER_MAGIC:
            cls._require_int_range("snippet_samples", snippet_samples, minimum=1, maximum=255)
            cls._require_int_range("quantize_bits", quantize_bits, minimum=1, maximum=8)
            if n_templates > n_snippets:
                raise ValueError("invalid WaveformCodec template count")
            if n_snippets > T * N:
                raise ValueError("invalid WaveformCodec snippet count")
            if mode in ("lossless", "lossless_rice") and (
                n_templates or n_snippets or spike_length_bits
            ):
                raise ValueError("lossless WaveformCodec metadata must have zero spike counts")
        if mode in ("lossless", "lossless_rice") and magic != cls.HEADER_MAGIC:
            raise ValueError("lossless streams exist only in the WFC2 format")
        if mode == "lossless":
            body = reader.section()
            reader.finish()
            if not body or not 1 <= body[0] <= 16:
                raise ValueError("lossless stream has an invalid ADC width")
            decoded = LosslessStreamDecoder(N, body[0], 1, backend).decode(body[1:], T)
            return WaveformDecodeResult(mode, None, decoded, True)
        if mode == "lossless_rice":
            body_reader = _SectionReader(reader.section(), 0)
            if native is not None:
                columns = [
                    native.waveform_codec_lossless_decode_channel(body_reader.section(), T)
                    for _ in range(N)
                ]
            else:
                columns = [_decode_lossless_channel(body_reader.section(), T) for _ in range(N)]
            body_reader.finish()
            reader.finish()
            waveform = np.stack(columns, axis=1).astype(np.int16)
            return WaveformDecodeResult(mode, None, waveform, True)

        spike_section = reader.section()
        snippet_section = reader.section()
        background_section = reader.section()
        reader.finish()
        raster = SpikeCodec(backend="python" if native is None else "auto").decompress(
            spike_section, T, N
        )
        if int(raster.sum()) != n_snippets:
            raise ValueError("snippet count does not match the decoded spike raster")
        if mode == "spike":
            if magic == cls.HEADER_MAGIC and (snippet_section or background_section):
                raise ValueError("spike mode requires empty snippet and background sections")
            return WaveformDecodeResult(mode, raster, None, False)
        if magic != cls.HEADER_MAGIC:
            raise ValueError(
                "legacy WFCX streams lack per-snippet scales and the background's first row; "
                "only their spike raster can be decoded (use mode 'spike' semantics)"
            )
        if mode == "full":
            waveform = _decode_background(background_section, T, N, quantize_bits, native)
        else:
            if background_section:
                raise ValueError("waveform mode must have an empty background section")
            waveform = np.zeros((T, N), dtype=np.float32)
        snippets = _decode_snippets(snippet_section, n_templates, n_snippets, snippet_samples)
        half = snippet_samples // 2
        index = 0
        for ch in range(N):
            for t in np.flatnonzero(raster[:, ch]):
                start = max(0, int(t) - half)
                end = min(T, int(t) + half)
                width = min(end - start, snippet_samples)
                waveform[start : start + width, ch] = snippets[index][:width]
                index += 1
        return WaveformDecodeResult(mode, raster, waveform, False)


def _native_kernels(backend: str) -> ModuleType | None:
    """Select the signal kernels for the requested encoder or decoder.

    Parameters
    ----------
    backend : str
        Requested implementation, including automatic selection.

    Returns
    -------
    ModuleType | None
        The engine providing all required kernels, or ``None`` for NumPy.

    Raises
    ------
    ValueError
        For an unknown backend or missing required Rust kernels.
    ModuleNotFoundError
        If the installed engine is missing one of its own dependencies.
    """
    if backend not in WAVEFORM_CODEC_BACKENDS:
        raise ValueError(f"backend must be one of {WAVEFORM_CODEC_BACKENDS}, got {backend!r}")
    if backend == "python":
        return None
    try:
        engine: ModuleType | None = importlib.import_module(
            "sc_neurocore_engine.sc_neurocore_engine"
        )
    except ModuleNotFoundError as error:
        if error.name not in ("sc_neurocore_engine", "sc_neurocore_engine.sc_neurocore_engine"):
            raise
        engine = None
    if engine is not None and all(hasattr(engine, name) for name in _NATIVE_KERNELS):
        return engine
    if backend == "rust":
        raise ValueError("backend 'rust' needs sc_neurocore_engine with the WaveformCodec kernels")
    return None


def _exact_dot(a: np.ndarray[Any, Any], b: np.ndarray[Any, Any]) -> float:
    """Correctly rounded dot product of exact float64 products (matches the Rust kernel)."""
    products = np.asarray(a, dtype=np.float64) * np.asarray(b, dtype=np.float64)
    return math.fsum(products.tolist())


def _seal(stream: bytes) -> bytes:
    """Append the CRC-32 of ``stream`` (big-endian) as the WFC2 trailer."""
    return stream + struct.pack("!I", zlib.crc32(stream))


class _SectionReader:
    """Read length-prefixed (``!I``) sections from a byte string."""

    def __init__(self, data: bytes, position: int) -> None:
        self.data = data
        self.position = position

    def section(self) -> bytes:
        """Return the next section and advance past it."""
        if self.position + 4 > len(self.data):
            raise ValueError("truncated WaveformCodec stream")
        (length,) = struct.unpack("!I", self.data[self.position : self.position + 4])
        start = self.position + 4
        if start + length > len(self.data):
            raise ValueError("truncated WaveformCodec stream")
        self.position = start + length
        return self.data[start : self.position]

    def finish(self) -> None:
        """Refuse trailing bytes after the last section."""
        if self.position != len(self.data):
            raise ValueError("trailing bytes after the WaveformCodec stream")


def _read_waveform_varint(data: bytes, pos: int, width: int) -> tuple[int, int]:
    """Read a complete LEB128 value within its field width."""
    value = 0
    for shift in range(0, width, 7):
        if pos == len(data):
            raise ValueError("truncated WaveformCodec varint")
        byte = data[pos]
        pos += 1
        payload = byte & 0x7F
        if payload >= 1 << min(width - shift, 7):
            break
        value |= payload << shift
        if byte < 0x80:
            return value, pos
    raise ValueError(f"WaveformCodec varint exceeds uint{width}")


def _decode_snippets(
    section: bytes, n_templates: int, n_snippets: int, snippet_samples: int
) -> list[np.ndarray[Any, Any]]:
    """Rebuild every snippet as ``scale * template + residual`` (lossy)."""
    pos = 0
    (count,) = struct.unpack("!H", section[pos : pos + 2])
    pos += 2
    (tmpl_max,) = struct.unpack("!f", section[pos : pos + 4])
    pos += 4
    if count != n_templates:
        raise ValueError("template count disagrees with the header")
    if not math.isfinite(tmpl_max) or tmpl_max < 0:
        raise ValueError("invalid WaveformCodec template scale")
    size = count * snippet_samples
    templates = np.frombuffer(section[pos : pos + size], dtype=np.int8).astype(np.float32).reshape(
        count, snippet_samples
    ) * np.float32(tmpl_max / 127.0)
    pos += size
    (n_ids,) = struct.unpack("!I", section[pos : pos + 4])
    pos += 4
    if n_ids != n_snippets:
        raise ValueError("snippet count disagrees with the header")
    ids = []
    for _ in range(n_ids):
        value, pos = _read_waveform_varint(section, pos, 16)
        if value >= count:
            raise ValueError("WaveformCodec template ID out of range")
        ids.append(value)
    scales = np.frombuffer(section[pos : pos + 4 * n_ids], dtype=">f4").astype(np.float32)
    pos += 4 * n_ids
    res_max, n_flat = struct.unpack("!fI", section[pos : pos + 8])
    pos += 8
    samples = n_ids * snippet_samples
    packed_size = (samples + 1) // 2
    if n_flat != 2 * packed_size or not math.isfinite(res_max) or res_max < 0:
        raise ValueError("invalid WaveformCodec residual sample count or scale")
    if n_flat:
        packed = np.frombuffer(_inflate(section[pos:], packed_size), dtype=np.uint8)
        if samples % 2 and packed[-1] & 0x0F != 8:
            raise ValueError("WaveformCodec residual padding is nonzero")
        nibbles = np.empty(packed.size * 2, dtype=np.int16)
        nibbles[0::2] = packed >> 4
        nibbles[1::2] = packed & 0x0F
        residuals = (nibbles[:n_flat] - 8).astype(np.float32) * np.float32(res_max / 7.0)
        residuals = residuals[: n_ids * snippet_samples].reshape(n_ids, snippet_samples)
    else:
        if pos != len(section):
            raise ValueError("trailing bytes after the WaveformCodec stream")
        residuals = np.zeros((n_ids, snippet_samples), dtype=np.float32)
    restored = [scales[i] * templates[ids[i]] + residuals[i] for i in range(n_ids)]
    if not np.all(np.isfinite(scales)) or any(not np.all(np.isfinite(row)) for row in restored):
        raise ValueError("non-finite WaveformCodec reconstructed snippet")
    return restored


def _decode_background(
    section: bytes, T: int, N: int, quantize_bits: int, native: ModuleType | None
) -> np.ndarray[Any, Any]:
    """Rebuild the full-rate background from its closed-loop quantised deltas (lossy)."""
    if len(section) < 12:
        raise ValueError("full-mode stream lacks its background section")
    rows, cols, dmax = struct.unpack("!IIf", section[:12])
    ds = WAVEFORM_CODEC_BACKGROUND_DOWNSAMPLE
    if rows != (T if ds > T else T // ds) or cols != N:
        raise ValueError("WaveformCodec background dimensions disagree with the header")
    first = np.frombuffer(section[12 : 12 + 4 * cols], dtype=">f4").astype(np.float32)
    if len(first) != cols or not np.all(np.isfinite(first)):
        raise ValueError("invalid WaveformCodec background first row")
    step = _background_step(dmax, quantize_bits)
    if not np.isfinite(step) or step <= 0:
        raise ValueError("invalid WaveformCodec background delta scale")
    quantized = np.frombuffer(
        _inflate(section[12 + 4 * cols :], rows * cols), dtype=np.int8
    ).reshape(rows, cols)
    half = 1 << (quantize_bits - 1)
    if np.any(quantized[0]) or np.any(quantized < -half) or np.any(quantized >= half):
        raise ValueError("invalid WaveformCodec background code")
    recon: np.ndarray[Any, Any]
    if native is not None:
        recon = np.asarray(
            native.waveform_codec_reconstruct_background(
                np.ascontiguousarray(quantized), np.ascontiguousarray(first), float(step)
            ),
            dtype=np.float32,
        )
    else:
        recon = np.empty((rows, cols), dtype=np.float32)
        recon[0] = first
        for t in range(1, rows):
            recon[t] = recon[t - 1] + quantized[t].astype(np.float32) * step
    if cols > 1:
        recon = np.cumsum(recon, axis=1, dtype=np.float32)
    if not np.all(np.isfinite(recon)):
        raise ValueError("non-finite WaveformCodec reconstructed background")
    if rows == T:
        return recon
    full = np.repeat(recon, ds, axis=0)
    waveform = np.empty((T, N), dtype=np.float32)
    waveform[: full.shape[0]] = full
    waveform[full.shape[0] :] = recon[-1]
    return waveform


def _background_step(dmax: float, quantize_bits: int) -> np.float32:
    """Quantisation step that maps the largest delta onto the largest positive code.

    The codes run from ``-half`` to ``half - 1``. Use at least one as the
    divisor for one-bit packets. Feedback can require more steps than a
    single bounded code permits, even at higher precisions.
    """
    return np.float32(dmax / max((1 << quantize_bits) // 2 - 1, 1))


def _zigzag(values: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Map signed integers onto non-negative ones (0, -1, 1, -2 to 0, 1, 2, 3)."""
    mapped: np.ndarray[Any, Any] = np.where(values >= 0, 2 * values, -2 * values - 1).astype(
        np.int64
    )
    return mapped


def _unzigzag(values: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Invert ``_zigzag``."""
    signed: np.ndarray[Any, Any] = np.where(
        values % 2 == 0, values // 2, -(values + 1) // 2
    ).astype(np.int64)
    return signed


def _encode_lossless_channel(x: np.ndarray[Any, Any]) -> bytes:
    """Encode one channel of integer samples exactly.

    The samples are first mapped onto small integer levels, by whichever of
    two mappings gives the shorter stream: an affine lattice
    ``offset + step * level`` (``step`` the gcd of the offsets), or the index
    into the channel's sorted table of used values (useful when a 10-bit ADC
    is scaled to 16 bits by a non-integer factor, so no lattice exists).
    """
    offset = int(x.min())
    step = int(np.gcd.reduce(x - offset)) or 1
    affine = struct.pack("!BiI", 0, offset, step) + _encode_levels((x - offset) // step)
    table = np.unique(x)
    indexed = (
        struct.pack("!BI", 1, len(table))
        + b"".join(SpikeCodec._encode_varint(int(v)) for v in _zigzag(np.diff(table, prepend=0)))
        + _encode_levels(np.searchsorted(table, x).astype(np.int64))
    )
    return indexed if len(indexed) < len(affine) else affine


def _encode_levels(levels: np.ndarray[Any, Any]) -> bytes:
    """Predict integer levels with the best fixed polynomial and Rice-code the residuals."""
    order = min(
        range(min(WAVEFORM_CODEC_LOSSLESS_MAX_ORDER, len(levels) - 1) + 1),
        key=lambda k: int(np.abs(np.diff(levels, n=k)).sum()),
    )
    firsts = [int(np.diff(levels, n=j)[0]) for j in range(order)]
    residuals = _zigzag(np.diff(levels, n=order))
    head = struct.pack("!B", order) + b"".join(
        SpikeCodec._encode_varint(int(v)) for v in _zigzag(np.asarray(firsts, dtype=np.int64))
    )
    return head + _rice_encode(residuals)


def _decode_lossless_channel(section: bytes, T: int) -> np.ndarray[Any, Any]:
    """Decode a Rice channel and validate its level mapping and predictor."""
    kind = section[0]
    if kind == 1:
        (n_table,) = struct.unpack("!I", section[1:5])
        pos = 5
        if not 1 <= n_table <= min(65536, len(section) - pos):
            raise ValueError("lossless value table length is impossible for its section")
        entries: list[int] = []
        value = 0
        for _ in range(n_table):
            code, pos = _read_waveform_varint(section, pos, 64)
            value += (code >> 1) ^ -(code & 1)
            if not -32768 <= value <= 32767:
                raise ValueError("lossless value table sample outside the int16 range")
            if entries and entries[-1] >= value:
                raise ValueError("lossless value table must be strictly increasing")
            entries.append(value)
        table = np.asarray(entries, dtype=np.int64)
    elif kind == 0:
        offset, step = struct.unpack("!iI", section[1:9])
        if step == 0:
            raise ValueError("lossless level mapping step must be positive")
        pos = 9
    else:
        raise ValueError("invalid lossless level mapping")
    order = section[pos]
    pos += 1
    if order > WAVEFORM_CODEC_LOSSLESS_MAX_ORDER or order >= max(T, 1):
        raise ValueError("invalid lossless predictor order")
    firsts = []
    for _ in range(order):
        code, pos = _read_waveform_varint(section, pos, 64)
        firsts.append((code >> 1) ^ -(code & 1))
    current = _unzigzag(_rice_decode(section[pos:], T - order))
    for degree, first in reversed(list(enumerate(firsts))):
        # A difference of order k over int16-derived levels is bounded by
        # 65535 * 2**k. With uint32 rows this also keeps cumsum inside int64.
        bound = 65535 << degree
        if abs(first) > bound or np.abs(current).max() > 2 * bound:
            raise ValueError("lossless predictor exceeds its int16 level range")
        current = np.concatenate(([first], first + np.cumsum(current)))
    if kind == 1:
        if current.min() < 0 or current.max() >= n_table:
            raise ValueError("lossless level outside the value table")
        return np.asarray(table[current], dtype=np.int64)
    min_level = -((32768 + offset) // step)
    max_level = (32767 - offset) // step
    if current.min() < min_level or current.max() > max_level:
        raise ValueError("lossless samples outside the int16 range")
    return np.asarray(current * step + offset, dtype=np.int64)


def _rice_encode(u: np.ndarray[Any, Any]) -> bytes:
    """Block-adaptive Rice coding of non-negative integers in three bit streams."""
    n = len(u)
    block = WAVEFORM_CODEC_LOSSLESS_BLOCK
    escape = WAVEFORM_CODEC_LOSSLESS_ESCAPE
    n_blocks = -(-n // block)
    padded = np.zeros(n_blocks * block, dtype=np.int64)
    padded[:n] = u
    valid = (np.arange(n_blocks * block) < n).reshape(n_blocks, block)
    candidates = np.arange(WAVEFORM_CODEC_LOSSLESS_MAX_RICE_K + 1)
    quotients = padded.reshape(n_blocks, block)[:, :, None] >> candidates
    plain = quotients < escape
    cost = np.where(plain, quotients + 1 + candidates, escape + 1 + 32) * valid[:, :, None]
    ks = cost.sum(axis=1).argmin(axis=1).astype(np.uint8)
    k = np.repeat(ks.astype(np.int64), block)[:n]
    q = u >> k
    is_plain = q < escape
    unary_len = np.where(is_plain, q, escape) + 1
    unary = np.ones(int(unary_len.sum()), dtype=np.uint8)
    unary[np.cumsum(unary_len) - 1] = 0
    width = np.where(is_plain, k, 0)
    starts = np.cumsum(width) - width
    owner = np.repeat(np.arange(n), width)
    bit_index = np.arange(int(width.sum())) - np.repeat(starts, width)
    remainder_bits = ((u[owner] >> (width[owner] - 1 - bit_index)) & 1).astype(np.uint8)
    escapes = u[~is_plain].astype(">u4")
    section: bytes = (
        struct.pack("!III", len(unary), len(remainder_bits), len(escapes))
        + ks.tobytes()
        + np.packbits(unary).tobytes()
        + np.packbits(remainder_bits).tobytes()
        + escapes.tobytes()
    )
    return section


def _rice_decode(data: bytes, n: int) -> np.ndarray[Any, Any]:
    """Invert ``_rice_encode`` for ``n`` values."""
    block = WAVEFORM_CODEC_LOSSLESS_BLOCK
    escape = WAVEFORM_CODEC_LOSSLESS_ESCAPE
    n_unary, n_rem, n_esc = struct.unpack("!III", data[:12])
    n_blocks = -(-n // block)
    pos = 12
    ks = np.frombuffer(data[pos : pos + n_blocks], dtype=np.uint8).astype(np.int64)
    pos += n_blocks
    unary_bytes = -(-n_unary // 8)
    unary = np.unpackbits(np.frombuffer(data[pos : pos + unary_bytes], dtype=np.uint8))[:n_unary]
    pos += unary_bytes
    rem_bytes = -(-n_rem // 8)
    rem_bits = np.unpackbits(np.frombuffer(data[pos : pos + rem_bytes], dtype=np.uint8))[:n_rem]
    pos += rem_bytes
    escapes = np.frombuffer(data[pos : pos + 4 * n_esc], dtype=">u4").astype(np.int64)
    if pos + 4 * n_esc != len(data):
        raise ValueError("lossless Rice section has the wrong length")
    if ks.size and int(ks.max()) > WAVEFORM_CODEC_LOSSLESS_MAX_RICE_K:
        raise ValueError("lossless Rice parameter out of range")
    zeros = np.flatnonzero(unary == 0)
    if len(zeros) != n or (n and zeros[-1] + 1 != n_unary) or n_esc > n:
        raise ValueError("lossless Rice section has the wrong number of values")
    q = np.diff(np.concatenate(([-1], zeros))) - 1
    if np.any(q > escape):
        raise ValueError("lossless Rice quotient out of range")
    k = np.repeat(ks, block)[:n]
    is_plain = q < escape
    width = np.where(is_plain, k, 0)
    if int(width.sum()) != n_rem or int((~is_plain).sum()) != n_esc:
        raise ValueError("lossless Rice section is inconsistent")
    owner = np.repeat(np.arange(n), width)
    bit_index = np.arange(n_rem) - np.repeat(np.cumsum(width) - width, width)
    weights = rem_bits.astype(np.int64) << (width[owner] - 1 - bit_index)
    remainder = np.bincount(owner, weights=weights, minlength=n).astype(np.int64)
    values: np.ndarray[Any, Any] = (q << k) | remainder
    values[~is_plain] = escapes
    return values
