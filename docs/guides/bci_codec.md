<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2026 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2026 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->
<!-- Contact: www.anulum.li | protoscience@anulum.li -->
<!-- SC-NeuroCore — Neural data compression guide -->

# Neural Data Compression Library

Two compression layers: raw waveform (10-bit ADC) and spike raster (binary).

The [typed catalogue](../api/spike_codec.md#discover-and-inspect) describes six
families and two additional stateful stream APIs. The legacy `get_codec`
factory serves five raster codecs; waveforms and stateful streams use their
own public interfaces. See the [wire-format reference](../reference/spike_codec_wire_formats.md)
for framing, external metadata, reset rules and native-component boundaries.

The measurements below are historical snapshots for their stated inputs.
Hardware descriptions are incomplete for some tables; those figures do not
establish a current side-by-side performance qualification of the catalogue.

## The Problem

| System | Channels | Raw Rate | Uplink | Gap | Solution |
|--------|----------|----------|--------|-----|----------|
| Neuralink N1 | 1,024 | 205 Mbps | 10-20 Mbps | 10-20x | WaveformCodec (see measured results) |
| Neuralink next-gen | 3,072 | 614 Mbps | 10-20 Mbps | 30-60x | WaveformCodec + better bg |
| Neuropixels 2.0 | 384 | 77 Mbps | storage | archival | WaveformCodec `lossless` |
| Closed-loop BCI | 256-1024 | 51-205 Mbps | on-chip | <1ms | StreamingCodec |

## WaveformCodec: Raw Electrode Compression (NEW)

End-to-end pipeline from raw 10-bit ADC to compressed telemetry bytes:

```text
Raw ADC (T, N, 10-bit)
    |
    +-- Spike Detection (MAD noise est. + threshold crossing)
    |       -> spike_times, spike_snippets
    |
    +-- Spike Timing -> ISI + Huffman (LOSSLESS)
    |       -> ~0.3% of compressed output
    |
    +-- Spike Snippets -> Template Library + Quantized Residuals
    |       -> ~7% of compressed output (16 templates learned)
    |
    +-- Background LFP -> 16x downsample + delta + quantize + zstd/zlib
            -> ~92% of compressed output
```

```python
from sc_neurocore.spike_codec import WaveformCodec

codec = WaveformCodec(
    threshold_sigma=4.5,   # finite positive spike threshold
    snippet_samples=48,    # waveform clip size, 1-255 samples
    max_templates=16,      # template library size, 1-65535 entries
    quantize_bits=4,       # background quantization, 1-8 bits
)

# Compress raw electrode data
data, result = codec.compress(raw_waveform)  # (T, N) int16/float
print(f"{result.compression_ratio:.1f}x, {result.n_spikes_detected} spikes detected")
```

`raw_waveform` must be a finite, non-empty two-dimensional array with time on
axis 0 and channels on axis 1. NaN/Inf samples, vectors, empty recordings, and
header-unsafe constructor ranges fail before compression state is derived.

### Modes and decoding

| Mode | Kept | Exact? |
|------|------|--------|
| `spike` | spike times | spike times exact; no waveform |
| `waveform` | spike times + template-coded snippets | lossy |
| `full` (default) | + downsampled background | lossy |
| `lossless` | every int16 sample (streaming coder) | exact |
| `lossless_rice` | every int16 sample (earlier block Rice coder) | exact |

```python
codec = WaveformCodec(mode="lossless")
data, result = codec.compress(raw_int16)          # integer samples in the int16 range
decoded = WaveformCodec.decompress(data)          # any mode
assert decoded.lossless_waveform and (decoded.waveform == raw_int16).all()
```

`lossless` stores the recording with the streaming lossless coder described
below (`adc_bits=None` detects the ADC width; pass it to fix it).
`lossless_rice` keeps the earlier coder: each channel mapped onto its ADC
levels (an affine lattice or the table of values used), the best fixed
polynomial predictor of order 0-3 and block-adaptive Rice codes. Streams
(format `WFC2`) end with a CRC-32; a corrupted stream raises `ValueError`
instead of decoding. `decompress(..., max_samples=...)` (default `2**28`)
refuses headers declaring more samples before allocating.

### Streaming lossless coder

`LosslessStreamEncoder` and `LosslessStreamDecoder`
(`sc_neurocore.spike_codec.waveform_stream`) code a live multi-channel stream
window by window. State persists across windows, so prediction and
probabilities carry on from packet to packet, and every packet decodes to
exactly the samples that were encoded. Each packet adds about 9 bytes per
channel group (a 4-byte length and the range-coder flush), so short packets
cost little only when many channels share a group:

| Stream (10-bit challenge recordings) | 1 ms packets | 10 ms packets |
|--------------------------------------|-------------:|--------------:|
| 1024 channels, one group (replayed, 2 s) | 3.4646x | 3.4668x |
| one channel, first 1000 samples of one file | 1.94x | (one 1000-sample packet: 3.23x) |

The 1024-channel row is one Xeon E5-2640 core on 2026-10-22; the single-channel
row is from the independent review of the coder. Both ratios count
packet bytes only; the 3.457x below codes each whole file as one packet.

```python
from sc_neurocore.spike_codec.waveform_stream import (
    LosslessStreamDecoder, LosslessStreamEncoder, detect_adc_bits,
)

bits = detect_adc_bits(first_window)               # e.g. 10 for a 10-bit ADC
encoder = LosslessStreamEncoder(1024, bits, groups=8)
decoder = LosslessStreamDecoder(1024, bits, groups=8)
for window in windows:                             # (samples, 1024) int16, e.g. 20 rows = 1 ms
    packet = encoder.encode(window)
    assert (decoder.decode(packet, len(window)) == window).all()
```

1. Each sample maps to its ADC level; the exact int16 value of a level is
   sent once per channel group.
2. Levels are numbered densely: a level far rarer than both neighbours (an
   ADC missing code) leaves the numbering, so a signal crossing it moves by
   one rank instead of two; encoder and decoder apply the same rule to the
   same counts.
3. A sign-sign LMS filter of order 16 predicts the next rank difference.
4. An adaptive binary tree with an Elias-gamma escape codes the prediction
   error through an LZMA-style binary range coder.

The Rust CPU engine and the pure-Python reference write identical packets
for the same configuration. Rust runs independent channel groups in
parallel. Contradictory ADC values and framing errors leave stream state
usable. Invalid coded content stops decoding until `reset()`. Call
`reset()` on both endpoints at a shared stream boundary. For a lost
packet, discard the old sequence and agree on a new boundary.

An engine wheel built with the Cargo `gpu` feature also accepts
`backend="gpu"` on the waveform encoder. It needs exactly one group per
channel and a positive `gpu_max_samples`. Windows may contain fewer rows
than that capacity, including the final short window. The GPU produces the
same bytes as the CPU encoder for those groups. Decode on Rust CPU or with
the Python reference.

```python
encoder = LosslessStreamEncoder(
    64, adc_bits=16, groups=64, backend="gpu", gpu_max_samples=173
)
decoder = LosslessStreamDecoder(64, adc_bits=16, groups=64, backend="rust")
adapter_name, graphics_api = encoder.device
for window in windows:  # At most 173 rows by 64 channels per packet.
    packet = encoder.encode(window)
    assert (decoder.decode(packet, len(window)) == window).all()
```

For Rust callers, `codecs::waveform_stream_gpu::GpuStreamEncoder` accepts
1–65,535 channels, ADC widths of 1–16 bits, and a maximum window that fits a
nonzero `u32`. Actual capacity also depends on the device's buffer and
storage-binding limits. An invalid shape, capacity refusal or contradictory
ADC value allows a corrected window to continue the same sequence. After a
device or readback failure, start a new encoder and coordinate a new stream
with the receiver.

Set `SC_GPU_ADAPTER` to a substring of the physical adapter's name. The
reported graphics API identifies the execution path. The published AMD and
NVIDIA Linux results use Vulkan and WGSL. Run the physical contract tests and
compare setup, transfer, packet readback and CPU decoding on your workload.

```bash
cargo test --locked --features gpu --test waveform_stream_gpu -- --test-threads=1
```

See the [waveform streaming comparison](../benchmarks/BENCHMARKS.md#lossless-waveform-streaming-backends)
for the complete path measured on a 64-electrode recording.

### Complete Python and Rust containers

Use `WaveformCodec(backend="rust")` and
`WaveformCodec.decompress(packet, backend="rust")` to use the installed
whole-container implementation. Both backends support all five WFC2 modes
and read the legacy WFCX spike raster. Rust applies the same threshold
calculation, template correlation, float32 rounding and reconstruction.

Python writes residual and background sections with Zstandard level 19
when the `zstandard` package is installed. It does the same through the
standard library's `compression.zstd` when Python links zlib-ng, as
CPython 3.14 does on Windows, because zlib-ng writes different DEFLATE
bytes from the classic zlib the Rust writer uses. Otherwise both write zlib
level 9. In each case Python asks the Rust writer for the same format, so a
Rust wheel with the default `waveform-zstd` feature writes the same section
format; the installed-codec acceptance compares the packet bytes. Python
reads both formats with either Zstandard reader, and
`sc_neurocore.spike_codec.waveform_compression.section_method()` reports the
writer this interpreter uses. Installing
PyWavelets enables db4 background denoising for `full` mode, including when
Rust encodes the packet. The decoder detects zstd from the frame magic.

See the [Rust API and standalone example](../api/rust-engine.md#whole-waveform-containers)
and [paired container measurements](../benchmarks/BENCHMARKS.md#whole-waveform-containers).

### Measured on the Neuralink compression-challenge data

The public challenge data (`data.zip`, 743 single-electrode WAV files, about
62.6 minutes at 19,531 Hz, 10-bit levels in 16-bit samples, 146,800,526
bytes) was retrieved from the Internet Archive copy of the original Neuralink
URL; its SHA-1 matches the archive's record of the original. The challenge
asks for lossless compression; its ratio is original file bytes divided by
compressed bytes. Measured 2026-10-22 on one workstation, one file at a time:

| Codec | Ratio | Exact |
|-------|-------|-------|
| `WaveformCodec(mode="lossless")` (WAV header stored verbatim) | **3.457x** | all 743 files byte-identical after decoding |
| `WaveformCodec(mode="lossless_rice")` (WAV header stored verbatim) | 3.33x | all 743 files byte-identical after decoding |
| `xz -9e` | 2.75x | yes |
| `zstd -19` | 2.48x | yes |
| `WaveformCodec(mode="full")`, median-centred input | 48.3x | no: RMS error 551 ADC units against a signal RMS of 3,234 |
| `WaveformCodec(mode="spike")`, median-centred input | 3,118x | spike times only (7,729 spikes detected in 62.6 min) |

Time for the whole 62.6 minutes of recordings on the same workstation
(Python 3.12, one core), both backends producing identical bytes:

| Step | NumPy backend | Rust backend |
|------|---------------|--------------|
| `lossless` encode | not timed (reference only) | 3.6 s |
| `lossless` decode | not timed (reference only) | 3.0 s |
| `lossless_rice` encode | 86.4 s | 10.1 s |
| `lossless_rice` decode | 6.2 s | 1.6 s |
| `full` encode | 41.4 s | 1.2 s |
| `spike` encode | 10.5 s | 0.38 s |

Other lossless coders on the same 743 files, built from source and measured
the same way (every file decoded and compared; coder binaries not counted):

| Coder | Ratio |
|-------|-------|
| FLAC `-8` on the int16 files / on the 10-bit levels | 1.40x / 2.94x |
| WavPack `-hh -x6` (int16 / levels) | 1.50x / 3.39x |
| Monkey's Audio 13.43 `-c4000` (int16 / levels) | 1.50x / 3.41x |
| phoboslab brainwire (delta + Rice) | 3.355x |
| hxrdxk neuralink-codec (sign-sign LMS + range coder, priors tuned to this data) | 3.463x |
| Sac `--normal --sparse-pcm` (offline, about 2 CPU-seconds per 5 s file) | 3.466x |
| Sac `--high --sparse-pcm` (offline, about 34 CPU-seconds per 5 s file) | 3.470x |

On the level files the ADC table was given to the audio coders for free. All
ratios in this table code each file as one packet (the challenge's framing);
there our coder is within 0.2-0.4 % of the best offline results, and unlike
them it also streams (short packets cost little with many channels per
group, see above). The noise in these recordings (about 4.6 bits per sample
after prediction) bounds every lossless coder near 3.5x.

Real-time speed of the streaming coder, pure Rust, one channel group,
measured 2026-10-22: one core of a Xeon E5-2640 codes 1024 channels at
19,531 Hz with 1 ms windows in 1.69 ms (encode) and 1.64 ms (decode) per window
(real-time factor 0.60), so two cores carry 1024 channels; channel groups
spread larger arrays over more cores. A GTX 1060 runs the GPU encoder at
real-time factors 2.6 (1024 channels) and 1.15 (4096 channels) with 10 ms
windows (one workstation, other jobs running).

The lossy ratios are not comparable with the challenge, which requires every
sample back. The spike-mode ratio depends on the detector: without removing
each file's DC offset the detector finds only 1,864 spikes in the same data.

### Spike-event layer for narrow links (Bluetooth)

A Bluetooth-class link cannot carry broadband electrode data, but BCI decoders
use far less: which channels crossed a spike threshold in each short bin, and
the spike-band power. `SpikeEventEncoder` and `SpikeEventDecoder`
(`sc_neurocore.spike_codec.spike_events`) compute and code both from raw int16
samples, window by window:

```python
import wave

import numpy as np

from sc_neurocore.spike_codec import SpikeEventDecoder, SpikeEventEncoder

with wave.open("recording.wav", "rb") as recording:
    if recording.getsampwidth() != 2:
        raise ValueError("expected a PCM16 recording")
    channels = recording.getnchannels()
    rate = recording.getframerate()
    encoder = SpikeEventEncoder(channels, rate, timing="sample", power_bins=20)
    settings = encoder.settings
    decoder = SpikeEventDecoder(
        channels,
        settings["bin_samples"],
        timing="sample",
        power_bins=settings["power_bins"],
        groups=settings["groups"],
    )
    rows = max(1, round(rate * 0.010))
    while pcm := recording.readframes(rows):
        samples = np.frombuffer(pcm, dtype="<i2").reshape(-1, channels)
        packet = encoder.encode(samples)
        window = decoder.decode(packet, len(samples))
        print(window.first_bin, window.events.sum(), window.first_period, len(window.power))
```

This uses the default filters for a high-rate acquisition. Lower sample rates
require cutoffs appropriate to the recorded band. Both endpoints report their
effective `backend`. Keep the window row count and packet order. A final
partial bin or power period produces no output until a later window completes
it. Reset both endpoints at the start of a new recording. Reset clears filter
history, warm-up and adaptive coding. This event stream carries detected
crossings and filtered amplitude summaries. It discards the original waveform.

If a group header or body arrives incomplete, retry the entire intact
packet with the original row count on the same decoder. A nonzero residual
after the last symbol is a content error. Stop processing that recording
and reset both ends at the next independent boundary. Protect raw packets
with an outer integrity check because some changes still decode as valid
symbols.

- Detection: second-order Butterworth high-pass at 250 Hz with Q14
  coefficients; noise from a streaming estimate of the median of the filtered
  `|y|` (steps shrinking from 1/32 to 1/4096 over a 100 ms warm-up); an event
  is a downward crossing of `-4.5 * median / 0.6745`, at most one per channel
  per refractory period (default one bin). `timing="sample"` adds each event's
  sample offset inside its bin.
- Spike-band power: mean `|z|` of the high-passed signal through a 1000 Hz
  second-order low-pass, every `power_bins` bins, shifted right by
  `power_shift` (6 turns int16 units of a 10-bit ADC into ADC levels).
- Coding: per channel and bin one adaptive binary decision with a 16-bit
  probability (rare events cost little when nothing happens), the optional
  offsets through an adaptive tree, band power as zigzagged differences, all
  through the range coder of the lossless coder. All arithmetic is integer, so
  the Rust engine and the pure-Python reference write identical packets.

Current measurements compare detector, encoder and decoder wall time on
the same recordings in Python and Rust. See the
[recorded event stream benchmarks](../benchmarks/BENCHMARKS.md#recorded-spike-event-streams).

Historical detector study on the 743 challenge recordings (2026-10-22):

- Rate with the defaults: 4.9 events/s per channel on average, median 0.61;
  52 % of the channels exceed 0.5 events/s. Window lengths do not change the
  events.
- Synthetic spikes of known shape (the median raw waveform around detected
  events) added at 10 Hz to 186 of the recordings: share found by this
  detector / by an offline float reference (scipy Butterworth, global median of
  the whole file, same threshold and refractory period):

  | Spike size (noise SD) | 3 | 4 | 5 | 6 | 8 |
  |------------------------|---|---|---|---|---|
  | This detector | 8.9 % | 36.6 % | 73.7 % | 95.1 % | 99.9 % |
  | Offline reference | 8.6 % | 36.0 % | 73.8 % | 95.5 % | 99.9 % |

  Events not injected and not present before: 6-11 per 186 five-second
  recordings. On the unmodified recordings the two detectors share 15,546
  events (this detector 18,002, reference 22,038); the differences are
  crossings near the threshold, which the streaming noise estimate places
  slightly differently from a median over the whole file.
- Bit rate for 1024 channels (recordings replayed and time-shifted), 1 ms
  bins:

  | Content | 1 ms packets | 10 ms packets |
  |---------|-------------:|--------------:|
  | events | 111 kbit/s | 51 kbit/s |
  | events with sample offsets | 131 kbit/s | 71 kbit/s |
  | events + band power every 20 ms (`power_shift=6`) | 217 kbit/s | 157 kbit/s |

  Each packet costs about 9 bytes of framing and coder flush per group, so
  packets of 10 ms or more (Bluetooth sends at connection intervals anyway)
  keep 1 ms timing at half the rate of 1 ms packets in those replays.

`WaveformCodec`'s `spike` and `waveform` modes threshold the unfiltered signal,
where the field potential inflates the noise estimate (1,864 spikes in the
62.6 minutes instead of about 18,000); use the spike-event layer for spike
detection.

### Measured Results (synthetic 1024-channel, 1 second at 20 kHz)

`examples/demo_waveform_codec.py --channels 1024 --duration 1.0`, `full` mode,
format `WFC2`, measured 2026-10-22 (the previous format `WFCX` gave 89.7x on
the same synthetic data; the earlier 24x figure on this page was stale).
Encoding one second of 1024 channels took 1.11 s with the Rust backend and
7.9 s with the NumPy backend; in the Rust run about 0.5 s is zstd level 19
in Python:

| Metric | Value |
|--------|-------|
| Raw data | 40,960,000 bytes (328 Mbit) |
| Compressed | 442,002 bytes (3.5 Mbit) |
| **Compression ratio** | **92.7x** (lossy) |
| Spikes detected | 1,931 |
| Templates learned | 16 |
| Spike timing | exact |
| Bluetooth capacity | 15 Mbit/s |
| **Fits in uplink** | **YES (24% used)** |

The demo's channel-count table scales the measured 1024-channel ratio
linearly; it is an extrapolation, not a measurement per channel count. On
real recordings the ratio is far lower (see the Neuralink measurement above).

### Run the Demo

```bash
python examples/demo_waveform_codec.py --channels 1024 --duration 1.0
```

## Five Raster Codecs Through One Factory

`recommend_codec` is a deterministic configuration heuristic. It does not
measure a recording or guarantee processing latency; `firing_rate` is retained
for compatibility and does not affect the result. Use `list_codec_descriptors`
and `probe_codec` for the complete catalogue and explicit runtime availability.

```python
from sc_neurocore.spike_codec import get_codec, recommend_codec, list_codecs

# Select a raster configuration with the documented heuristic
name = recommend_codec(n_channels=1024, firing_rate=2.0, latency_ms=5.0)
codec = get_codec(name)

# Or pick directly
codec = get_codec("predictive", alpha=0.005)

# Raster codecs: compress(spikes) → (bytes, result), decompress(bytes, T, N) → spikes
data, result = codec.compress(spikes)
recovered = codec.decompress(data, T, N)
```

| Codec | Best For | Strategy | Measured Compression |
|-------|----------|----------|---------------------|
| `isi` (auto entropy) | General purpose | ISI + varint/Huffman | 401x at 0.1%, 8.8x at 30% |
| `predictive` (context) | Structured data | Markov context + XOR | 25.5x on bursty (3x over ISI) |
| `predictive` (lfsr) | Binary spike rasters | Q8.8 rate tracking, 16-bit LFSR | Python and Rust packet parity |
| `delta` | Neural probes | Inter-channel XOR residuals | [Measured by group size](../benchmarks/BENCHMARKS.md#inter-channel-delta-codec-in-python-and-rust) |
| `streaming` | Independent raster windows | Bitmask frames | Measure complete frame size and latency |
| `aer` (adaptive) | Address-event rasters | Event list, auto-invert >50% | Device and transport adapters require qualification |

### Competitive Benchmarks (measured, all lossless)

In this historical 2,000 × 64 raster comparison, ISI with automatic
entropy selection wrote smaller packets than zlib-9 at each tested rate.

| Firing Rate | ISI (auto) | zlib-9 | lzma | Advantage |
|-------------|-----------|--------|------|-----------|
| 0.1% | **401x** | 359x | 194x | +12% over zlib |
| 1% | **78x** | 65x | 48x | +20% over zlib |
| 5% | **24x** | 19x | 20x | +28% over zlib |
| 10% | **16x** | 12x | 13x | +30% over zlib |
| 30% | **8.8x** | 7.0x | 7.8x | +24% over zlib |

Context predictor on structured data (periodic bursts):

| Predictor | Ratio | Accuracy |
|-----------|-------|----------|
| ISI (no prediction) | 8.6x | — |
| EMA | 8.5x | 90% |
| **Context (Markov)** | **25.5x** | 97.8% |

Realistic SpikeInterface benchmarks (physiological spike trains):

| Scenario | Best Codec | Ratio |
|----------|-----------|-------|
| Neuropixels 10 units 1-5 Hz | ISI | 457x |
| BCI-scale 50 units 0.5-3 Hz | ISI | 756x |
| High-density 100 units 1-10 Hz | ISI | 317x |

These are spike-raster ratios (binary events already detected). They are not
comparable with Neuralink's compression challenge, which asks for lossless
compression of the raw electrode samples (see the measured results above).

## ISI Codec (Baseline)

Inter-spike interval encoding uses LEB128 variable-length integers or
canonical Huffman coding. The encoder defaults to Python when the Rust
extension is absent. Use the same API for either backend and inspect
`codec.backend` to see which implementation ran.

```python
from sc_neurocore.spike_codec import SpikeCodec

codec = SpikeCodec(mode="lossless")
data, result = codec.compress(spikes)
reconstructed = codec.decompress(data, *spikes.shape)
print(codec.backend)
print(result.summary())
```

## Predictive Codec (BCI Implants)

Encode XOR residuals with four predictor choices:

- **`ema`** (default): float EMA rate tracking + threshold comparison. Simple, fast.
- **`lfsr`**: Q8.8 fixed-point rate and an LFSR comparator.
- **`context`**: a per-channel context predictor controlled by `context_bits`.
- **`world_model`**: a NumPy autoregressive predictor included in the base wheel.
  Its [packets](../reference/spike_codec_wire_formats.md#predictive-xor-containers)
  require matching NumPy, BLAS and math-library builds, numerical thread
  settings and CPU floating-point behaviour on both endpoints. Use EMA,
  LFSR or context when the encoder and decoder profiles differ.

Select `backend="python"` for the reference predictors and residual codec.
With a matching engine, `backend="rust"` uses native EMA, LFSR and context
kernels and native ISI. The world-model path shares NumPy probability
evaluation and can use a native weight update. In quantised mode the
predictor sees the compact raster after merging complete timing bins.

```text
Encoder:                          Decoder:
  predict → XOR → ISI encode       ISI decode → XOR → recover
      ↑                                              ↑
      └── update(actual)                 update(recovered) ──┘
```

Encoder and decoder start from the same packet parameters and update from the same recovered samples.

```python
from sc_neurocore.spike_codec import PredictiveSpikeCodec

# Float EMA mode (default)
codec = PredictiveSpikeCodec(alpha=0.005, threshold=0.5)
data, result = codec.compress(spikes)
print(f"{result.compression_ratio:.1f}x, accuracy: {result.prediction_accuracy:.1%}")

# Fixed-point LFSR predictor
codec_hw = PredictiveSpikeCodec(predictor="lfsr", alpha_q8=1, seed=0xACE1)
data_hw, result_hw = codec_hw.compress(spikes)
print(f"LFSR: {result_hw.compression_ratio:.1f}x")
```

### Hardware Mapping

The LFSR predictor has these candidate hardware operations. Shared building
blocks do not establish a synthesised whole-codec implementation:

| Operation | Candidate building block |
|-----------|--------------------------|
| LFSR pseudo-random | `sc_bitstream_encoder.v` |
| Q8.8 rate update | Shift-add accumulator |
| Comparator (LFSR < rate) | Comparator bank |
| XOR (actual vs predicted) | XOR gate array |
| ISI encoder | Counter and shift register |

The shared LFSR polynomial is x^16 + x^14 + x^13 + x^11 + 1.
The [repository-wide formal source inventory](../tutorials/21_formal_verification.md)
contains 93 SymbiYosys proof jobs and 603 formal statements
(410 assert, 133 assume, 60 cover), counted from Git-tracked sources under
`hdl/formal` and the inline `FORMAL` properties in `hdl/sc_neurocore_top.v`.
These source counts do not establish that every proof job has
passed, end-to-end codec equivalence or a synthesised whole-codec implementation.
Predictor state resets for each batch; lossless raster recovery requires
`base_mode="lossless"`.

## Delta Codec (Neural Probes)

Exploits spatial correlation on probe arrays. Groups channels, picks reference
(highest spike count), XOR-encodes others as delta residuals.

Use `backend="rust"` to require the native DSCX path or `backend="python"`
for the reference. The default selects the available complete backend.
Both write the same packet format and require the original raster dimensions
for lossless decoding.

```python
from sc_neurocore.spike_codec import DeltaSpikeCodec

# Neuropixels: 384 channels, nearby electrodes correlated
codec = DeltaSpikeCodec(group_size=8)
data, result = codec.compress(spikes)
print(f"{result.compression_ratio:.1f}x, delta sparsity: {result.mean_delta_sparsity:.1%}")
```

## Streaming Codec (Real-Time)

Fixed-size time windows, each independently decodable. The acquisition
duration is `window_size / sample_rate`; processing and transport add latency
and require separate measurement.

```python
from sc_neurocore.spike_codec import StreamingSpikeCodec

# 1ms windows at 20kHz = 20 samples per frame
codec = StreamingSpikeCodec(window_size=20)
data, result = codec.compress(spikes)

# Frame-level API for real-time use
frame = codec.compress_frame(window)  # single window
recovered = codec.decompress_frame(frame)
```

The codec can select Rust automatically when it is installed. For
continuous acquisition, use `iter_compress` with a chunk source and advance
it when the transport is ready for another frame. The final frame contains
the remaining rows without padding. The receiver can use `iter_decompress`
with complete frames from the transport. A closed iterator releases the
buffer and stops pulling input.

## AER Codec (Neuromorphic)

Address-Event Representation: compact (timestamp_delta, neuron_id) event stream.
It uses AERX or AERI raster packets. Python and Rust share this wire format,
and the UDP adapter translates the active positions to transport events.
Packet size includes framing, address widths and timestamp escapes.
[Localhost UDP example](../tutorials/50_aer_communication.md#sending-a-compressed-raster).

```python
from sc_neurocore.spike_codec import AERSpikeCodec

codec = AERSpikeCodec()
data, result = codec.compress(spikes)
print(f"{result.compression_ratio:.1f}x, {result.n_events} events, "
      f"{result.bytes_per_event:.1f} bytes/event")
```

## Codec Selection Guide

```python
from sc_neurocore.spike_codec import recommend_codec

# Auto-recommend based on constraints
name = recommend_codec(
    n_channels=1024,
    firing_rate=2.0,        # Hz per neuron
    latency_ms=5.0,         # max acceptable latency
    correlated=False,       # nearby channels correlated?
    neuromorphic=False,     # target is neuromorphic hardware?
)
```

Decision logic:

1. Neuromorphic target → `aer`
2. Latency ≤ 1ms → `streaming`
3. Correlated channels, N ≥ 16 → `delta`
4. High channel count (N ≥ 64) → `predictive`
5. Default → `isi`

## API Reference

::: sc_neurocore.spike_codec.registry
    options:
      show_source: true
      members:
        - get_codec
        - list_codecs
        - recommend_codec
