<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2026 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2026 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->
<!-- Contact: www.anulum.li | protoscience@anulum.li -->
<!-- SC-NeuroCore — Spike codec tutorial -->

# Tutorial 70: Spike Codec Library

Compress spike trains for BCI telemetry, neural probes, neuromorphic routing,
and independent streaming frames. Five raster codecs share the legacy factory;
the waveform family and two stateful stream APIs have separate contracts.
Use the [typed catalogue](../api/spike_codec.md#discover-and-inspect) to discover
all eight families, their 18 variants and actual native-component availability.
The [wire reference](../reference/spike_codec_wire_formats.md) records the
metadata, state and compatibility requirements for each interface.

Before encoding a NumPy masked array, check `np.ma.is_masked(samples)`.
If it returns true, resolve the missing observations at the source.
Calling `np.asarray` first would discard the mask and expose the hidden values.

## The Bandwidth Problem

Raw bit rate is channel count × sample rate × bits per sample. An
illustrative 1,024-channel acquisition at 20,000 samples per second and
10 bits per sample produces 204.8 Mbit/s before framing. Include
packet headers and the intended frame size when measuring a recording.
[Measured packet sizes and processing times](../benchmarks/BENCHMARKS.md#installed-codec-catalogue).

Choose a codec based on which data the consumer needs to recover.

| Input and required output | Family to try |
| --- | --- |
| Binary raster with original sample timing | ISI, predictive, delta or AER in a lossless configuration |
| Binary raster in independently decodable frames | Streaming raster |
| Complete waveform in a self-contained packet | WFC2 `lossless` or `lossless_rice` |
| Per-window waveform samples with continuous codec state | Lossless waveform stream |
| Detected events with sample offsets or band power | Spike-event stream |

## Quick Start — Select a Raster Configuration

`recommend_codec` applies a deterministic configuration heuristic. It does not
measure the data, backend speed or end-to-end latency. `firing_rate` is retained
for compatibility and does not change its selection.

```python
import numpy as np
from sc_neurocore.spike_codec import get_codec, recommend_codec

# Synthetic binary raster with 103 time rows and 32 channels.
rng = np.random.default_rng(42)
spikes = (rng.random((103, 32)) < 0.02).astype(np.int8)

# Apply the raster configuration heuristic
name = recommend_codec(
    n_channels=spikes.shape[1],
    firing_rate=2.0,      # Hz per neuron
    latency_ms=5.0,       # max acceptable latency
    correlated=False,     # nearby channels correlated?
    neuromorphic=False,   # target is neuromorphic hardware?
)
print(f"Recommended: {name}")

codec = get_codec(name)
data, result = codec.compress(spikes)
recovered = codec.decompress(data, *spikes.shape)
assert np.array_equal(recovered, spikes)  # lossless
print(f"{result.compression_ratio:.1f}x compression")
```

## Codec 1: ISI (Baseline)

Inter-spike interval encoding. Entropy defaults to `auto`, which selects
canonical Huffman above 3% event density and LEB128 varints otherwise.
Explicit `entropy="varint"` and `entropy="huffman"` are also available.
The default `backend="auto"` uses the Rust engine when installed and otherwise
uses Python. Both implementations read each other's packets.

```python
from sc_neurocore.spike_codec import SpikeCodec

codec = SpikeCodec(mode="lossless")
data, result = codec.compress(spikes)
print(result.summary())
assert np.array_equal(codec.decompress(data, *spikes.shape), spikes)

# Lossy mode: quantise timing
codec_lossy = SpikeCodec(mode="lossy", timing_precision=5)
data_lossy, result_lossy = codec_lossy.compress(spikes)
complete_bins = len(spikes) // 5
bins = codec_lossy.decompress(data_lossy, complete_bins, spikes.shape[1])
expected = spikes[:complete_bins * 5].reshape(complete_bins, 5, -1).any(axis=1)
assert np.array_equal(bins, expected)
```

Each output bin covers five original samples. The encoder merges events in
the same bin and drops the incomplete final block. Keep the timing precision
with the packet so consumers can recover the original time scale.

Compare the complete packet size on your own sparse raster before choosing
an entropy mode; compression ratios depend on the recording and framing.

## Codec 2: Predictive (BCI Implants)

The default EMA predictor estimates each channel's firing rate. The codec
XORs predictions with actual spikes and compresses the residual. Bursts or
other recurring patterns can make the residual sparser than the input.

The catalogue also exposes fixed-point `lfsr`, binary `context` and
autoregressive `world_model` predictors. All four work in the base wheel.
[World-model packets](../reference/spike_codec_wire_formats.md#predictive-xor-containers)
require matching NumPy, BLAS and math-library builds, numerical thread
settings and CPU floating-point behaviour on both endpoints. Use EMA,
LFSR or context when the encoder and decoder profiles differ.

Select `backend="python"` for reference execution, or `backend="rust"` with
a matching engine wheel. The Rust world model uses NumPy for probability
evaluation and a native weight update. See the
[paired benchmarks](../benchmarks/BENCHMARKS.md#predictive-codec-python-and-rust-timing)
for the measured workloads and hardware.

```python
from sc_neurocore.spike_codec import PredictiveSpikeCodec

codec = PredictiveSpikeCodec(
    alpha=0.005,      # EMA smoothing (0.001-0.01 for 20kHz)
    threshold=0.5,    # predict spike if rate > threshold
    backend="auto",
)
data, result = codec.compress(spikes)
print(f"{result.compression_ratio:.1f}x, "
      f"prediction accuracy: {result.prediction_accuracy:.1%}")

recovered = codec.decompress(data, *spikes.shape)
assert np.array_equal(recovered, spikes)
```

Architecture:

```text
Encoder: actual → predict → XOR → ISI encode → bytes
                    ↑
                    └── update(actual)

Decoder: bytes → ISI decode → XOR → recover → spikes
                               ↑
                    predict ────┘
                      ↑
                      └── update(recovered)
```

Compare the complete packet size and latency on your recordings before
choosing a predictor.

## Codec 3: Delta (Neural Probes)

Delta groups neighbouring channels and selects the most active channel in
each group as its reference. The residual raster keeps that channel unchanged
and stores the XOR of each other channel with the reference. ISI encodes the
whole residual raster, including the reference channels. Channels that fire
together can produce sparse residuals.

```python
from sc_neurocore.spike_codec import DeltaSpikeCodec

# Give each eight-channel group the same events to illustrate correlation.
probe_spikes = np.repeat(spikes[:, ::8], 8, axis=1)
codec = DeltaSpikeCodec(group_size=8)
data, result = codec.compress(probe_spikes)
assert np.array_equal(codec.decompress(data, *probe_spikes.shape), probe_spikes)
print(f"{result.compression_ratio:.1f}x, "
      f"delta sparsity: {result.mean_delta_sparsity:.1%}, "
      f"{result.n_groups} groups of {result.group_size}")
```

The default backend selects the complete Rust codec if available. Use
`backend="python"` to run the reference implementation. Either backend
can decode the packet using the original time and channel counts.

Use for spatially correlated rasters and compare its complete packet size with
ISI on the same data. Group size must be in 1–256, including after mutation.
[Measured packet sizes and timing](../benchmarks/BENCHMARKS.md#inter-channel-delta-codec-in-python-and-rust).

## Codec 4: Streaming (Real-Time BCI)

Fixed-size time windows, each independently decodable. No inter-frame
dependencies. `window_size / sample_rate` is the acquisition duration of a
frame; encoding, transport and decoding add latency and require measurement.

```python
from sc_neurocore.spike_codec import StreamingSpikeCodec

# 1ms windows at 20kHz = 20 samples per frame
codec = StreamingSpikeCodec(window_size=20)

# Batch compress
data, result = codec.compress(spikes)
assert np.array_equal(codec.decompress(data), spikes)
print(f"{result.n_frames} frames, max {result.max_frame_bytes} bytes/frame")

window = spikes[:20]
frame_bytes = codec.compress_frame(window)
recovered_window = codec.decompress_frame(frame_bytes)
assert np.array_equal(recovered_window, window)
```

Use the pull API when a source can supply chunks on demand. The encoder
buffers a single window across chunks. The last frame preserves the exact
remaining rows.

```python
chunks = (spikes[start:start + 13] for start in range(0, len(spikes), 13))
frames = codec.iter_compress(chunks)
windows = list(codec.iter_decompress(frames))
assert len(windows[-1]) == 3
assert np.array_equal(np.concatenate(windows), spikes)
```

Close an iterator to cancel it. Start a new iterator to reset the buffered
state, and resume decoding at a known frame boundary after an error.
Both backends produce the same SSCF and standalone frame bytes.

## Codec 5: AER (Neuromorphic Routing)

Address-Event Representation stores sample deltas and variable-width
neuron addresses. The codec uses AERI silence events for dense inputs.
Use `send_aer_packet` and `receive_aer_packet` from `sc_neurocore.comm`
to translate between raster packets and absolute UDP timestamps.

```python
from sc_neurocore.spike_codec import AERSpikeCodec

codec = AERSpikeCodec(timestamp_bits=16)
data, result = codec.compress(spikes)
assert np.array_equal(codec.decompress(data), spikes)
print(f"{result.n_events} events, "
      f"{result.bytes_per_event:.1f} bytes/event, "
      f"{result.compression_ratio:.1f}x")
```

This interface encodes binary rasters. Physical-device and camera
interoperability need their own adapters and execution evidence.

## Codec 6: WFC2 waveform containers

`lossless` and `lossless_rice` recover every int16 sample from a complete
packet. The `full` mode recovers lossy snippets and background, `waveform`
recovers snippets on a zero baseline, and `spike` recovers the detected
spike raster. The [reconstruction recipe](../guides/spike_codec_cli.md#measure-waveform-reconstruction)
compares file sizes and per-channel sample error on the same recording.

```python
from sc_neurocore.spike_codec import WaveformCodec

rows = np.arange(173)
samples = np.column_stack((rows % 31 - 15, rows % 17 - 8)).astype(np.int16)
samples[25, 0] = 1500
samples[120, 1] = -1500

for mode in ("lossless", "lossless_rice"):
    waveform_codec = WaveformCodec(mode=mode)
    packet, _ = waveform_codec.compress(samples)
    restored = waveform_codec.decompress(packet)
    assert restored.lossless_waveform
    assert np.array_equal(restored.waveform, samples)
```

## Codec 7: Lossless waveform stream

Feed the windows in sequence to the same encoder and decode with the matching
channel count, ADC width and grouping. Keep the row count with each packet.
Construct a fresh encoder and decoder for an independent recording.

```python
from sc_neurocore.spike_codec import LosslessStreamDecoder, LosslessStreamEncoder

channels = samples.shape[1]
encoder = LosslessStreamEncoder(channels, adc_bits=16, groups=2)
decoder = LosslessStreamDecoder(channels, adc_bits=16, groups=2)
sample_windows = [samples[start:start + 64] for start in range(0, len(samples), 64)]
restored_windows = [decoder.decode(encoder.encode(window), len(window)) for window in sample_windows]
assert np.array_equal(np.concatenate(restored_windows), samples)
```

## Codec 8: Spike events and band power

The encoder filters the input and records detected events in completed
bins. In sample timing, offsets give sample positions within each bin.
A power period spans the configured number of bins. Keep the decoder
settings and window lengths with the packets.

```python
from sc_neurocore.spike_codec import SpikeEventDecoder, SpikeEventEncoder

event_encoder = SpikeEventEncoder(
    channels, sample_rate_hz=20_000, bin_samples=5, timing="sample", power_bins=3,
    warmup_samples=0,
)
event_decoder = SpikeEventDecoder(channels, bin_samples=5, timing="sample", power_bins=3)
event_windows = [
    event_decoder.decode(event_encoder.encode(window), len(window)) for window in sample_windows
]
events = np.concatenate([window.events for window in event_windows])
power = np.concatenate([window.power for window in event_windows])
assert events.shape == (len(samples) // 5, channels)
assert power.shape == (len(samples) // 15, channels)
```

Use the [recording codec commands](../guides/spike_codec_cli.md) to write
these results to files. The [wire format reference](../reference/spike_codec_wire_formats.md)
describes the metadata and state to keep with a standalone packet.

## Comparing the Five Raster Codecs

```python
from sc_neurocore.spike_codec import get_codec, list_codecs

for name in list_codecs():
    codec = get_codec(name)
    data, result = codec.compress(spikes)
    np.testing.assert_array_equal(codec.decompress(data, *spikes.shape), spikes, strict=True)
    print(f"{name:>12}: {result.compression_ratio:>8.1f}x  "
          f"({len(data):>8,} bytes)")
```

From the repository root, run the comparison with the installed package.
The second command also needs the matching Rust engine.

```bash
python examples/codec_benchmark.py
python examples/codec_benchmark.py --backend both
```

The script uses seed 42 and reports the fraction of occupied raster cells.
The sample clocks and latency targets below are simulation inputs.

| Synthetic raster | Rows × channels | Sample rate | Latency target | Heuristic |
| --- | ---: | ---: | ---: | --- |
| Independent sparse events | 20,000 × 1,024 | 20 kHz | 5 ms | Predictive |
| Correlated groups of eight | 10,000 × 384 | 30 kHz | 5 ms | Delta |
| Neuromorphic routing | 5,000 × 256 | 20 kHz | 5 ms | AER |
| Independent 20-sample frames | 2,000 × 128 | 20 kHz | 1 ms | Streaming |

The ratio divides one bit per raster cell by the complete packet size
in bits. Each encoder must report lossless mode and each decoder must
recover the original int8 array exactly. Silence can survive a lossy
timing change, so an exact match alone would miss that case.
Paired runs also require identical bytes and decoding in both directions.
All codecs tied for the smallest packet appear together. The heuristic
can choose a larger packet to meet a framing or routing requirement.

Each time covers one warm call on the entire raster. The 1 ms target
describes the acquisition time for 20 samples at 20 kHz. It does not
establish end-to-end latency. Use the
[recording codec benchmark](../guides/spike_codec_cli.md#measure-both-backends)
for repeated measurements on your recording.

### Compare packet sizes on the same input

The density sweep compares automatic ISI coding with zlib and XZ.
The burst cases use the same first 32 columns so that you can see
how adding 32 channels changes the size of the packet. The last
command requires SpikeInterface and generates one column per sorted unit.

```bash
python examples/codec_benchmark_suite.py --workload density --backend python
python examples/codec_benchmark_suite.py --workload bursts-32 --backend both
python examples/codec_benchmark_suite.py --workload bursts-64 --backend both
python examples/codec_benchmark_realistic.py --backend both --json-lines
```

Use `--json-lines` with either script to get one record per raster.
Compare the input hash and shape first, then check the complete byte
counts. The [measured examples](../benchmarks/BENCHMARKS.md#16-spike-codec-library)
give the seeds, software versions and packet sizes for both implementations.

## Hardware Mapping

The predictive algorithm uses these operations. This is an illustrative
mapping, not a synthesised whole-codec implementation or a gate-count result:

| Operation | Candidate building block |
|-----------|--------------------------|
| EMA update | Shift-add accumulator |
| Threshold compare | Comparator bank |
| XOR (actual vs predicted) | XOR gate array |
| ISI encoder | Counter and shift register |

Verilog building blocks in `hdl/`: `sc_aer_encoder.v`, `sc_lif_neuron.v`,
`sc_bitstream_encoder.v`.

The clocked `sc_aer_encoder.v` serves each lowest-index pending address once,
with a service-cycle timestamp. Pending spike bits coalesce, and clearing the
served bit takes precedence over a simultaneous spike on that bit. A downstream
queue must accept the encoder's one-event-per-clock cadence.

## Next Steps

- [Spike Codec Library Guide](../guides/bci_codec.md) — architecture details, parameter tuning
- [API Reference](../api/spike_codec.md) — full class documentation
- [AER Communication](50_aer_communication.md) — AER-over-UDP protocol
- [Predictive Coding](26_predictive_coding.md) — SC predictive coding layer (Conjecture C9)
