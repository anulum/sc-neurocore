<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2026 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2026 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->
<!-- Contact: www.anulum.li | protoscience@anulum.li -->
<!-- SC-NeuroCore — Neural data compression guide -->

# Neural Data Compression Library

Choose what the receiver must recover. An archive may need every electrode
sample. A spike decoder may need only a binary raster or event times and
band power. The [typed catalogue](../api/spike_codec.md#discover-and-inspect)
describes eight families and 18 variants. The `get_codec` factory serves
five raster codecs. Waveforms and stateful streams have their own public
interfaces. See the [wire formats](../reference/spike_codec_wire_formats.md)
for framing, external metadata and when to reset the stream.

## Electrode data rates

Multiply the channel count by the sample rate and the bits stored per value.
For 1,024 channels at 20,000 Hz, tightly packed 10-bit samples would take
204.8 Mbit/s. Storing the same readings in 16-bit words takes 327.68 Mbit/s
(40,960,000 bytes per second). A float32 array uses twice that memory.
The ADC resolution alone does not tell you how many bytes travel over a link.

For a complete packet of `B` bytes covering `T` samples per channel at `fs` Hz,
the payload rate is `8 * B * fs / (T * 1_000_000)` Mbit/s. Allow additional
capacity for transport overhead and check the reconstruction on your data.
Older measurements below apply only to the stated inputs and machines.

## WaveformCodec for electrode samples

In `full` mode the encoder detects events separately on each channel and
stores their sample positions using inter-spike intervals with variable-length
integers or Huffman coding. It approximates the surrounding snippets with
templates and quantised residuals. It also codes the background after masking
the event windows and averaging complete blocks of 16 samples when available.
In a multichannel recording the writer corrects the background at each
electrode using the steps already sent for the earlier channels. This
keeps a series of small changes visible even when each adjacent difference
would round to zero. Channel order still affects the step and the size of
the packet. Check the error on each electrode in acquisition order.
The [WFC2 packet](../reference/spike_codec_wire_formats.md#wfc2-waveform-container-and-legacy-wfcx)
includes all three sections and 36 bytes for the header, lengths and checksum.

```python
import numpy as np
from sc_neurocore.spike_codec import WaveformCodec

raw_waveform = np.zeros((800, 2), dtype=np.int16)
raw_waveform[200:203, 0] = [-2000, 4000, -2000]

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
raw_int16 = raw_waveform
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

### Using both streams in the closed loop

The source checkout includes `sc_neurocore.interfaces.bci_closed_loop`.
Its `ClosedLoopBCITemplate` defaults to `spike`. To send the reconstructed
background as well, pass `ClosedLoopBCIConfig(n_channels=64,
waveform_mode="full", quantize_bits=4)` to the template and call
`process_window` on an array with 64 columns. The result carries the
waveform packet in `compressed_waveform` and a separate event packet in
`aer_payload`. The loop detects those events on the input samples. Its
default feedback sink is a software emulator.

With the installed package, use `scpn_neurocore.build_datastream_packet`
with the samples, the event raster and an `on_encoded` callback to retain
the pair of byte strings. Pass that pair as `encoded_streams` to
`scpn_neurocore.decode_datastream_payload` along with the matching
`packet.to_bridge_dict()`. Preserve the order (waveform, events) and
set `max_samples` to the allowed total across all channels. Keep the
event raster separate from events detected by the waveform codec. Their
detectors can disagree even when both packets decode correctly.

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

For a live stream, use 16 bits unless you know that the ADC mapping
preserves every possible sample at a smaller width. A silent first
window can make `detect_adc_bits` report just one bit. That estimate
applies only to the samples it saw. A later window containing both
0 and 1 can then fail to encode. For a complete recording, you can
call `detect_adc_bits` on the entire recording before encoding it.

```python
import numpy as np

from sc_neurocore.spike_codec.waveform_stream import (
    LosslessStreamDecoder,
    LosslessStreamEncoder,
)

windows = [
    np.zeros((20, 1024), dtype=np.int16),
    np.arange(3 * 1024, dtype=np.int16).reshape(3, 1024),
]
bits = 16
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

Build the Python engine wheel with its default Cargo features and `gpu`
to use `backend="gpu"` on the waveform encoder. It needs exactly one group per
channel and a positive `gpu_max_samples`. Windows may contain fewer rows
than that capacity, including the final short window. The GPU produces the
same bytes as the CPU encoder for those groups. Decode on Rust CPU or with
the Python reference.

On a CPU alone, the 64 channels can share one group to save memory. Each
group needs its own tables of ADC levels. When the engine provides the GPU
encoder, the example uses 64 groups on both devices, compares each packet
byte for byte and decodes the GPU packet. Opening the encoder checks that
the host has a suitable adapter.

```python
import numpy as np
from sc_neurocore.spike_codec import LosslessStreamDecoder, LosslessStreamEncoder, probe_codec

gpu_windows = [
    np.arange(rows * 64, dtype=np.int16).reshape(rows, 64)
    for rows in (173, 20, 3)
]
use_gpu = "gpu" in probe_codec("lossless_stream").encoder_only_backends
groups = 64 if use_gpu else 1
cpu_encoder = LosslessStreamEncoder(64, adc_bits=16, groups=groups)
stream_encoder = cpu_encoder
if use_gpu:
    stream_encoder = LosslessStreamEncoder(
        64, adc_bits=16, groups=groups, backend="gpu", gpu_max_samples=173
    )
    adapter_name, graphics_api = stream_encoder.device
    print(adapter_name, graphics_api)

stream_decoder = LosslessStreamDecoder(64, adc_bits=16, groups=groups)
for window in gpu_windows:  # At most 173 rows by 64 channels per packet.
    packet = stream_encoder.encode(window)
    if use_gpu and packet != cpu_encoder.encode(window):
        raise ValueError("The GPU and CPU packets differ")
    np.testing.assert_array_equal(stream_decoder.decode(packet, len(window)), window, strict=True)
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

Check `probe_codec("waveform", "full").backend_choices` for the installed
writer. If the engine predates channel feedback, `backend="auto"` can
use its signal kernels and complete the packet in Python. In this case
`native_scope` reports `signal_kernels`. Install the matching engine for
`backend="rust"`. The packet layout and reader are unchanged. Compare
reconstructed samples when upgrading, since re-encoding the same input
can change the packet bytes.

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
PyWavelets enables db4 background denoising on each electrode before
adjacent differencing in `full` mode, including when Rust encodes the
packet. The decoder detects zstd from the frame magic.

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
samples, window by window. Supply an uncompressed 16-bit PCM file named
`recording.wav` in the working directory. The recording reader checks the
declared frame count and PCM layout before the first packet. At 20 kHz,
200 rows span 10 ms. The detector spends the first 100 ms estimating noise,
so a short input can yield power readings with no events.

```python
from collections.abc import Iterator
from pathlib import Path

from sc_neurocore.cli.codec.recording import (
    RecordingOptions, open_recording_source, recording_header,
)
from sc_neurocore.spike_codec import SpikeEventDecoder, SpikeEventEncoder, SpikeEventWindow


def read_spike_windows(path: Path) -> Iterator[SpikeEventWindow]:
    """Read one PCM16 WAV in bounded packets and yield decoded events and power."""
    options = RecordingOptions("spike_events", variant="sample", frame_rows=200)
    with open_recording_source(path, options) as recording:
        header = recording_header(path, recording, options)
        rate = recording.sample_rate_hz
        if rate is None:
            raise ValueError("A recording with a sample rate is required")
        encoder = SpikeEventEncoder(recording.channels, rate, timing="sample", power_bins=20)
        settings = encoder.settings
        decoder = SpikeEventDecoder(
            recording.channels,
            settings["bin_samples"],
            timing="sample",
            power_bins=settings["power_bins"],
            groups=settings["groups"],
        )
        for samples in recording.windows(header.frame_sizes()):
            packet = encoder.encode(samples)
            yield decoder.decode(packet, len(samples))


for window in read_spike_windows(Path("recording.wav")):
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

The `spike`, `waveform` and `full` modes of `WaveformCodec` detect events
on the unfiltered signal. Slow variations can increase the noise estimate.
Use the spike-event layer for the filtered, stateful detector described above.

### Electrode packet size and reconstruction error

Run the example from a source checkout with the package installed. Try
`--backend rust` with a matching native engine. Omit `--json` for text output.

```bash
python examples/demo_waveform_codec.py --channels 1024 --duration 0.0125 --quantize 4 --backend python --json
python examples/demo_waveform_codec.py --channels 1024 --duration 0.02 --quantize 6 --backend rust --json
```

The example generates complete time steps at 20,000 Hz by default. It rounds
the requested duration down to a whole number of samples and uses that interval
for `payload_mbps`. A packet fits when its rate is at most `--budget-mbps`
(default 15). For example, 25,548 bytes over 250 steps take
`25_548 * 8 * 20_000 / (250 * 1_000_000) = 16.35072` Mbit/s.

Each synthetic recording below uses 1,024 channels of Gaussian noise and
artificial pulses, with seed 42. For these short intervals the generator
adds one pulse per channel. The detector finds 707 events in 250 steps and
748 in 400. The example checks every decoded event against the unfiltered
detector rule at 4.5 times the estimated noise. This verifies the event
positions in the packet, without assuming the detector found every pulse.
The example rejects a threshold that overflows or rounds to zero in
float32, even if the argument itself is a finite positive number.

Both writers used `full` mode, 48-sample snippets and at most 16 templates.
Within each configuration Python and Rust produced identical packets.
Both readers reconstructed the same float32 values. The last two columns
give the root mean square and maximum absolute errors over **all** samples,
in microvolts. The input RMS was 61.53 µV at 12.5 ms and 57.78 µV at 20 ms.

| Sections and filter | ms | Bits | Python bytes | Rust bytes | Mbit/s | RMS error (µV) | Peak error (µV) |
|---|---:|---:|---:|---:|---:|---:|---:|
| zlib alone | 12.5 | 4 | 26,654 | 26,654 | 17.05856 | 48.50 | 296.79 |
| zlib alone | 12.5 | 6 | 30,462 | 30,462 | 19.49568 | 48.16 | 296.94 |
| zlib alone | 12.5 | 8 | 33,442 | 33,442 | 21.40288 | 48.15 | 294.24 |
| zlib alone | 20 | 4 | 30,118 | 30,118 | 12.04720 | 48.40 | 290.80 |
| zlib alone | 20 | 6 | 36,880 | 36,880 | 14.75200 | 48.02 | 296.00 |
| zlib alone | 20 | 8 | 41,890 | 41,890 | 16.75600 | 48.01 | 298.41 |
| Zstandard and PyWavelets | 12.5 | 4 | 25,548 | 25,548 | 16.35072 | 48.50 | 296.74 |
| Zstandard and PyWavelets | 12.5 | 6 | 29,132 | 29,132 | 18.64448 | 48.17 | 292.42 |
| Zstandard and PyWavelets | 12.5 | 8 | 32,787 | 32,787 | 20.98368 | 48.15 | 294.33 |
| Zstandard and PyWavelets | 20 | 4 | 28,313 | 28,313 | 11.32520 | 48.41 | 290.80 |
| Zstandard and PyWavelets | 20 | 6 | 34,445 | 34,445 | 13.77800 | 48.03 | 296.00 |
| Zstandard and PyWavelets | 20 | 8 | 40,699 | 40,699 | 16.27960 | 48.01 | 298.41 |

At 15 Mbit/s a 12.5 ms interval allows 23,437 whole bytes. The
4-, 6- and 8-bit packets shown for that interval all exceed the limit.
Try `--quantize 2` in the first command and compare `fits_budget`,
`rmse_uv` and `peak_error_uv` before choosing a precision.

At 20 ms the link allows 37,500 bytes per interval. Both the 4-bit and
6-bit packets fit. At 6 bits, zlib leaves 620 bytes for transport
overhead. Zstandard with PyWavelets leaves 3,055 bytes. Account for
framing and retransmissions when sizing the link. For continuous capture
at this setting the encoder must sustain 50 packets per second. Measure
encoding time and queue growth on the target hardware as well.

For the 20 ms example with Zstandard and PyWavelets, increasing the
precision from 4 to 6 bits costs 6,132 bytes. RMS error falls by
0.38 µV, while peak error rises from 290.80 to 296.00 µV.
At 8 bits the rate reaches 16.27960 Mbit/s and exceeds the budget.

All 748 detected events survived at 4 bits, yet the RMS error was
83.8% of the input RMS. The encoder accounts for the corrections
already sent for earlier electrodes. Averaging the background over
16 samples still removes detail within each block. The effect on
[recorded EEG](../benchmarks/BENCHMARKS.md#whole-waveform-containers)
also depends on filtering. [Measure your own recording](spike_codec_cli.md#measure-waveform-reconstruction)
and use a lossless mode when every integer sample matters.

The [packet measurements](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/results/waveform_example.json)
include the input and output digests and software versions. The runs used
two Intel Xeon E5-2640 processors, Ubuntu 24.04.5 and CPython 3.14.11.
The first configuration used zlib 1.4 without wavelets. The second used
`zstandard` 0.26.0 and PyWavelets 1.10.0 (the module reported 1.8.0).
Both compression and filtering changed between configurations.

## Five Raster Codecs Through One Factory

Run the raster examples in order. The first creates the binary
`spikes` array used by the five codecs below.

`recommend_codec` is a deterministic configuration heuristic. It does not
measure a recording or guarantee processing latency; `firing_rate` is retained
for compatibility and does not affect the result. Use `list_codec_descriptors`
and `probe_codec` for the complete catalogue and explicit runtime availability.

```python
import numpy as np
from sc_neurocore.spike_codec import get_codec, recommend_codec

T, N = 43, 384
spikes = np.zeros((T, N), dtype=np.int8)
spikes[::5, ::16] = 1

# Select a raster configuration with the documented heuristic
sample_rate_hz = 20_000
mean_rate = float(spikes.mean()) * sample_rate_hz
suggested = recommend_codec(n_channels=N, firing_rate=mean_rate, latency_ms=5.0)
recommended = get_codec(suggested)
recommended_packet, result = recommended.compress(spikes)
recommended_raster = recommended.decompress(recommended_packet, T, N)
np.testing.assert_array_equal(recommended_raster, spikes, strict=True)

# Compare the default moving average with an eight-bit history per channel
custom = get_codec("predictive", predictor="context", context_bits=8)
custom_packet, details = custom.compress(spikes)
np.testing.assert_array_equal(custom.decompress(custom_packet, T, N), spikes, strict=True)
print(suggested, recommended.predictor, len(recommended_packet), "bytes")
print(suggested, custom.predictor, len(custom_packet), "bytes")
```

| Raster family | What to compare on your data |
| --- | --- |
| `isi` | Start with automatic entropy selection. Keep the complete packet with its header and channel counts. |
| `predictive` | Compare EMA, LFSR, context and the world model on the same sequence. Look at residual packet size as well as prediction accuracy. |
| `delta` | Vary the [group size](../benchmarks/BENCHMARKS.md#inter-channel-delta-codec-in-python-and-rust) when adjacent channels share spikes. |
| `streaming` | Choose a frame length that fits the acquisition budget. Measure processing time and the cost of partial frames separately. |
| `aer` | Check the address list and any extra transport framing required by your receiver. |

### How to compare compression ratios

Count one bit per cell in a binary raster. Divide the number of cells
by eight times the complete packet size in bytes. Keep the same input
shape and values when comparing encoders. If you use a byte compressor,
try both packed bits and the original int8 array.

In the [density sweep](../benchmarks/BENCHMARKS.md#16-spike-codec-library),
the first raster has 2,000 rows, 64 columns and 134 spikes. The ISI
packet occupies 319 bytes, so the ratio is
`128000 / (8 * 319) = 50.16` after rounding. Counting the storage
of the int8 array instead would give a figure eight times as large.
At the highest density in the sweep, zlib on packed bits wrote the
smallest file.

A generated spike train gives one raster column per sorted unit.
Its ratio depends on the sample clock and includes silence between
events. Once detection has discarded the waveform, an exact raster
round trip cannot recover the electrode voltages. Use the
[whole waveform measurements](../benchmarks/BENCHMARKS.md#whole-waveform-containers)
when you need to preserve every sample.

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
- **`lfsr`** predicts a spike only when the 16-bit register falls below the
  rate, so the cap of 255 allows at most 254 predictions of a spike per
  65,535-step cycle. Use `ema` unless you need the `lfsr` sequence.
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

With the default `alpha_q8=1` shown above, the `lfsr` rate stays at zero
because even the largest first update rounds down to zero (`255 >> 8`).
The residual then equals the original raster, and lossless decoding
recovers every spike.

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
contains 95 SymbiYosys proof jobs and 663 formal statements
(456 assert, 127 assume, 80 cover), counted from Git-tracked sources under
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

# Encode the last three rows without padding.
window = spikes[40:]
frame = codec.compress_frame(window)
recovered = codec.decompress_frame(frame)
np.testing.assert_array_equal(recovered, window)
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
