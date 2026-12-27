<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2026 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2026 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->
<!-- Contact: www.anulum.li | protoscience@anulum.li -->
<!-- SC-NeuroCore — Codec wire formats and compatibility -->

# Codec wire formats and compatibility

This reference describes the current Python formats and the real Rust
components used by those interfaces. The [catalogue API](../api/spike_codec.md)
is the machine-readable discovery surface. Its descriptions do not select a
backend or certify decoder security, hardware support or performance.

The packet formats carry no missing-value mask. Python encoders check
for masked observations before passing samples to the selected backend.
A zero is a recorded value, including a silent raster cell.

All integer fields below are unsigned and big-endian unless stated otherwise.
T means time rows and N means channels. Raster samples are binary; timestamps
are zero-based sample indices. Sampling rate, channel identifiers and original
file metadata are external. These representations have different framing
contracts and cannot be substituted merely because both contain events.

## Current API and native scope

| Interface | Encode / decode | Required external decode arguments | Rust component scope |
|---|---|---|---|
| ISI | SpikeCodec.compress / decompress | T, N | Complete varint and Huffman raster packet encoder and decoder |
| Predictive | PredictiveSpikeCodec.compress / decompress | T, N | EMA, LFSR and context kernels, world-model weight update, and embedded ISI residual packet |
| Delta | DeltaSpikeCodec.compress / decompress | T, N and matching timing precision for lossy packets | Complete DSCX encoder and decoder, including group references, XOR and ISI residuals |
| Raster frames | StreamingSpikeCodec.compress / decompress | None for the whole container or individual frames | SSCF container and standalone frame encoding and decoding |
| AER | AERSpikeCodec.compress / decompress | None by default | AERX and AERI raster packet encoding and decoding |
| Waveform | WaveformCodec.compress / classmethod decompress | None; decoder backend selected separately | Complete WFC2 container and legacy WFCX spike reader |
| Lossless stream | LosslessStreamEncoder.encode / LosslessStreamDecoder.decode | Matching channels, ADC bits, groups, samples per packet and preceding state | Complete packet encoder/decoder |
| Event stream | SpikeEventEncoder.encode / SpikeEventDecoder.decode | Matching channels, bin samples, timing, power bins, groups, samples per packet and preceding state | Complete event/power packet pipeline |

All eight families accept `backend="auto"`, `"python"` and `"rust"`.
Use `probe_codec` to check the selected variant in the installed environment.
The raster iterators manage input chunks in Python and pass frames to the
selected backend. The AER adapter handles UDP transport separately from
raster packet coding.

Predictive packets use a Python container around the predictor and ISI
residual coder. Explicit Rust selection requires native support for both
stages. For the world model, both paths compute probabilities with NumPy.
The Rust path updates the weights and codes the residual. At precision
greater than one, compare decoded events on the [quantised grid](#predictive-xor-containers).

For waveforms, `probe_codec` checks the container encoder and decoder
symbols. In `full` mode the encoder also needs channel feedback.
Constructing a codec checks the eight waveform kernels.
Use `WaveformCodec.native_scope` on the instance to distinguish
`container`, `signal_kernels` and `none`. With an older engine, `auto`
can use the signal kernels and encode the background in Python. A
`full` writer requested with `backend="rust"` requires a matching engine.
The reader still accepts earlier packets.

Python reads Zstandard sections with `zstandard` or the standard library's
`compression.zstd` when available. The Rust reader needs the
`waveform-zstd` feature for these sections. Reader compatibility does
not guarantee identical compressed bytes across systems. Record the
compression method and PyWavelets version when comparing writers.
See the [waveform compression guide](../guides/bci_codec.md#complete-python-and-rust-containers).

A probe reports import availability. It cannot validate arbitrary numerical
configurations. Native loader errors such as `OSError` and `RuntimeError`
appear in diagnostics and exclude automatic selection. Missing imports
allow the owning classes to fall back to Python. The catalogue propagates
errors raised during codec operations.

Static description lookup does not import the native engine or the legacy
raster factory. An embedding application's import policy can make a public
class unavailable as well as deny native loading. The probe reports both
failures; it cannot promise a Python fallback when the class itself cannot
be imported. Explicit Python waveform coding remains available when only
native extension loading is denied.

## ISI: varint and Huffman

Varint has **no magic or entropy flag**:

| Field | Bytes |
|---|---|
| T, N | uint32 each |
| For each channel: event count | Unsigned LEB128 |
| First event time, if nonempty | Unsigned LEB128 |
| Each subsequent inter-spike interval | Unsigned LEB128 |

LEB128 stores seven low bits per byte and sets bit7 when another byte follows.
The decoder requires the shortest uint32 LEB128 representation. It checks
the supplied dimensions against the packet and rejects truncated or trailing
data, out-of-range timestamps and zero intervals.

Huffman begins byte01, T:uint32, N:uint32, then count-section length:uint32,
N LEB128 event counts, first-time-section length:uint32, first event times
for nonempty channels as LEB128, and a single Huffman body for all remaining
intervals in channel order. A Huffman body is:

- Entry count:uint16. Zero means an empty body and has no following bit count.
- Each entry: symbol:int32 signed big-endian and code length:uint8.
- Bit count:uint32 and ceil(bit_count/8) bytes, most-significant bit first.

Codes are canonical, ordered by length then symbol. When building the
Huffman tree, first symbol occurrence breaks ties among leaves of equal
frequency, followed by internal nodes in creation order. The decoder
checks table entries, the exact number of intervals and zero padding.
Auto entropy selects Huffman above 3% spike density in the original raster
geometry, using the count after timing quantisation when enabled.

Compatibility limit: the current reader treats leading01 as Huffman. A raw
varint T whose high byte is01 therefore collides with that discriminator
(T from 2**24 through 2**25-1). Current encoding refuses every varint raster
with T >= 2**24 after entropy selection, including auto-selected varint.
Explicit Huffman remains available for longer rasters. Both readers accept
unambiguous legacy varint packets with T >= 2**25. Legacy varint packets
in the collision range require re-encoding from the original source.
There is no checksum or general corruption-detection guarantee.

Lossy mode with timing_precision greater than one ORs each complete block
into one bin and drops the final incomplete block. The packet retains the
original input length and stores bin indices. For resolution `p`, retained
events are assigned to bin `floor(t/p)`. The original sample is at most
`p - 1` samples after the bin's start, and events in the same bin merge.
With matching timing precision the decoder accepts the original row count
or the number of complete bins. In both layouts the output indexes bins
directly. Preserve the timing precision separately when storing packets.

## Predictive XOR containers

Each header precedes an ordinary ISI residual packet:

| Predictor | Magic | Header after magic |
|---|---|---|
| ema | PSCX | alpha:float64, threshold:float64 |
| lfsr | PSCL | alpha_q8:uint16, seed:uint16 |
| context | PSCC | history length:uint8 |
| world_model, default threshold 0.5 | PSCW | history length:uint8, alpha:float64, seed:uint16 |
| world_model, explicit threshold | PSCT | history length:uint8, alpha:float64, seed:uint16, threshold:float64 |

IEEE floating-point fields are big-endian. The decoder reads the predictor
parameters and resets the predictor for each packet. Required public arguments
are the time rows T and channel count N.

A quantised packet begins with **PSCQ**, original T:uint32 and effective
precision:uint64. One complete predictor packet follows, containing an
ordinary lossless ISI residual of the compact grid. The encoder ORs each
complete block of input rows and drops the final partial block before
predicting. The decoder can return the compact grid or the original row count
with zeros after the complete bins. Timestamps are bin indices. The effective
precision is bounded by original T plus one.

PSCW packets use threshold 0.5. Older encoders omitted any nondefault world
model threshold. Re-encode affected recordings from the original data.
Use PSCW, PSCT and quantised packets containing either for same-profile
processing. Their XOR recovery requires bitwise-equivalent NumPy probability
evaluation at every step. Retain matching NumPy, BLAS and math-library builds,
numerical thread settings and CPU floating-point behaviour. A change near the
prediction threshold can change the recovered raster while the packet framing
remains valid.

Older lossy packets without PSCQ still use the legacy reader with their
original external precision and feedback behaviour.

## Inter-channel delta

DSCX is followed by group_size:uint16, group_count:uint16, one uint8
reference index per group and the base ISI residual packet. Reference indices
are **local to each group**. The encoder selects the most active channel
(first maximum on ties) and XORs each other channel against it. Decoder T,N
remain external.

Python and Rust write and read the same DSCX representation. The group
count must equal the ceiling of N divided by group size and fit uint16.
For N=0 the count is zero. Each reference must be smaller than the actual
width of its group, including a shorter final group. Both decoders validate
this layout before reading the embedded packet.

Group size must be in 1..256 for encoding and decoding. The encoder also
checks this limit after any configuration mutation. Wider groups written
by 4.0.0 could wrap a selected reference index on serialisation; re-encode
affected data from its original source. The uint16 group_size field does not
establish support beyond this limit. Lossy operation uses the ISI body's
timing precision, which must match at decode. It bins the reference and
residuals before XOR recovery. DSCX carries no checksum.

## Independent raster frames

The whole-raster SSCF container has this 16-byte header:

| Field | Bytes |
|---|---|
| SSCF | 4 |
| window_size | uint16 |
| T | uint32 |
| N | uint16 |
| frame_count | uint32 |

Each frame contains N:uint16, W:uint16, ceil(N/8) silent-channel bitmap
bytes (channel0 in bit0), then ceil(W/8) bytes for each active channel, in
channel order. Each active mask is **little-endian**, sample0 in bit0.
A silent bit of1 omits that channel's mask.

Whole-raster encoding pads the last frame to the declared window size.
The decoder checks the declared frame count against the stored row count,
the dimensions of each frame, the mask lengths and the zero padding.
It refuses trailing bytes and reconstructs the original rows or a requested
row prefix. A supplied channel count must match the container.

`compress_frame` and `decompress_frame` exchange a standalone frame
without SSCF. The pull iterator emits these same frames and puts the actual
row count in the last frame. Frames have no persistent entropy state or
checksum. Restarting after invalid bytes requires a known boundary
from the application or transport. Window size counts samples.

## AER event/silence containers

The 17-byte header is AERX (events) or AERI (silences), T:uint32, N:uint32,
event_count:uint32 and neuron_bytes:uint8. AERI is selected above 50% raster
density. Events are ordered by time, then channel.

Each item contains dt:uint16 and neuron_id encoded in neuron_bytes
big-endian bytes. The all-FF address is reserved as an escape: add that
item's positive dt to the current sample index and keep reading without
consuming an event. The first delta starts at row zero. Ordinary items add
dt and consume one event. Equal timestamps must use increasing channel
addresses, with one event per raster position. The encoder widens
addresses to keep the escape separate from valid IDs. Encoder
`timestamp_bits` ranges from 1 to 16 and controls escape splitting.
The physical delta slot remains uint16. The decoder uses the stored
deltas and address width. It validates counts, time overflow, ordering,
address bounds and the end of the packet before reconstructing samples.
These packets carry no checksum, absolute start time or sample rate.

### UDP translation

UDP uses its existing distinct header with uint16 magic `0xAE01`, sequence,
event count and reserved word, followed by absolute uint32 ticks, uint16
neuron addresses and uint16 data. All fields are big-endian. The explicit
adapter emits active binary events with data set to zero, including for
silence-inverted AERI. It maps row `r` to `timestamp_origin +
r * ticks_per_sample`. A single transfer must fit the uint32 clock.

The application shares the raster shape, clock and sequence window using
the adapter's transfer descriptor. Sequence numbers wrap at uint16.
The receiver accepts reordering inside the described window, reports
missing packets on timeout, and refuses duplicate datagrams or inconsistent
sources. Repeated events at the same raster coordinate coalesce. The
sender puts at most 183 events into a datagram, 1472 bytes, so that it
fits an Ethernet frame with its IPv4 and UDP headers. UDP delivery and
physical device interoperability require separate application and device
validation.
See the [simulation loopback example](../guides/spike_codec_cli.md#send-a-saved-simulation-over-aer-loopback)
for the conversion from absolute monitor steps to transport ticks.
The receiver derives per-channel spike times and firing rates locally.
These report fields add no bytes to the packet.

## WFC2 waveform container and legacy WFCX

WFC2 writes a 20-byte header:

| Field | Bytes |
|---|---|
| WFC2 | 4 |
| T, N | uint32 each |
| template count, snippet count | uint16 each |
| snippet_samples, quantize_bits | uint8 each |
| ISI byte-count bit length | uint8 |
| mode | uint8 |

Mode bytes are full=0, waveform=1, spike=2, lossless_rice=3, lossless=4.
Every WFC2 packet ends with CRC-32:uint32 over all preceding packet bytes.
T*N must not exceed decoder max_samples (default 2**28) unless explicitly
overridden. This bound counts values, not bytes. Checksum failure raises
ValueError; a checksum is not authentication.

Modes 0 to 2 contain three sections. Their three uint32 byte lengths, the
20-byte header and the checksum add 36 bytes to the sum of the section sizes.

1. Spike raster: an ISI packet.
2. Snippets: template count:uint16, common scale:float32, quantised int8
   templates, ID count:uint32, LEB128 template IDs, one float32 scale per ID,
   residual scale:float32, padded residual-value count:uint32, and compressed
   nibble-packed residuals (high nibble first, value shifted by 8). Residual padding uses shifted zero.
3. Background: rows:uint32, columns:uint32, delta scale:float32, first row
   as big-endian float32 and compressed row-major int8 delta codes. In full
   mode the writer keeps all background rows for T below 16. Otherwise it
   takes the mean of each complete block of 16 rows. The reader repeats
   each reconstructed mean 16 times and extends the last one to fill any
   remaining rows. The first channel sets the reference for each row.
   The other columns store differences from the preceding channel.
   The reader first integrates each column through time, then adds the
   differences from left to right across each row. Both sums use float32.

Unused sections are empty. Snippet and background compressed payloads use
zstd or zlib. Readers identify zstd by its frame magic. Each decoded
section must match the size implied by its shape and contain one complete
compressed frame.
The mode determines the decoded result: spike returns the detected raster
and no waveform; waveform adds lossy snippets on zeros; full adds lossy
background reconstruction. Exact detected spike preservation is distinct
from preserving the original continuous waveform.

**Background prediction in full mode.** The writer optionally applies
symmetric db4 filtering to each electrode before forming the adjacent
differences. It discards detail coefficients of magnitude below 3 in
sample units. For `b` bits, let `h = 2**(b - 1)`. The stored scale is the
largest absolute change of any column between consecutive rows, with a
floor of `1e-6`. The step is the float32 value of `scale / max(h - 1, 1)`.
The first row of codes is zero because the packet already carries the
initial column values.

For each later multichannel row, the writer starts with zero cumulative
error and zero transmitted steps. At each column it adds the difference
between the target and the previous reconstructed column to the error in
float64. It divides by the step and rounds to the nearest integer, with
ties to even. Subtract the number of steps already transmitted in this
row, clip to `[-h, h - 1]` and transmit that signed code. Only the steps
actually transmitted count towards the next electrode. The writer updates
each reconstructed column with the same float32 multiply and add as the
reader. A single channel retains its original temporal predictor.

For example, with a unit step and an initially silent row, targets
`[0.5, 1.5, 1.5, 1]` at two bits yield codes `[0, 1, 1, -1]` and
samples `[0, 1, 2, 1]`. The second column can send only one positive step.
The next column carries the remaining step. At one bit the only codes
are `-1` and `0`. Clipping, float32 summation, filtering and block averaging
all affect the [sample error](../guides/bci_codec.md#electrode-packet-size-and-reconstruction-error).
The writer rejects non-finite background values after block averaging,
filtering or reconstruction, even if every input sample is finite. This
also applies to a single block with no temporal corrections. Older writers
rounded the differences independently, so re-encoding can change the
bytes. Both generations of reader use the same reconstruction rule.

Lossless modes have one uint32-length section. lossless contains
ADC_bits:uint8 followed by one lossless stream packet, groups=1, fresh state,
N channels and T samples. Container overhead is 29 bytes beyond the raw stream
packet. lossless_rice contains N uint32-length channel sections. Each channel
selects an affine mapping (kind0:uint8, offset:int32, step:uint32) or sorted
value-table mapping (kind1:uint8, count:uint32, zigzag LEB128 table deltas).
It then stores predictor order:uint8, zigzag LEB128 initial finite differences
and block Rice residual data. The implementation in waveform_codec.py defines
adaptive Rice parameters, escaped residuals and level reconstruction. Both
the Python reference and the Rust engine read and write the whole WFC2
container, including section framing, checksum and mode-specific payloads.

WFCX is legacy **read-only, spike mode only**. It has no CRC and lacks
per-snippet scales/background first-row information required for reliable
waveform reconstruction. Current writers always emit WFC2; other WFCX modes
are refused. Neither format preserves an original WAV header. Preserve file
metadata separately when byte-for-byte WAV restoration is required.

## Raw stateful lossless and event packets

For spike-event packets, the encoder carries a crossing and the filtered
amplitude total in unfinished intervals into the next call. An empty window
carries no bins or periods and does not advance the sample counter. On either
endpoint, `reset()` discards state, including unfinished intervals. Begin a
new stream at both ends together. Invalid group framing leaves the decoder
unchanged. A coded-content failure poisons the current stream, and reset is
required before decoding an independent stream.

Both formats concatenate group bodies as uint32 byte length followed by
range-coded bytes. They contain no format magic, version, dimensions, packet
sample count, reset marker or checksum. Keep a versioned application envelope
with the exact stream configuration, packet boundaries and sample counts;
concatenating packet bodies alone loses necessary metadata.

Lossless decoding needs channels, adc_bits (1..16) and groups plus samples
for each packet. Groups are contiguous channel ranges. Adaptive level
numbering, predictors and entropy state continue across windows. Even an
empty window carries each group's completed range-coder body. Use the
actual row count for a partial final window. The decoder checks the
range-coder tail and verifies that each transmitted ADC value belongs to
its declared level.

Event encoding additionally applies integer filters, warmup/noise adaptation,
threshold crossing and refractory state. The decoder needs channels,
bin_samples, timing (bin or sample), power_bins and groups. Use the encoder's
resolved settings. Results carry absolute first_bin/first_period indices,
uint8 event matrices, optional int16 in-bin offsets (-1 for absent events)
and int32 power matrices. Original waveform reconstruction is unavailable.
An unfinished bin/power period continues into the next packet; there is no
public flush operation for the last partial bin.

Preserve order and all preceding packets. Framing errors leave decoder state
unchanged. In both formats the decoder must consume the entire body of
each group and finish with a zero range-code residual. This also applies
to a group that encodes no symbols. Earlier event readers could accept a
nonzero residual. Existing encoders already write the required termination
bytes. Invalid coded content stops the decoder until `reset()`. Reset
both endpoints at the same independent stream boundary. Raw packets offer
structural checks. Use an outer integrity check and recovery protocol when
the application needs corruption or loss detection.

## Recording files

The `sc-neurocore codec` CLI stores an ordered sequence of existing codec
packets alongside the geometry and decoder settings required to read them.
The file begins with the eight bytes `SC-CODEC` and version byte `0x01`,
then an unsigned big-endian 32-bit UTF-8 JSON length. The JSON object has
fields `codec`, `variant`, `rows`, `channels`, `frame_rows`, `sample_rate_hz`
and `options`. The header is at most 4,096 bytes. A null sample rate denotes
an acquisition with no recorded rate.

Each packet is preceded by its unsigned big-endian 32-bit byte count.
The expected source row counts follow `frame_rows` up to the total
`rows`, using a shorter final frame when needed. Each packet is at most
16 MiB. The final 32 bytes are SHA-256 over the versioned header, packet
lengths and packet bytes. The reader rejects missing or trailing data.

Individual packets retain their format described above. The stateful
lossless waveform and spike-event decoders retain state across packets.
Other decoders treat each packet as an independent window.
[Recording codec commands](../guides/spike_codec_cli.md) describes the
available dataset adapters and exported result fields.

## Compatibility and implementation languages

Python is the reference interface. Rust is the native implementation language
for the components named above. Generated Go, Julia and Mojo codec files are
not supported selectable implementations. No standalone whole-container Rust
support is implied by a kernel or packet-coder capability.

Lossless waveform encoders on physical GPUs use one group per channel and
produce the same packets as the corresponding CPU encoder. Both Python and
Rust CPU decoders can read those packets. A GPU-feature Python engine exposes
the optional encoder through `backend="gpu"` and reports the selected
adapter and graphics API. Published Linux comparisons use Vulkan and WGSL
on the recorded devices and drivers.

Preserve old packets and their external metadata when changing consumers.
The catalogue does not rewrite any format, add an envelope or silently migrate
data. Cross-decode through the actual public interfaces before deploying a
new native/backend/package combination. Performance comparisons must include
the same data, framing, configuration, software versions and identified HW.

The release check replays original 4.3.0 packets for 28 workloads across
the eight families. It checks decoded values, shapes and data types,
including partial frames and state carried between stream packets.
The check runs in the Python-only installation and with the matching
Rust engine. The installed-wheel receipt identifies the wheels under
test, and the replay receipt links that receipt to the frozen packet corpus.
