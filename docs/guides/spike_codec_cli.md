<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2027 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2027 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->
<!-- Contact: www.anulum.li | protoscience@anulum.li -->
<!-- SC-NeuroCore — Recording codec commands -->

# Recording codec commands

The installed `sc-neurocore codec` command works with the same catalogue and
packets as the Python API. Single-file commands report JSON on standard
output and send processing errors as JSON to standard error with a nonzero
status. The command and the codec file header reject nonfinite JSON numbers
such as `NaN` and `Infinity`. This rule applies to metadata and reports.
Each codec defines which sample values it accepts.
Batch verification reports each file on standard output. Use
`--help` on any action to list its arguments.

```bash
sc-neurocore codec discover
sc-neurocore codec discover --probe
sc-neurocore codec inspect waveform --variant lossless
```

## Check all installed variants

Use `codec discover` for the static catalogue. It reads the descriptions
without importing NumPy or the Rust engine. Add `--probe` to check
every variant in one process. The JSON keeps the `codecs` list and adds
an `availability` list in catalogue order. Each entry has the same fields
as the `availability` object from `codec inspect` for its `name` and
`variant`. For example, list the available CPU choices for each variant:

```bash
sc-neurocore codec discover --probe | python -c '
import json, sys
for item in json.load(sys.stdin)["availability"]:
    print(item["name"], item["variant"], item["backend_choices"])
'
```

Read `diagnostics` for missing dependencies or loader errors. A successful
command reports the checks even when some backends are unavailable.
Probing checks imports and callable exports. It does not open a GPU
device or measure codec performance.

## Select an installed backend

Choose a [recording codec installation profile](install_profiles.md#recording-codec-installation).
Run `sc-neurocore codec inspect` for the variant you intend to encode.
Read `availability.backend_choices` for CPU paths that support both
directions. With the matching
engine, `auto` uses available native components. A base-only installation
uses the Python reference. Request `--backend python` or `--backend rust`
explicitly when the implementation matters for a comparison. On an
explicit Rust refusal, inspect `availability.diagnostics` and confirm
the matching wheel is installed in that Python environment. Start a new
process after installation. Encode and decode report the effective
backend and native scope.

For `waveform --variant full` an older engine may list `rust` in
`availability.decoder_only_backends`. That engine can decode and verify
WFC2 files, including those written with channel feedback. Use `auto`
or `python` to encode. The automatic writer can use Rust signal kernels
and complete the packet in Python, while the automatic reader can use the
Rust container for the entire packet.

The GPU build advertises `gpu` in
`availability.encoder_only_backends` for `lossless_stream`. The
command tries the physical adapter when encoding. For a two-channel
PCM16 WAV, use one group per channel and a frame size that fits the
device. The frame size also sets the GPU encoder's row capacity.

```bash
sc-neurocore codec inspect lossless_stream --variant lossless
sc-neurocore codec encode signal.wav gpu.sc-codec --codec lossless_stream \
  --backend gpu --option groups=2 --frame-rows 173
sc-neurocore codec decode gpu.sc-codec gpu-restored.npy --backend rust --field waveform
```

If device initialisation fails, check the graphics driver and use the
Rust or Python CPU encoder for that recording. The
[physical GPU comparison](../benchmarks/BENCHMARKS.md#lossless-waveform-streaming-backends)
reports the adapters and complete processing times.

## Encode, verify and decode

Run these examples in a fresh working directory with copies of your inputs.
The commands below refuse to overwrite existing output files.

A numeric NPY input has time rows and channel columns. A one-dimensional
array is a single channel. Supply exactly one nonempty array per file.
The reader checks the payload size before mapping it. A short recording
reports the available and declared byte counts. Extra bytes, including a
second array, are rejected. Numeric headers can occupy up to 4096 bytes.
For NPY version 3, use an ASCII numeric descriptor.

Raster codecs take binary values. To encode a raster and decode it back to NPY, run

```bash
sc-neurocore codec encode raster.npy raster.sc-codec --codec isi --variant lossless
sc-neurocore codec inspect --file raster.sc-codec
sc-neurocore codec verify raster.sc-codec
sc-neurocore codec decode raster.sc-codec restored.npy
```

`inspect --file` reads the header. `verify` reads the entire file, reconstructs
each packet and checks the checksum and end of input. `decode` performs the
same checks before publishing the output. All three commands reject repeated
JSON field names in the header or its options, even if the checksum matches.

For an event CSV, put `sample,channel` on its own line. The header can
contain up to 64 characters, counting LF or CRLF as one character. Write
sorted, unique, zero-based integer pairs on the following lines. Each pair
represents one spike. Supply the total recording geometry, including silent
channels and trailing time rows:

```bash
sc-neurocore codec encode events.csv events.sc-codec --codec aer --rows 10000 --channels 32
sc-neurocore codec decode events.sc-codec events-raster.npy --field raster
```

Legacy BCI `SpikeCodec.encode` bytes can be migrated by selecting
`--legacy-rle` and supplying the time-by-channel shape. The old format stores
only the flattened length. Use one row for a single BCI channel mask.
The importer checks that every run matches the supplied shape and writes
a framed recording without changing the source.

In Studio, enter **Samples** and **Channels** for both formats. **Inspect**
checks the CSV header or compares the RLE length with the product of those
two values. Choose **Compress** to check the events or runs. For example,
with four samples and two channels, an event at sample 4 passes the header
check and fails during compression. Valid sample indices run from 0 to 3.

If Studio rejects the recording, save CSV as UTF-8, sort by sample then
channel and remove duplicate pairs. For RLE, check that the runs fill the
declared raster exactly. For NumPy, supply one numeric array in an NPY file.
Extract the desired array first if the source is an NPZ archive. For PCM16
WAV, supply complete frames across all channels and use the rate in the header.

The legacy Python class in `sc_neurocore.bci_studio.bci_studio` accepts
one-dimensional arrays of zeros and ones. It rejects masked samples because
the format cannot distinguish a missing observation from a recorded zero
or one. `BCIStudio.process_frame` rejects masked and nonfinite observations
before extracting spikes or changing the session.

The encoder stores the sample count as four little-endian bytes followed
by pairs of one value byte and one count byte. A run longer than 255 samples uses successive pairs. The
decoder checks each pair and the total count before expanding the train.

For compatibility, the legacy encoder returns empty bytes for an empty
train. Its decoder returns an empty array for any input shorter than four
bytes. Use the file importer above to reject short headers when migrating
a recording. Supply the original shape because two different shapes can
have the same flattened length.

```bash
sc-neurocore codec encode telemetry.bin recording.sc-codec --codec isi --legacy-rle --rows 1 --channels 1024
sc-neurocore codec decode recording.sc-codec telemetry-restored.npy --field raster
```

Python applications can use `sc_neurocore.cli.codec.recording` to encode
and verify the same files. The recording functions support per-window
progress and read-only preview callbacks. A preview becomes verified
when the complete decode operation succeeds.

When calling the Python recording API, use integers for row and channel
counts, frame length and sample rate. Pass `None` for an unspecified rate.
A Boolean such as `True` becomes a JSON Boolean even though Python accepts it
as a count. The writer rejects it before replacing an existing recording,
even when a WAV file declares a rate of 1 Hz.

The windowed writer copies the codec options before it reads the first
window. Changing the original options in a progress callback leaves the
saved header and the returned recording metadata unchanged.

When calling `encode_recording_windows`, supply a value for each sample.
The recording format has no marker for missing observations. A NumPy
masked array is accepted when its mask is clear. If any value is masked,
the writer rejects that window before reporting its progress and discards
the pending file. Earlier progress callbacks may already have run.

The direct codec methods enforce the same rule. For
`StreamingSpikeCodec.iter_compress`, the check covers the entire incoming
chunk before it contributes to any frame. Frames already yielded from
earlier chunks remain with the caller.

For every framed codec, the last progress callback can report every row
before the reader checks the file digest and the end of input. For example,
a file can contain all the expected samples and still have an incomplete
SHA-256 trailer. WFC2 also checks the CRC-32 of each frame before reporting
its rows. When importing legacy RLE, an extra run can invalidate the input
after the final window.

Wait for successful return before publishing a download. If the progress
callback raises `KeyboardInterrupt` even at the final row, the writer
discards the pending file. A reader opening the destination still sees
the earlier recording, NPZ archive or NPY array. A new destination stays
absent. Restart from the beginning with an intact source. Pass
`overwrite=True` in Python or `--force` on the command line only if the
successful retry should replace the earlier file.

If the system refuses a write partway through a replacement, the
previous file remains available. Check the file size limit and allow
space for the new file alongside the old one. On Windows, close readers
that prevent the destination from being replaced. Then retry from the
original input. A complete progress report can precede a failed write
or rename.

### Recording byte limits

Use `--max-output-bytes` on `encode` to limit the complete file, including
the header, packet lengths and final digest. The Python writers
`encode_recording` and `encode_recording_windows` take `max_output_bytes`.

Use `--max-decoded-bytes` on `verify`, `verify-many` and `decode`, or
`max_decoded_bytes` on `decode_recording`, to limit the combined size of
the decoded arrays. The reader checks the header before decoding the
first packet or creating an export. It counts every field, even with
`--field`. For example, a full waveform with 1,000 rows and two channels
has 8,000 bytes of float32 samples and 2,000 bytes of int8 spikes.
Exporting only the spikes still needs a limit of at least 10,000 bytes.
Event arrays count complete bins and power periods across frame boundaries.

Both limits are optional positive integers in bytes. A file exactly at
the limit is accepted. If the limit is exceeded, the destination stays
unchanged. The decoded size excludes array headers, archive overhead,
temporary files and the memory used by the decoder. Budget for these
separately.

During verification, the reader releases each packet and decoded frame
before reading the next packet. Keeping a preview array also keeps its
underlying buffer alive. To retain just a few samples from each window,
copy that slice in the callback. The decoder still maintains any state
required by the codec and checks the final digest and end of input.

A single-field NPZ export writes directly into the pending archive.
For multiple fields the writer streams the first field and temporarily
stores the others beside the destination. Allow space for the finished
archive plus the remaining arrays. NPY writes the selected array directly.
A failed decode leaves an existing destination untouched even with
`--force`. See [export measurements](../benchmarks/BENCHMARKS.md#decoded-array-export).

Waveform codecs also accept uncompressed signed 16-bit PCM WAV. Use
`--sample-rate` for NPY input to the spike-event codec. WAV supplies its
own positive sample rate. The format header must declare 16 bits per
sample and a frame size of two bytes per channel. The byte rate must
equal the sample rate times the frame size. Extensible WAV must also
declare 16 valid bits. Convert a 12-bit signal stored in two bytes to
PCM16 first. Every frame must contain one complete sample per channel.
The reader checks the data size against both the file and the RIFF
container before reporting the frame count. If the audio is incomplete,
encoding fails and preserves any existing output. The batch example
reports the error and continues with the next input.

The reader refuses floating-point WAV input, including extensible WAV
with a floating-point subtype. Export a separate signed 16-bit PCM copy.
Choose a scale that preserves the signal range and check for clipping.
The codec does not rescale the samples or change the original file.

Encode a continuous lossless recording or extract events
and band power:

```bash
sc-neurocore codec encode signal.wav stream.sc-codec --codec lossless_stream --max-output-bytes 1048576
sc-neurocore codec decode stream.sc-codec samples.npy --field waveform --max-decoded-bytes 4194304
sc-neurocore codec encode signal.wav detections.sc-codec --codec spike_events --variant sample
sc-neurocore codec decode detections.sc-codec detections.npz
sc-neurocore codec decode detections.sc-codec power.npy --field power
```

| Result | Fields |
| --- | --- |
| Raster codecs | `raster` |
| WFC2 full or waveform mode | `waveform`, `spikes` |
| WFC2 spike mode | `spikes` |
| WFC2 lossless modes or the lossless stream | `waveform` |
| Spike events | `events`, `power`, and `offsets` in sample timing |

A single field can go to NPY. NPZ stores the selected fields as named
arrays. An event row represents one complete bin. Power rows represent
complete power periods. Offsets are sample indices within each bin, with
`-1` for channels without an event. Incomplete bins and power periods at
the end of a file do not emit a row.

Use `--force` to replace an existing destination after success. The
command rejects using the same file as both input and output. Decoded
fields and packet streams are written to temporary files beside the
destination. A failed encode, decode or integrity check leaves a previously
published destination intact.

If you press Ctrl+C before publication, the command exits with status 130
and removes the staged output. A new NPY or NPZ file remains absent and an
existing file keeps its previous contents. Retry the same decode command
to read the recording from the beginning. If the interruption came after
publication, check the destination before deciding whether to use `--force`.

### Recover after a worker stops unexpectedly

A forced stop can leave a directory named `.sc-neurocore-codec-*` beside
the destination. Wait for the writer to exit. If the destination is missing,
repeat the conversion from the original input. You can retry while the old
directory remains.

If the destination exists, it may contain the previous version or the
completed replacement. For the lossless raster example above, check the
recording and decode it to a fresh path before deciding whether to retry.

```bash
sc-neurocore codec verify raster.sc-codec
sc-neurocore codec decode raster.sc-codec check.npy
```

Verification checks the recording's integrity. An older recording can also
pass. Compare the shape and values in `check.npy` with the original binary
raster. For a decoded NPZ archive, decode the trusted input to a fresh path
with the same options and compare the array names, shapes, data types and
values. Linux and Windows can produce different NPZ checksums for the same
arrays because the ZIP directory records which system wrote each entry.
When checking a download, compare the original file with its published
digest before opening it. A fresh export has its own digest.

The staged file named `output` can be a hard link to the published file.
Editing or truncating it can change the published data. Once you have
confirmed which directory belongs to the stopped job, remove only that
job's staging files and then its empty directory. Leave other jobs'
directories alone.

## Convert several files in one process

With the package installed, run `examples/codec_batch.py` from the matching
source checkout. It calls the same recording API as the single-file commands.
Use `--max-output-bytes` for each encoded file or `--max-decoded-bytes` for
each decoded recording. If one input exceeds the limit, the next input
still gets the full allowance.
Use it when many small inputs share one set of settings. For example, put two
binary raster arrays in the working directory and choose two existing output
directories named `packets` and `arrays`.

```bash
python examples/codec_batch.py encode --output-dir packets --codec isi --variant lossless --backend python left.npy right.npy
python examples/codec_batch.py decode --output-dir arrays --backend python packets/left.npy.sc-codec packets/right.npy.sc-codec
```

Encoding appends `.sc-codec` to each input basename. Decoding verifies the
complete recording and appends `.npz` to its basename, so the first array
archive above is `arrays/left.npy.sc-codec.npz`. Each file starts with new
codec state. Select `--backend rust` to require the engine, or omit the
flag for automatic selection. Encoding requires both a codec and a variant.
Use the same source options as for a single file, including `--rows` and
`--channels` for event CSV, and repeat `--option NAME=VALUE` as needed.

Supply 1 to 256 inputs in order. The example processes one recording at a
time with bounded frames. Split longer lists to fit the host command-line
limit. Duplicate destinations, destinations overlapping input paths and
missing output directories cause a usage error before conversion. This
includes existing destinations that link to the same file as an input or
another destination through a symbolic link or a hard link. Use separate
batches for files with the same basename.

Each completed request prints one flushed JSON line with `index` (starting
at zero), `input`, `output` and `ok`. Success includes the selected backend
and file header. Errors include `type` and `error`. A damaged input or existing
destination fails that file and processing continues. Each output is published
atomically without overwriting an existing file. A failure leaves prior
successes in place. Retry only failed inputs after resolving the cause.

During conversion, Ctrl+C stops the batch with exit status 130 and writes
`{"error": "codec batch interrupted"}` to standard error. Keep the complete
JSON lines already written to standard output. Publication can finish
before a receipt reaches the caller. Check any output without a receipt
before retrying the remaining inputs. For example, if the first file
succeeded and the second has no output, resume with the second file.
If the second output exists, verify it against the source first. Once it
matches, resume with the third file. A new batch starts counting at zero.

Exit status is 0 for success, 1 for file errors and 2 for argument errors.

## Verify several recordings in one process

Use `verify-many` to avoid restarting Python between files. Supply 1 to
256 paths in the order you want to check them. Each recording gets a fresh
decoder and the same full checks as `verify`. Repeating a path checks it
again. Use `--backend python` or `--backend rust` to require a specific
backend for every file. The default is `auto`.

Return to the working directory where you encoded `raster.sc-codec` and
`events.sc-codec`, or give the full paths to both files.

```bash
sc-neurocore codec verify-many raster.sc-codec events.sc-codec --backend python --max-decoded-bytes 4194304
```

The example allows up to 4 MiB of decoded data per file.
The command flushes one JSON line per completed request to standard output.
Each line gives the zero-based `index`, the `input` path and `verified`.
Success includes the usual verification fields. A failed file includes
`error` and `type` instead. The command continues after file errors and
exits with status 1 if any failed, or 0 if all passed. More than 256 paths
fail before any file opens. Command errors go to standard error.

On interruption the command exits with status 130. Keep completed lines
and retry from the first missing index. For larger collections, split the
paths into batches. Each invocation starts numbering at zero.

## Convert a raster without temporary array files

The camera, Spike Log and Spiking Heidelberg Digits examples pass
read-only views of the projected raster directly to the encoder. Each
decodes the staged recording one frame at a time and compares every
cell with its original row and channel before publishing the file.
The last frame can be shorter than 127 rows.

Allow memory for the projected raster and space for the staged recording.
The camera reader also needs space for temporary batch snapshots.
To save a decoded array separately, use `sc-neurocore codec decode`
after conversion.

### Recording time and filesystem output

The table compares the scripts at `f1dea02f4` with direct raster
conversion on 12 December 2026. Each pair shows **before → after**.
Times include process startup, source validation, encoding and verification.
Output counts are GNU time `%O` filesystem blocks, not physical disk writes.

| Source | Codec backend | Wall time (ms) | Peak RSS (MiB) | Output (blocks) |
| --- | --- | ---: | ---: | ---: |
| Spike Log | Python | 352.0 → 337.7 | 46.2 → 46.2 | 24 → 8 |
| Spike Log | Rust | 363.2 → 355.1 | 75.6 → 74.9 | 24 → 8 |
| SHD | Python | 579.0 → 574.8 | 65.8 → 61.8 | 2,832 → 96 |
| SHD | Rust | 584.9 → 576.0 | 94.2 → 90.0 | 2,832 → 96 |
| Active Marker | Python | 4348.2 → 4354.1 | 149.3 → 149.3 | 1,399,016 → 1,395,008 |
| Active Marker | Rust | 4364.6 → 4350.2 | 149.2 → 149.3 | 1,399,016 → 1,395,008 |

SHD showed the largest reduction in filesystem output. Camera batch
snapshots still dominated writes. Camera wall time changed by less
than 0.4% in either direction. Treat these as workload measurements.

To repeat the comparison, run the conversion commands below with both
`--encoder` and `--decoder` set to the listed backend. Use the Active Marker
crop at (710, 280) over 16 × 16 pixels and the first 4,000 ms, SHD test
sample 0 with 1,000 rows and 700 channels, and an unsigned Spike Log
simulation with 109 events over 64 steps and four units. The simulation
is a workload description for comparison with your own data.
Use a fresh output path each time. Alternate script order for six pairs
per backend and report medians. All 24 packets per source matched byte
for byte. JSON reports were identical within each backend.

The test used an Intel Core i7-8750H, Linux 7.0.0-44, ext4 on NVMe,
CPython 3.12.16 and SC-NeuroCore 4.3.0 with the optional 4.3.0 engine
for Rust. OpenBLAS, OpenMP and Rayon each used one thread.

## Record a camera crop with separate polarities

Start with a [verified Bridge projection](dvs_pipeline.md#read-a-verified-bridge-projection)
and its independently retained receipt digest. The
[camera example](https://github.com/anulum/sc-neurocore/blob/main/examples/dvs_codec_recording.py)
uses the installed NumPy reader and the lossless streaming raster codec.
When calling Python directly, pass plain integers for all six `Window`
fields (left, top, width, height, start and stop). Boolean values are rejected.
Run it from the matching checkout. Choose fresh output paths on a filesystem
with hard links. Keep the original projection and the printed JSON together.

```sh
python -I -B examples/dvs_codec_recording.py dense-camera crop.sc-codec \
  --receipt-digest "$PROJECTION_DIGEST" --crop 710 280 16 16 --ms 0 4000 > crop.json
sc-neurocore codec verify crop.sc-codec
sc-neurocore codec decode crop.sc-codec crop.npy --field raster --backend python
```

The four crop arguments are left, top, width and height in pixels. The
example selects columns 710 through 725 and rows 280 through 295. Times
are milliseconds from the projection origin. The start is included and
the end excluded. Choose bounds appropriate to the camera and capture.
The interval defines the output length even when some bins are silent.

Each output row spans one millisecond. For a pixel at crop-relative
coordinates `(x, y)`, channel `2 * (y * width + x)` holds the low polarity
(0 or −1) and the next channel holds +1. The example counts events with
fractional milliseconds in `off_grid_events`. It rounds their times down.
Repeated events in the same cell become one occupied cell, including
repeats across batch boundaries. The report counts these in `merged_events`.
The codec reproduces this binary raster exactly. To recover event order,
multiplicity or sub-millisecond timing, use the original projection.

With the Rust engine installed, replay the same file through a different
decoder. The replay checks every source batch, header, decoded frame and
the original report. Keep the JSON as written. Use `--decoder python` for
a Python-only installation. Both codec switches default to Python.
Use `--encoder rust` on the initial conversion to write with Rust.

```sh
python -I -B examples/dvs_codec_recording.py dense-camera crop.sc-codec \
  --receipt-digest "$PROJECTION_DIGEST" --crop 710 280 16 16 --ms 0 4000 \
  --verify-report crop.json --decoder rust
```

Replay reads the saved report once, up to 4 MiB including the line ending.
It rejects duplicate JSON fields and checks the receipt digest, crop and
millisecond interval before opening
the projection or recording. If any differ, repeat the original selection
with the corresponding report. Keep its exact JSON formatting. A final
LF, CRLF or no line ending is accepted. Matching the selection still
requires every batch, frame and report field to agree.

The example reads up to 1 GiB across the receipt and batches. It permits
up to 4,096 batches of at most 64 MiB each and a 1 MiB receipt. The raster
is limited to 65,535 rows, 4,096 channels and 8,388,608 cells in total.
Use a writable recording directory for temporary batch snapshots.
After validating each batch, the example uses the ordered timestamps
to locate the requested interval. It applies the pixel filter to at most
32,768 events at once. This bounds the temporary arrays for the crop.
The decoded batch and output raster still need memory. The dense digest
covers all events, including batches outside the requested interval.

### Record the whole camera in one pass

Use `--tiles WIDTH HEIGHT` instead of `--crop` when you need all regions
of the same interval. For example, a 640 × 480 camera produces 150 tiles
of 64 × 32 pixels. The reader checks the projection once and splits one
occupancy grid into independently decodable recordings.

```sh
python -I -B examples/dvs_codec_recording.py dense-camera tiles.zip \
  --receipt-digest "$PROJECTION_DIGEST" --tiles 64 32 --ms 0 96 \
  --encoder python --decoder rust
```

Use `--decoder python` if the Rust engine is unavailable. The example
checks each recording against the grid before publishing the ZIP at a
new path. It prints the tile count, selected event count and digest of
the dense source. Inside the ZIP, `tile-000.sc-codec` and `tile-000.json`
describe the top left region. Numbering proceeds left to right, then
top to bottom. Right and bottom edges shrink to fit. Silent tiles are
included. Keep each report with its recording because different regions
can have identical activity.

To check the complete archive against the original projection, give the
same tile dimensions, interval, encoder and independently retained
receipt digest. Select either decoder to check the reconstructed frames.

```sh
python -I -B examples/dvs_codec_recording.py dense-camera tiles.zip \
  --receipt-digest "$PROJECTION_DIGEST" --verify-tiles 64 32 --ms 0 96 \
  --encoder python --decoder rust
```

The command rebuilds the expected archive in temporary space beside the
input and compares every byte in blocks of up to 1 MiB. It never extracts
the supplied ZIP. Budget space for another archive, one tile recording
and the projection snapshots. Success adds `"verified": true` to the
summary. A missing file, changed report, extra byte or different archive
layout fails the check. Keep the original ZIP and matching software
versions. Repacking identical recordings can change the archive bytes.

To check one tile, create a new directory named `tile-check` in the checkout.
Copy the first pair from your archive into this directory. From the checkout
root, replay the pair with the original crop and interval. The first tile
in this example starts at the origin.

```sh
python -I -B examples/dvs_codec_recording.py dense-camera tile-check/tile-000.sc-codec \
  --receipt-digest "$PROJECTION_DIGEST" --crop 0 0 64 32 --ms 0 96 \
  --verify-report tile-check/tile-000.json --decoder rust
```

The tile dimensions must fit the camera. At most 256 tiles are allowed.
Each tile can contain up to 2,048 pixels, 65,535 milliseconds and 8 MiB
of occupancy data. The full grid requires two bytes per pixel per
millisecond and is limited to 64 MiB. These limits exclude the reader,
temporary files, individual frame buffers and reports. For longer
captures, split the time range into adjacent half-open intervals.

For the 521,252-event Sparklers projection, the same 96 ms interval
was processed as 150 separate crops and as one ZIP. The table gives
wall-time medians for three separate-crop runs and five tiled runs per
backend pair. The machine ran Windows 11 build 26300 on an Intel Core
i7-8750H with six cores, twelve logical processors and 32 GiB RAM.
Both paths used CPython 3.14.10, NumPy for the projection and a single
worker per numerical runtime.

| Encoder → decoder | 150 crops (s) | One pass (s) | Ratio of medians |
| --- | ---: | ---: | ---: |
| Python → Rust | 21.714 | 1.408 | 15.43× |
| Rust → Python | 21.961 | 1.438 | 15.27× |

Each run reused one interpreter. The separate calls verified the source
150 times, wrote individual recordings and captured reports in memory.
The tiled call verified it once and wrote both recordings and reports
into a 945,234-byte ZIP. Both paths checked decoded frames. All 150
recordings and their reports matched exactly. The ratio measures avoided
source reads for this recording and layout. It does not predict single
crop latency or a change in the streaming codec itself.

### Camera replay time and memory

On 12 December 2026 the command above replayed the Active Marker
projection with 22,316,758 events in 22 batches. The crop selected
29,481 events across 15,120 occupied cells. A second input concentrated
1,000,003 selected events into two cells. This tests the cost of
temporary arrays when almost every event falls inside the crop.

Both versions used SC-NeuroCore 4.3.0 with the same installed wheels.
The Python environment used the base wheel. The Rust environment added
the 4.3.0 engine. Both read the dense projection through NumPy 2.5.4.
Each decoded a recording written by the other environment and had to
reproduce the entire original JSON report byte for byte.

| Input | Decoder | Whole batch (s) | 32,768-event blocks (s) | Whole batch peak (MiB) | Peak with blocks (MiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| Active Marker | Python | 4.935 | 4.336 | 151.5 | 150.0 |
| Active Marker | Rust | 4.947 | 4.351 | 151.3 | 149.9 |
| Repeated events | Python | 0.596 | 0.559 | 122.6 | 106.3 |
| Repeated events | Rust | 0.608 | 0.580 | 122.8 | 106.3 |

The table gives medians of six runs per version on an Intel Core
i7-8750H with NVMe storage, ext4, Linux 7.0.0-44 and CPython 3.12.16.
All 12 logical CPUs were available. OpenBLAS, OpenMP and Rayon each used
one thread. The filesystem cache stayed warm after recording creation.
Wall time includes fresh process startup, projection validation, cropping,
frame decoding and report comparison. Peak memory is the maximum resident
set per process from GNU Time, converted from KiB to MiB.

To repeat the comparison, run the saved-report command with the script
from commit `84347ccea` and the current example, alternating their order
on successive pairs. For the repeated-event case, generate the projection
with `camera(directory, -1, repeats=1_000_000)` from
`tests/test_dvs_codec_recording.py` in an empty directory. Use its returned
digest, `--crop 1 1 1 1 --ms 1 2` and the same conversion and replay steps.
The two workloads measure complete replay. They do not isolate decoder speed.

## Start from a recorded simulation

If you already have a completed logical delivery, go to
[Convert a Spike Log logical delivery](#convert-a-spike-log-logical-delivery).
Otherwise use the separately installed `spike-log` command. Start with a
retained **simulator output**, its original conversion plan and completion
receipt. A raster or a raw sequence of tick and unit pairs alone cannot
supply this evidence.

The following Bash commands use paths supplied by the recording owner.
Set `SOURCE`, `PLAN` and `COMPLETION` to the three original files.
`SELECTION` identifies the complete logical stream and capture window.
`REGISTRY` and `SOURCE_OBJECTS` identify the schema registry and offline
object directory for those inputs. Use the original resource limits,
wire limits and recording principal. Set `SCRATCH` to a writable directory
and `CAPTURE` to a fresh output path.

```bash
bounds=(--limits "$LIMITS" --wire-limits "$WIRE_LIMITS" --scratch "$SCRATCH")
source_args=(--selection "$SELECTION" --registry "$REGISTRY")
spike-log record "$SOURCE" "${bounds[@]}" "${source_args[@]}" \
  --plan "$PLAN" --receipt "$COMPLETION" --objects "$SOURCE_OBJECTS" \
  --principal "$PRINCIPAL" --output "$CAPTURE"
```

Keep `recording.slog`, `manifest.json` and `recorded.json` together.
For historical replay the verifier needs a declaration that admits this
specific manifest and an object directory containing its references.
Set `DECLARATION` and `REPLAY_OBJECTS` accordingly. Use fresh paths for
the verification request and delivery. Set `REPLAY_BYTES` to the allowed
replay budget in bytes. Run the next command in the same Bash session.

```bash
spike-log replay "$CAPTURE/recording.slog" "${bounds[@]}" "${source_args[@]}" \
  --manifest "$CAPTURE/manifest.json" --objects "$REPLAY_OBJECTS" \
  --declaration "$DECLARATION" --verification-request "$REQUEST" \
  --mode immediate --max-schedule-ns 0 --max-replay-bytes "$REPLAY_BYTES" \
  --output "$DELIVERY"
```

Immediate replay preserves event ticks without waiting between events.
Use the resulting `DELIVERY` and the original `PLAN` below. The replay
receipt and the original completion receipt serve different purposes.
If current eligibility is required, pass `--require-current` to replay.
An unsigned historical capture with a refused current verdict must stop
there. Its historical verification cannot establish current eligibility.

## Convert a Spike Log logical delivery

Use [the conversion example](https://github.com/anulum/sc-neurocore/blob/main/examples/spike_log_recording.py)
after Spike Log has completed a local replay of an original logical
simulation capture. Keep the original capture plan, the replay directory
containing `receipt.json` and `events.jsonl`, and the resulting report
together. The example needs only the installed SC-NeuroCore package.
Spike Log owns verification and replay of the native recording.

Run from the matching checkout. Set `DELIVERY` to the replay directory
and `PLAN` to its original conversion plan. Choose fresh filenames for
both the recording and redirected JSON. The recording directory must
support hard links.

```bash
python -I -B examples/spike_log_recording.py "$DELIVERY" "$PLAN" replay.sc-codec > replay.json
sc-neurocore codec verify replay.sc-codec
sc-neurocore codec decode replay.sc-codec replay.npy --field raster --backend python
```

The default is lossless AER in Python. Use `--help` for installed lossless
raster variants. With the matching Rust engine, this command converts
source steps 5 through 14 of a capture that spans those steps.

```bash
python -I -B examples/spike_log_recording.py "$DELIVERY" "$PLAN" window.sc-codec \
  --steps 5 15 --codec streaming/lossless --encoder rust --decoder python > window.json
```

The example checks the complete delivery before selecting rows. It uses
the plan's half-open window and ordered unit inventory, including silent
units. An interval without events still produces all its rows. A cell
at row `i`, column `j` represents tick `first_tick + i * ticks_per_row`
and unit `unit_ids[j]` in the report. Read occupied cells in row-major
order to recover the selected sequence. The recording has no sample rate.
For modelled seconds, consult the original timebase. Ordinal steps have no
implied duration in seconds.

For a completely silent capture, keep the empty `events.jsonl` file.
The receipt must acknowledge zero events and bind the empty file's
SHA-256. The original plan still determines every row and channel. For
example, 64 steps with four units decode to a 64 × 4 all-zero raster.
Run the same conversion and verification commands without
`--logical-payload`. A missing event file fails verification. A timed
payload cannot represent the duration or channel inventory of silence.

Only unsigned historical deliveries on logical stream zero are supported.
The receipt must report eligible common verification, refused current
eligibility and an unevaluated domain verdict. The example checks the
plan and event digests, count, consecutive ordinals, grid alignment and
population order. It refuses repeated cells and reordered events because
a binary raster would lose that information. It decodes and compares
every selected cell before publishing a new file. Keep a trusted copy
of the inputs. Matching unsigned hashes cannot authenticate a producer.

The example accepts up to 1 MiB each for the receipt and plan, 8 MiB of
event lines, 65,535 channels and 1,048,576 selected cells. For a smaller
interval, use `--steps START STOP` on the original complete delivery.
The Python functions `convert` and `verify_report` expect `steps=(start, stop)`
with two built-in `int` values in the unsigned 64-bit range. The first step
is included and the last bound is excluded. Both functions reject booleans,
floats and NumPy scalars before publishing a recording or logical payload.
Pass the same bounds to both calls, or omit them for the entire capture.

### Check a saved Spike Log recording against its source

On the receiving machine, keep the recording and its JSON report with
the original replay directory and plan. Repeat the same `--steps` bounds
for a selected interval. Omit them for the complete capture.

```bash
python -I -B examples/spike_log_recording.py "$DELIVERY" "$PLAN" replay.sc-codec \
  --verify-report replay.json --decoder rust
python -I -B examples/spike_log_recording.py "$DELIVERY" "$PLAN" window.sc-codec \
  --steps 5 15 --verify-report window.json --decoder python
```

Before opening the event stream or recording, the verifier compares the
saved receipt and plan hashes with the original files and checks both
window bounds. If they differ, select the matching delivery, plan and
report and repeat the original window. A matching report still requires
the complete event stream, including events outside the selected window.

Use the Rust decoder with the engine wheel or the Python decoder with
the base package. The receiver reads the codec from the report. It
reconstructs the requested raster from the original events, checks the
clock, unit map, counts, digests and recording header, then compares
every decoded frame. By default it writes only a JSON result to standard output.
Check for exit status zero and `verified` set to `true`. The result records
the receiver in `replay_decoder`. The original encoder and decoder names
are declarations by the sender. The report size limit is 2 MiB.

The wheel tests exchange a synthetic 130-row logical capture between
the two installations in both directions before installing optional
HDF5 support. Each receiver exports the logical payload. The tests compare
the recordings byte for byte and check each recovered tick and unit ID
against the original JSON lines in order, including events at the same
tick. They also check the sender report, receiver name and SHA-256 of
the exported bytes. The installed codec artefacts retain both conversion
reports and both verification results. The binary payloads are temporary.

### Read verified events with Spike Log

Add `--logical-payload FILE` to a verification command to recover the
ordered events from the decoded frames. The following example uses the
complete recording from above. For a window, repeat the original
`--steps START STOP` and use its matching recording and report.

```bash
python -I -B examples/spike_log_recording.py "$DELIVERY" "$PLAN" replay.sc-codec \
  --verify-report replay.json --decoder python --logical-payload events.bin > verified.json
```

Use the two files from the same successful verification. The example reads
at most 16 MiB plus one byte to detect an oversized payload. With the
standard library alone it shows the first raw record. For a full decode,
run the same block in the environment where you installed Spike Log.
SC-NeuroCore and Spike Log can use different Python versions. Only
`verified.json` and `events.bin` are needed for this step.

```python
import hashlib
import json
import struct
from importlib.util import find_spec
from pathlib import Path

verified = json.loads(Path("verified.json").read_bytes())
if verified["verified"] is not True:
    raise ValueError("Check the recording before reading its events")
report = verified["report"]
count = report["selected_events"]
limit = 16 << 20
if type(count) is not int or not 1 <= count <= limit // 16:
    raise ValueError("Expected between 1 and 1048576 timed events")
with Path("events.bin").open("rb") as stream:
    payload = stream.read(16 * count + 1)
if len(payload) != 16 * count:
    raise ValueError("Expected one complete record per event")
if hashlib.sha256(payload).hexdigest() != verified["logical_payload_sha256"]:
    raise ValueError("The payload differs from the verified recording")

if find_spec("spike_log") is None:
    tick, unit = struct.unpack_from("<qQ", payload)
    print("First raw record", tick, unit)
else:
    from spike_log import decode_logical_records

    events = decode_logical_records(
        payload,
        event_count=count,
        unit_ids=tuple(report["unit_ids"]),  # Include the units that did not fire.
        max_events=1 << 20,
        max_payload_bytes=limit,
        max_units=65535,
    )
    print("Spike Log decoded", len(events), "events")
    print(events[0].tick, events[0].unit_id)
```

Each 16-byte record holds a little-endian signed 64-bit absolute tick
followed by an unsigned 64-bit unit ID. Native ticks range from
`-2**63` through `2**63 - 1`. The converter checks both ends of the
original clock grid, including silent rows outside a selected window.
A negative origin preserves time before zero. For example, 64 rows
starting at tick `-32` with stride 1 end at tick `31`. Selecting rows
16 through 47 keeps ticks `-16` through `15`. Equal ticks retain
population order. Source window bounds and unit IDs remain unsigned.
The raw payload carries no header, timebase or source identity. Keep the
plan, report and delivery alongside it. Spike Log owns container creation
and verification.

The destination must be new. A failed verification leaves it untouched.
Spike Log requires at least one timed event, so for a silent selection
omit `--logical-payload` and retain the recording and report with their
full window and inventory.

## Convert a Spiking Heidelberg Digits recording

Use [the SHD conversion example](https://github.com/anulum/sc-neurocore/blob/main/examples/shd_codec_recording.py)
with a local, uncompressed HDF5 split and a matching SC-NeuroCore
installation. The example uses the NumPy reader with `h5py`. It downloads
nothing. Keep the input unchanged during conversion.

In Python, select a nonnegative sample index and a positive row count with
plain integers. The `rasterize` helper expects the reader's four-column
matrix with no masked values. Column 0 holds unit IDs and column 3 holds
times in milliseconds. Recover missing observations before conversion.

Run these commands from the checkout with `SHD_FILE` set to your
`shd_test.h5`. Choose a new output name in a writable directory on a
filesystem that supports hard links. Use a fresh report path because
shell redirection replaces an existing file.

```bash
python -m pip install h5py
python -I -B examples/shd_codec_recording.py "$SHD_FILE" digit.sc-codec \
  --index 0 --rows 1000 > digit.json
sc-neurocore codec verify digit.sc-codec --backend python
sc-neurocore codec decode digit.sc-codec digit.npy --field raster --backend python
```

The example reads one zero-based row and its class label. Here the output
contains 1,000 one-millisecond rows and all 700 auditory channels. The
window starts at zero and excludes its end. Choose enough rows to include
every event and any quiet tail. The example accepts 1 to 65,535 rows and
refuses an out-of-window time or invalid channel. Empty samples yield a
silent raster of the declared shape.

The converter writes 127-row frames, decodes the whole file, checks the
clock and every raster cell, then publishes the verified file without
replacing an existing destination. Save the printed JSON with the recording.
It holds the split SHA-256, source index and label, the conversion counts,
the codec and backend choices, and hashes of the output file and raster.
The raster hash covers the row-major signed 8-bit cells.

**Lossless applies to the raster.** Each timestamp is rounded down to the
start of its millisecond. Multiple occurrences in one channel and bin
become one occupied cell. Keep the original HDF5 split when you need
sub-millisecond timing, multiplicity or the original event order.

| Report field | Meaning |
| --- | --- |
| `source_events` | Number of occurrences in the selected sample |
| `off_grid_events` | Occurrences whose represented time in milliseconds had a fractional part |
| `occupied_cells` | Number of ones recovered in the binary raster |
| `merged_events` | Source occurrences minus occupied cells |

The two loss counts can overlap. For example, events on the same channel
at 0 and 0.75 ms produce one occupied cell, one off-grid event and one
merged event.

The default is `aer/lossless` with Python at both ends. Use `--help` for
the installed raster choices. With the matching Rust engine installed,
you can cross the two implementations in either direction.

```bash
python -I -B examples/shd_codec_recording.py "$SHD_FILE" digit-stream.sc-codec \
  --index 0 --rows 1000 --codec streaming/lossless --encoder rust --decoder python
```

For the same sample and window, compare `raster_sha256` across codecs.
Compare `file_sha256` only with the same codec, variant and framing.

### Check a saved SHD recording against its source

Keep the split, recording and JSON report together.
To check that the saved result belongs to the expected sample, supply
the original split, the index and the window length again.

```bash
python -I -B examples/shd_codec_recording.py "$SHD_FILE" digit.sc-codec \
  --index 0 --rows 1000 --verify-report digit.json --decoder python
```

Use a UTF-8 conversion report of at most 64 KiB, including whitespace.
The verifier checks the requested sample index and row count, channel count
and sampling rate before opening the split or recording. It also checks
the complete field set, signed 64-bit label, lowercase SHA-256 syntax
and event counts while the data files are still offline.

Each occupied cell accounts for one event. The rest are merged events.
Their sum must equal the source event count and fit the reader budget.
Off-grid events can also be merged, so do not add them to that sum.
A silent sample has zero events and zero occupied cells.
If the selection differs, locate the original report or correct the command arguments.
Keep the saved metadata intact so the subsequent checks can detect changes.

This command recomputes the label, cell counts, timing losses and hashes.
It checks the file header and compares every decoded frame with the
source raster. It writes no output files. Success prints JSON with `"verified": true`,
the replay decoder and the original report. A mismatch returns a
nonzero exit status. A valid recording can still belong to a different
sample, so use this check alongside `sc-neurocore codec verify`.

Use `--decoder rust` to replay with the installed engine. The saved
`encoder` and `decoder` fields describe the original conversion. The check
validates their names but cannot infer which implementation produced
identical bytes. The report is unsigned. Keep a trusted copy when you
need to establish provenance.

The following replay measurements compare the verifier at `83cc10429`
with early report checks. Each entry shows median milliseconds before
and after the change, including startup in a fresh process.

| SHD report | Python decoder | Rust decoder |
| --- | ---: | ---: |
| Inconsistent merged count | 508.2 → 304.3 | 511.1 → 306.2 |
| Malformed source digest | 514.1 → 302.1 | 518.1 → 300.9 |
| Valid report | 557.8 → 553.0 | 558.7 → 562.3 |

On 12 December 2026, six pairs per case ran in alternating order on
an Intel Core i7-8750H with Linux 7.0.0-44, CPython 3.12.16 and
SC-NeuroCore 4.3.0 with the optional 4.3.0 Rust engine. Both profiles
used the same Python AER recording from SHD test sample 0 with 1,000
rows. To reproduce the two errors, change `merged_events` from 0 to 1
or set `source_sha256` to 64 copies of the letter x in separate copies
of the report. Both commands exit with status 2 before decoding.
The time saved comes from skipping file reads. Valid reports still
require full verification in both profiles.

The wheel tests run this exchange in both directions after checking the
base installations. They add the optional HDF5 reader and use a small
synthetic SHD file with a bin collision and a spike at a frame boundary.
The Python-only installation and the Rust engine must produce identical
AER files. Each reads the other’s file and checks its report against the
source. The installed codec artefacts include both conversion reports
(`codecs-shd-python.json` and `codecs-shd-rust.json`) and the two replay
results (`codecs-shd-python-rust.json` and `codecs-shd-rust-python.json`).
The tests need no dataset download. On Python 3.15 they end before this
exchange, because h5py has no wheel for that version yet, and the artefacts
of that version hold none of these four files.

## Exchange an SCPN datastream

Use this example when a receiver needs a standard
[SCPN datastream](../api/scpn_datastream.md) and another consumer
needs its spike raster. Run the example from the checkout with
SC-NeuroCore installed. Start with a complete JSON document from
`write_scpn_datastream`.

```bash
python -I -B - <<'PY'
from sc_neurocore.scpn import generate_scpn_datastream, write_scpn_datastream

stream = generate_scpn_datastream(n_steps=130, dt_s=0.002, seed=1729)
write_scpn_datastream("source.json", stream)
PY
python -I -B examples/scpn_codec_recording.py pack source.json capture --codec aer/lossless
python -I -B examples/scpn_codec_recording.py unpack capture restored.json --backend rust
```

Both commands default to Python. Select `--backend rust` with the matching
engine installed. Run `pack --help` for the installed lossless raster
choices. Use new output names on a local filesystem supporting hard links.

Send the two files in `capture` together. The receiver needs no copy of
`source.json`. The ordinary codec decoder can also read
`capture/spikes.sc-codec` alone. It contains the 16 layer columns in
127-row frames, with three rows in the final frame of this example.
The header records 500 Hz. For a 3 ms step the integer rate is absent
and `capture/context.json` retains the exact step in seconds.

Both commands read the decoded frames directly into the rows needed
to reconstruct the datastream. They keep the full set of rows in memory
and no longer write a temporary raster file. The final checksum and
the reconstructed datastream must match before either command publishes
its output. If the checksum fails, restore both files from the same
capture before retrying.

The companion retains the full probability array and oscillator parameters.
Only the raster is compressed. The combined files can be larger than
the source JSON. Keep both files stable during conversion. The digests
detect mismatched contents and provide no proof of origin.

### SCPN exchange time and memory

The table compares the script at `21f028327` with direct frame collection.
Each entry shows the median before and after the change. Wall time
includes starting the command and checking the complete recording.

| Backend | Command | Wall time (ms) | Peak RSS (MiB) | Filesystem output (blocks) |
| --- | --- | ---: | ---: | ---: |
| Python | `pack` | 3190.0 → 3170.5 | 152.5 → 138.1 | 5,552 → 5,288 |
| Python | `unpack` | 2731.2 → 2729.0 | 152.0 → 151.8 | 9,648 → 9,384 |
| Rust | `pack` | 3103.8 → 3080.9 | 180.6 → 168.3 | 5,552 → 5,288 |
| Rust | `unpack` | 2674.0 → 2664.6 | 179.8 → 179.9 | 9,648 → 9,384 |

To repeat this comparison, use the example above with `n_steps=8192`
and the same seed and time step. The generated source contained 70,416
spikes across 16 layers. Run both commands with the same `--backend`
and new output paths each time. Alternate script order over six pairs
for each backend. Compare the bytes of the two capture files and the
restored JSON after each run.

Measurements on 12 December 2026 used an Intel Core i7-8750H, Linux
7.0.0-44, ext4 on NVMe, CPython 3.12.16 and SC-NeuroCore 4.3.0 with
the optional 4.3.0 engine for Rust. OpenBLAS, OpenMP and Rayon used
one thread each. GNU time `%O` counts filesystem output blocks.
These figures include JSON processing and describe this generated input.

## Encode spikes from a simulation

Attach a `SpikeMonitor` before the first run for a complete capture.
Export the observed window directly from the network using a lossless
raster codec. This example captures the full window of a driven population
through two consecutive runs.

```python
from pathlib import Path

from sc_neurocore.network import Network, Population, SpikeMonitor, StepCurrent
from sc_neurocore.network.spike_recording import export_spike_recording
from sc_neurocore.network.spike_recording_descriptor import verify_simulation_recording
from sc_neurocore.neurons.equation_builder import EquationNeuron

population = Population(
    EquationNeuron,
    4,
    params={
        "equations": {"v": "v + I"},
        "dt": 1.0,
        "method": "map",
        "state": {"v": 0.0},
        "threshold": "v >= 2.0",
        "reset": {"v": "0.0"},
    },
)
stimulus = StepCurrent(onset=2, offset=22, amplitude=1.0)
stimulus.target = population
monitor = SpikeMonitor(population)
network = Network(population, stimulus, monitor, seed=184)
network.run(0.023, dt=0.001, backend="python")
network.run(0.038, dt=0.001, backend="python")

descriptor = Path("simulation.json")
export_spike_recording(network, monitor, descriptor, frame_rows=17)
recording = verify_simulation_recording(descriptor)
print(recording.codec_path)
```

Use the printed file path with `sc-neurocore codec verify` or
`sc-neurocore codec decode`. A decoded raster has shape `(61, 4)` and
retains the quiet tail. The file keeps the integer 1,000 Hz sampling rate.
The JSON descriptor also keeps the exact represented step duration, the
absolute half-open capture interval and the network seed. Copy both
files together. The digest-named codec file can be shared by descriptors
whose binary content matches. Each descriptor field must occur exactly once.
The verifier rejects repeated keys even when both values agree, so readers
cannot select different clocks or seeds from the same file.

After switching a monitor to another population, run the network with
that population before exporting. The next recording interval starts at
the first step of that run, even if both populations have the same name
and size. Use `allow_partial=True` to save the new interval. If a step
observer changes the source during a run, even temporarily, that run
cannot be exported. To retain both histories, attach a separate monitor
to each population before the first run.

A late monitor requires `allow_partial=True`; its first decoded row
then represents the descriptor's `start_step`. A complete window may
have zero events. Even with partial capture enabled, a custom monitor
must supply every event in the captured interval as paired one-dimensional
integer arrays of step and neuron indices. A masked step or neuron
index inside the captured interval makes the recording incomplete.
Export rejects it before replacing an existing recording. Masks on
events outside that interval, including events appended after the run,
do not affect the export. Truncated arrays are rejected.

Under MPI, export on the aggregate rank. Pass
`overwrite=True` to replace a descriptor after the new codec file is
complete. Older codec files remain available to their other descriptors.

### Send a saved simulation over AER loopback

Run [the simulation example](https://github.com/anulum/sc-neurocore/blob/main/examples/simulation_aer_loopback.py)
from the matching checkout with the base wheel installed. The isolated
interpreter imports SC-NeuroCore from the installed environment.

```bash
python -I -B examples/simulation_aer_loopback.py
```

With the matching engine wheel installed, try each direction and the
native pair. The flags select the codec implementations. The simulator
runs in Python in every case.

```bash
python -I -B examples/simulation_aer_loopback.py --sender python --receiver rust
python -I -B examples/simulation_aer_loopback.py --sender rust --receiver python
python -I -B examples/simulation_aer_loopback.py --sender rust --receiver rust
```

The example exports three 20-channel windows with seed 184, reopens the
descriptor and decodes the framed recording. It compresses each restored
raster into one AER packet and sends the active events over IPv4 loopback.
The receiver checks the observed timestamps and channels against the
monitor. It also reconstructs the packet and checks the entire raster
against the known stimulus, including the quiet tail.

| Capture | Rows | Start tick | First and last active ticks | Events | Datagrams |
| --- | ---: | ---: | --- | ---: | ---: |
| Full | 1,000 | 0 | 100 and 7,500 | 760 | 5 |
| Late | 11 | 600 | 700 and 700 | 20 | 1 |
| Silent | 17 | 0 | None | 0 | 0 |

At 30 kHz each step occupies 100 ticks on the 3 MHz clock. Multiply the
descriptor's `start_step` by 100 to get the origin. The application passes
the [transfer description](../tutorials/50_aer_communication.md#sending-a-compressed-raster)
separately so silence retains its shape. The seed stays in the simulation
descriptor. The UDP datagrams carry events only.

The receiver analyses the raster it recovered from UDP using
`spike_train_statistics.spike_times` and `firing_rate`. Its JSON includes
one list of absolute `channel_spike_ticks` and one `channel_rates_hz` value
per channel, in channel order. Divide any tick by `ticks_per_second` to
get seconds from the start of the simulation.

For direct calls to `analyse_window`, supply a fully observed binary raster.
A masked cell has unknown activity. A count above one would contribute
multiple spikes to the rate but only one timestamp. The example refuses
both inputs. It uses unit spacing to obtain spike row numbers and computes
absolute ticks with integer arithmetic. Only the rate uses seconds per row.

For the late capture, the spike at row 1 occurs at tick 600 + 100 = 700.
The rate uses only the 11 observed rows, so each channel reports
30,000 / 11 Hz. The full capture includes its quiet tail and reports
38 spikes in 1,000 rows, or 1,140 Hz per channel. The silent capture
keeps 20 empty tick lists and 20 zero rates. The example checks the ticks
against the monitor and the rates against the simulated stimulus.

The example removes its temporary recordings on exit and prints JSON.
Compare `packet_sha256` for the same window across runs. It covers the
reconstructed AER packet. Wheel CI retains the reports as
`codecs-aer-<sender>-<receiver>.json` alongside its installation checks.

## Send simulation events to SCPN Control

The [offline observation example](https://github.com/anulum/sc-neurocore/blob/main/examples/scpn_aer_observation.py)
records the input and spikes of four simulated channels in the same
window. The input uses integer quarter units, so the values 4, 2, 1 and
0 represent drives of 1, 0.5, 0.25 and 0. The late window starts after
six simulation steps and preserves the existing neuron state.

The [SCPN packet builder](../api/scpn_neurocore.md#retain-and-verify-both-compressed-streams)
returns evidence for the lossless Rice-coded input and AER streams. The example
checks both byte strings against that JSON evidence before sending
events over UDP loopback. The input bytes and clock metadata stay local.
After reception the [paired decoder](../api/scpn_neurocore.md#decode-both-streams-together)
checks both digests, dimensions, waveform mode and event counts.
The example sets `max_samples` to the local input size (rows × four channels)
and compares both decoded arrays with the simulation.
Only then does it pass timed events to the installed SCPN Control
`AERControlObservation.to_feature_mapping()`. Control receives events,
not the JSON packet. This offline example uses no actuator or live device.

Use Python 3.14 for SC-NeuroCore and a separate Python 3.13 environment
for SCPN Control 0.25.0. That Control version requires Python below 3.14.
Set `CONTROL_PYTHON` to the trusted Python executable in the Control
environment. Keep `scpn_control_features.py` beside the example. The example
passes all three windows to that helper in one process over standard input.
It checks the returned fractions before publishing saved files. Omitting
`--control-python` uses the current interpreter and requires compatible
versions of both packages. The second command also needs the Rust engine.

```bash
python -I -B examples/scpn_aer_observation.py --control-python "$CONTROL_PYTHON"
python -I -B examples/scpn_aer_observation.py --control-python "$CONTROL_PYTHON" --sender python --receiver rust
```

The sender and receiver options accept `python` or `rust`. The output gives absolute bounds
in nanoseconds and each channel's fraction of all events in the window.
These fractions differ from the per-channel rates in Hz above.

| Window | Start (ms) | Exclusive end (ms) | Events | Counts by channel |
| --- | ---: | ---: | ---: | --- |
| Full | 0 | 61 | 18 | 11, 5, 2, 0 |
| Late | 6 | 17 | 6 | 3, 2, 1, 0 |
| Silent | 0 | 17 | 0 | 0, 0, 0, 0 |

For example, `late.features.aer_0` is 0.5. Silence produces four zeros.
Each sample spans 1,000 ticks at 1 MHz. The observation API includes
both endpoints, so the example uses the final nanosecond before the
exclusive end. Both bounds and every event must convert exactly. A tick
of 700 at 3 MHz would require a fractional nanosecond and is rejected.

Use a binary raster with at least one channel. A zero means the channel
was observed and did not fire. A masked cell has no observation, so the
adapter rejects it even when the underlying value is zero. Recover missing
samples before retrying. An array with a clear mask is accepted.

When calling `event_window` or `observe` directly, pass integer dimensions,
tick origin, ticks per sample and clock frequency. The adapter converts
NumPy integers to Python integers before computing nanoseconds. For
example, two rows starting at tick 4,294,967,294 with one tick per row
end at exclusive tick 4,294,967,296. The last event still fits the 32-bit
transport clock. Boolean flags and floating-point rates are rejected.

### Replay saved observations

Save all three windows to a new directory. Move the whole directory to
another installation to replay it. Both commands print the same JSON.

```bash
python -I -B examples/scpn_aer_observation.py --control-python "$CONTROL_PYTHON" --save observations
python -I -B examples/scpn_aer_observation.py --control-python "$CONTROL_PYTHON" --replay observations --receiver rust
```

Each of `full`, `late` and `silent` contains `packet.json`, `waveform.bin`
and `events.bin`. The packet records the simulation seed, drive duration,
channel order, input scale and clock. The binary files hold the lossless
input and the AER packet reconstructed after UDP reception. Replay checks
the expected window and decodes both files. It checks each input row against
the drive schedule and each spike against the reset periods of 2, 4 and 8
steps. The fourth channel stays silent. The late window keeps the original
step count. A different recording with matching file digests can still fail
these checks. Replay computes features only after both checks pass. It opens
no UDP socket and runs no simulation. Only
`--receiver` selects a backend during replay.

This example accepts its own three fixed windows and limits each file to
64 KiB. Replay rejects repeated JSON field names at any depth, including
clock metadata and stream digests. Saving requires a new directory. Digests check consistency
within the recording. Use a trusted source for the packet and both files.

## Read simulation recordings in SCPN Phase Orchestrator

Use the same three recordings to calculate spike rates for two groups of
channels. Keep SC-NeuroCore on Python 3.14. Create a separate Python 3.13
environment for the Phase Orchestrator decoded capture reader.

If you also run the Control example, keep its Python 3.13 environment
separate from this one. SCPN Control 0.25.0 requires
`scpn-phase-orchestrator>=1.4.3,<1.5`. Neither the 1.4.3 package installed
with Control in our test nor Phase Orchestrator 1.6.0 contains the reader.

This example was tested with Phase Orchestrator 1.7.0 and 2.0.0. Install a
compatible release in the separate Phase environment and check the reader
before use.

```bash
python -m pip install "scpn-phase-orchestrator>=1.7.0,<2.1"
```

Set `PHASE_PYTHON` to the absolute path
of the trusted Python executable in the Phase environment. Check for the
reader before recording anything.

```bash
"$PHASE_PYTHON" -I -B -c 'from scpn_phase_orchestrator.adapters.neurocore_decoded import read_decoded_capture'
```

Keep `scpn_phase_rates.py` beside `scpn_aer_observation.py`. Select one reader
per invocation. Phase needs no Control installation.

```bash
python -I -B examples/scpn_aer_observation.py --phase-python "$PHASE_PYTHON" --save phase-windows
python -I -B examples/scpn_aer_observation.py --phase-python "$PHASE_PYTHON" --replay phase-windows
```

For the Linux wheel check, install the reader into an empty Python 3.13
environment with `"$PHASE_PYTHON" -m pip install --require-hashes --only-binary :all: -r requirements/ci-phase-reader.txt`.
Run the replay command once with `--receiver python` and once with
`--receiver rust` from the Python 3.14 environment with the native engine.
Each report must match the saved report, and the nine input files must
remain byte-identical.

The first command runs the simulation, sends events over UDP loopback and
publishes a new directory only after all three results agree with the
source. Omit `--save phase-windows` to discard the files. Replay reads
the saved input waveform and AER stream without simulation or UDP.
A directory saved with the Control example also works. Use `--receiver rust`
with the installed engine to decode both streams in Rust.

NeuroCore checks both compressed streams and compares every decoded value
with the simulation schedule. In memory it adds a Phase channel map to
the packet for this example. It recomputes and validates `packet_sha256`
for the enriched packet before sending it. Both compressed stream digests
and the three saved files per window stay unchanged. The helper
receives the packet, little-endian signed 16-bit input samples and one byte
per raster cell through standard input. Phase reads decoded arrays. The
parent checks both array digests as well as the clock, channel order,
grouping, counts and rates. Equal rates alone can hide a different firing
neuron. Use only trusted simulation recordings.

Group zero contains channels 0 and 2. Group one contains 1 and 3. Each
rate is the group's spike count divided by two channels and the window
duration in seconds. The end time is exclusive.

| Window | Time in ms | Group zero spikes | Group one spikes |
| --- | --- | ---: | ---: |
| full | [0, 61) | 13 | 5 |
| late | [6, 17) | 4 | 2 |
| silent | [0, 17) | 0 | 0 |

## Bound memory and select codec options

The input reader maps NPY and streams WAV and CSV. A codec frame holds at
most 1,048,576 values and 65,535 time rows. The default frame uses up to
4,096 rows, reduced for wide recordings. Use `--frame-rows` to select a
different compatible size. Stateful lossless waveform and event encoders
carry their state across file frames. The other families start a new packet
per frame. For detection, prediction and lossy binning, this means frame
boundaries are part of the result. Pick the same frame size when comparing
two files or backends. Each lossy raster frame retains the original output
shape, with bin events indexed at the start of the frame.

The command accepts repeated `--option NAME=VALUE` arguments. Options
not given use the public API defaults.

| Family | File options |
| --- | --- |
| ISI | `entropy`, `timing_precision` |
| Delta | `group_size`, `timing_precision` |
| Predictive | `timing_precision` (values above one select lossy binning) |
| Streaming raster | `window_size` |
| AER | None |
| WFC2 | `adc_bits` in lossless modes |
| Lossless waveform stream | `adc_bits`, `groups` |
| Spike events | `bin_samples`, `power_bins`, `groups` |

## Measure waveform reconstruction

Use a representative PCM16 excerpt saved as `samples.npy`, with one row per
sample time and one column per channel. Keep the saved input, frame size,
codec options and installed compression profile together with your results.
The `waveform` variant reconstructs spike snippets on a zero baseline.
The `full` variant reconstructs snippets together with a lossy background.
The `spike` variant returns only a detection raster. Both lossless variants
preserve every PCM16 sample.

Run the following in a directory with the input and no previous outputs.
Use `BACKEND=rust` in the same shell to select the installed Rust engine.
The fixed frame size makes the window boundaries repeatable. Frame-local
detection can change if you change this size.

```bash
backend=${BACKEND:-python}
for variant in waveform full lossless lossless_rice; do
  sc-neurocore codec encode samples.npy "$variant.sc-codec" --codec waveform \
    --variant "$variant" --backend "$backend" --frame-rows 4096
  sc-neurocore codec decode "$variant.sc-codec" "$variant.npy" \
    --backend "$backend" --field waveform
done
sc-neurocore codec encode samples.npy spike.sc-codec --codec waveform \
  --variant spike --backend "$backend" --frame-rows 4096
sc-neurocore codec decode spike.sc-codec spikes.npy --backend "$backend" --field spikes
```

Measure sample error in ADC counts. Use floating-point subtraction to avoid
overflow on int16 differences. The arrays printed below have one value per
channel. File sizes include the recording header and all frame overhead.

```python
from pathlib import Path

import numpy as np

source = np.load("samples.npy", allow_pickle=False)
if source.ndim == 1:
    source = source[:, None]
for variant in ("waveform", "full", "lossless", "lossless_rice"):
    restored = np.load(f"{variant}.npy", allow_pickle=False)
    assert restored.shape == source.shape
    if variant in ("lossless", "lossless_rice"):
        np.testing.assert_array_equal(restored, source)
    error = restored.astype(np.float64) - source.astype(np.float64)
    rmse = np.sqrt(np.mean(error**2, axis=0))
    peak = np.max(np.abs(error), axis=0)
    size = Path(f"{variant}.sc-codec").stat().st_size
    print(f"{variant}: {size} bytes, RMSE {rmse}, peak error {peak}")

spikes = np.load("spikes.npy", allow_pickle=False)
assert spikes.shape == source.shape
print(f"spike: {Path('spike.sc-codec').stat().st_size} bytes, detections {spikes.sum(axis=0)}")
```

Use RMSE to compare typical sample deviation and peak error to see the
largest deviation. Choose a lossless variant when the downstream consumer
requires exact amplitudes. For lossy waveforms, validate the analysis that
will consume the signal, such as a comparison of band power on the original
and reconstructed data. If you only need events, compare detection times
with your reference event annotations. The event count describes the codec
detector's output and cannot establish detection accuracy.

See [paired measurements on recorded signals](../benchmarks/BENCHMARKS.md#whole-waveform-containers)
for the tested input geometries, compression profiles and timing scope.

## Measure both backends

```bash
sc-neurocore codec benchmark signal.wav --codec waveform --variant lossless --repetitions 5
```

The default comparison requires both installed CPU implementations. It
alternates their order and checks that packet and decoded array hashes match.
Use `--backend python` to measure a base-only install. Each JSON run records
the effective encoder and decoder, input geometry, payload bytes and separate
encoding and decoding times. `native_scope` describes the encoder and
`decoder_native_scope` describes the decoder. Use `--backend auto` to
measure a mixed path on an older installation. These timings exclude
file I/O and hashing.

Follow the
[benchmark reproduction instructions](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/README.md#recording-codec-command-line)
to run the complete published matrix, including the legacy inputs and
the seeded simulation.

The [recording file format](../reference/spike_codec_wire_formats.md#recording-files)
describes the framing around the existing [public codec API](../api/spike_codec.md).
