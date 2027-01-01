<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — Benchmark commands and measurement conditions
-->

# Benchmarks

Performance benchmarks for the SC-NeuroCore framework.

## Evidence boundary

Benchmark scripts are evidence generators, not install profiles. The
cross-language Julia, Go, Mojo, WGSL, and Rust comparison harnesses exist to
measure parity and wall-clock cost for selected kernels in a source checkout.
They support internal acceleration research and backend selection; they are not
part of the default user install path and are not required by `pip install
sc-neurocore`.

Published performance claims must cite committed result artefacts under
`benchmarks/results/` or a companion paper artefact. If a script probes an
optional runtime such as Julia, Go, Mojo, CUDA, MPI, or a hardware toolchain,
absence of that runtime is an environment fact, not a failure of the base
package.

## The evidence as a research object

`benchmarks/results/` is an [RO-Crate 1.2](https://w3id.org/ro/crate/1.2): its
`ro-crate-metadata.json` names the author, the licence and every file with its
size and SHA-256 digest, and for each record that binds a benchmark script the
run that wrote it. Somebody who receives a copy of the folder can check it
without the repository. The description repeats what the records state and adds
no claim. The installed codec reports identify their runner under `tools/`.
The raster comparison names `examples/codec_benchmark_suite.py` as the
runner. It also records the digests of the generators it imports.
For codec records the description keeps the start and finish times when
available. When a report gives a start time without a valid finish time,
the run has no `endTime`. A recording timestamp alone dates the file without
assigning a finish time to the run.

For comparisons, check each report's CPU assignments and measurement
conditions. On shared hosts, overlapping runs can use different physical
cores. The Linux process receipts express `external_busy_fraction` in
logical CPUs. A value near one means that other work occupied about one
logical CPU across the measured pair of hardware threads.

Run `python tools/benchmark_evidence_crate.py --write`
after updating tracked results, then use `--check` to verify the description.

## Regression evidence gate

Benchmark artefacts that back release claims are listed in
`benchmarks/benchmark_regression_gates.json`. The gate fails closed when a
required artefact is missing, a required numeric metric is absent or non-finite,
an expected boolean/string contract changes, a declared source hash is stale, or
a declared regression threshold is crossed.

The manifest itself is part of the gate. It must carry the expected schema
version, SPDX marker, unique gate IDs, unique artefact paths, and at least one
required metric or expected-value contract per gate. A malformed or weakened
manifest is a gate failure, not a bypass.

A gate that maps its record's source digests (`source_hashes`) checks every
digest of a path the record holds in its tables, at any depth, against the
source at the record's commit: the map points at it, or at another place
holding the same digest of the same path.
`tests/test_tools/test_benchmark_evidence_gate.py` refuses a table digest the
gate does not check.

A record that compares a parent revision with a candidate hashes each variant's
sources inside a list, `variants.<i>.source_hashes`. A parent's digests describe
the parent revision, so they cannot be checked at the record's commit. A gate
that sets `"variant_source_hashes": "variant_revision"` checks every such digest
at its variant's own revision, in `tools/benchmark_variant_source_hashes.py`:

- a clean variant at its `git_head`, and a parent, which has none, at its
  `source_ref`;
- a variant measured on a dirty tree (`surface_dirty: true`) at the record's
  commit, the only commit that can hold the bytes it hashed. Under the
  `worktree` policy it is compared with the source on disk.

The failures are `unresolvable_variant_revision`, `stale_variant_source_hash`
and, for a dirty variant whose bytes the record's commit did not take,
`dirty_variant_not_committed`; any other mode is
`variant_source_hashes_has_unknown_mode`. The test holds the number of
list-held digests per gate, so a new one is noticed, and requires each such
gate to set the mode.

```bash
python tools/benchmark_evidence_gate.py \
  --manifest benchmarks/benchmark_regression_gates.json \
  --output benchmarks/results/benchmark_evidence_gate_report.json
```

Do not publish benchmark claims from a changed source tree until the relevant
benchmark producer has been rerun and the gate report is regenerated from the
same checkout.

The hosted CI runs the gate into its own temporary folder and fails when the
committed `benchmarks/results/benchmark_evidence_gate_report.json` is not what
the gate writes, showing the difference. A change that moves a gate id, a path,
a failure or a count commits the report again, written after the record it
gates is committed: under the `artefact_commit` policy a staged record fails the
gate, so the comparison cannot run before the commit.

## Scripts

### Binary raster packet sizes

Run the examples from the repository root with the installed Python package.
The first command needs only the base package. For the second, install
the matching Rust engine and SpikeInterface 0.106.2 in the same environment.

```bash
python examples/codec_benchmark_suite.py --backend python --workload density --json-lines
python -B -Werror examples/codec_benchmark_suite.py --backend both --realistic --json-lines
```

The second command runs three sets of simulated unit trains, eight independent-cell
probabilities and four larger or structured rasters. It checks reconstruction
on each backend and requires identical packets and cross-decoding for every
paired case. The zlib and XZ baselines use the Python standard library.
The input digest covers the row-major int8 array in both representations.

The [packet record](results/spike_raster_examples.json) keeps the fields
that agreed across five processes. To compare a repeat, read one JSON object
per line, omit `compress_ms` and `decompress_ms` from each result and compare
the remaining fields with the corresponding entry in `rasters`. Match the
environment first. The world model uses NumPy for probabilities on both
routes and depends on the numerical environment. Use a single thread for
OpenBLAS, OpenMP, MKL and Rayon to reproduce this run.

For callers of the example helper, use
`generate_realistic_raster(n_units, duration_s, fs=30000.0)`.
There is no electrode count in a list of sorted spike trains. The
sampling frequency and later options now take keyword arguments.
The converter keeps empty trains as silent columns. It rejects masked
times, duplicate indices and indices outside the recording interval.

The examples time one warm call in each direction to help diagnose local
changes. The [packet tables](../docs/benchmarks/BENCHMARKS.md#16-spike-codec-library)
compare exact byte counts. The shared CPU run does not establish latency,
throughput or a speed ranking.

### Electrode waveform packets

The [waveform record](results/waveform_example.json) compares complete
packets from Python and Rust. Use a matching native engine for the Rust
commands. Run the following loop from the repository root in each of two
environments. Start with the base package and classic zlib. For the second
install the `compression` extra with the versions in `dependency_profiles`.
Use one thread each for OpenBLAS, OpenMP, MKL and Rayon.

```bash
for duration in 0.0125 0.02; do
  for bits in 4 6 8; do
    for writer in python rust; do
      python -B -Werror examples/demo_waveform_codec.py --channels 1024 \
        --duration "$duration" --quantize "$bits" --backend "$writer" --json
    done
  done
done
```

Compare the input digest first. Match a row in `recordings` by
`section_method`, `frames` and `quantize_bits`. Match the backend to
`writer` in its `packets` list and compare the packet length and digest.
The two environments change both the section compressor and the optional
wavelet step. Use a Rust engine with channel feedback for `full` mode.
Earlier encoders can write a different packet from the same samples.
Each reported size and reconstruction error repeated across
five fresh processes. See the [payload and error table](../docs/guides/bci_codec.md#electrode-packet-size-and-reconstruction-error)
for the effect of packet duration on the budget.

### Recording codec command line

The installed API, console and file runners hash their source files directly
from the checkout on Linux and Windows. Each runner includes the build inputs
and codec implementations. The console runner adds the command and simulation
sources. The file runner also hashes its fixture, scripts and reference report.
Use the same revision and compare the path lists before comparing times.
Keep the original digests with each run. Older reports can list fewer inputs.

The [installed waveform results](results/waveform_recording_workflows.json)
give the full-mode packet, framed file and decoded field identities.
The installed API uses the mono challenge WAV. The console and file
commands use the four-channel fixture. Compare `payload_bytes` before
adding header and length fields, then `framed_bytes` for the saved file.
The installed API and the console use different packet length prefixes
in their hashes. Compare each digest with its own runner.

Before building and after measuring, compare each source file byte for byte
with its blob in the recorded Git commit. Reject the run if a file is missing
or differs. For example, compare `git hash-object --no-filters <path>` with
`git rev-parse <commit>:<path>` from the root of the checkout. On Windows,
Git can normalise CRLF to LF and hide a change in the bytes that the runner
reads. For an exported source tree, compare the raw SHA-256 digests with
those of the committed blobs. Record the revision and both checks with the
measurement. For the file workflows, check the generated CLI reference
against the final report from the same campaign.

Install the base wheel and its matching engine in a clean environment
with the pinned `requirements/wheels-test.txt` dependencies. Run from
outside the checkout in an existing output directory. Choose an available
CPU and record its model and the observed load on its sibling.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1

cpu=4
taskset -c "$cpu" /path/to/venv/bin/python -I -B \
  /path/to/checkout/benchmarks/bench_codec_cli.py \
  --base-wheel /path/to/sc_neurocore-4.3.0-py3-none-any.whl \
  --engine-wheel /path/to/matching-engine.whl \
  --processor 'CPU model' --output codec-cli-comparison.json
```

The runner regenerates the 1,027-row LIF raster and its equivalent legacy
RLE input. The waveform and event cases use the retained synthetic PCM16
fixture with 48,000 rows and four channels at 24 kHz. The normal
`sc-neurocore codec benchmark` command runs every installed variant and
every recorded legacy raster case. The seeded simulation also exports,
verifies and decodes its recording. Each workload uses the recorded framing
and checks input, packet and decoded output identities.

The JSON contains both backends, five timings per backend by default, median
encode and decode times, the simulation's full workflow timings, wheel hashes,
runtime versions and CPU affinity where available. Use `--repetitions 1` for
a quicker parity check. Full mode now corrects spatial drift. Its packets
and reconstructed fields differ from the earlier recording, including in
an installation without compression extras. The prior timings
include the [hardware and timing scope](../docs/benchmarks/BENCHMARKS.md#recording-codec-command-line-benchmarks).

The command and file runners share a [full-mode reference](fixtures/codec_cli_waveform.json)
for the [four-channel WAV](fixtures/codec_cli_pcm16.wav). Both require the
original input digest and frame settings. There are eleven frames of 4,096
rows and a final 2,944 rows. The packet digest covers each four-byte
big-endian length followed by its packet. The decoded digest covers each
frame's field names in sorted order and their C-order array bytes.
The byte counts below exclude length prefixes and file metadata.

| Background filter | zlib bytes | Zstandard bytes |
|---|---:|---:|
| None | 9,589 | 9,887 |
| PyWavelets db4 | 9,588 | 9,886 |

For each filter setting the two compressors must yield the same decoded
fields. The Python and Rust writers must also agree byte for byte within
each setting. No reference is generated from the timed output.

### Cold-process codec file workflows

Both platforms read the original cases from
`benchmarks/results/codec_cli_backends.json` and the full-mode identities
above. Each file benchmark records both input digests. When an identity
changes, repeat both file runs against the new bytes. See the
[Linux measurement conditions](../docs/benchmarks/BENCHMARKS.md#linux-codec-measurement-conditions).

Install the matching Python and Rust wheels in one Linux environment
with the runtime lock. Keep the repository and output directory
separate. Choose a logical CPU on the host and monitor its SMT sibling.
The runner uses GNU time for per-command peak RSS.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
cpu=2
cpu_model=$(awk -F ': ' '/^model name/{print $2; exit}' /proc/cpuinfo)
cd "$RUN_DIR"
taskset -c "$cpu" python -I -B "$CHECKOUT/benchmarks/bench_codec_file_workflows.py" \
    --base-wheel "$BASE_WHEEL" --engine-wheel "$ENGINE_WHEEL" \
    --processor "$cpu_model" --output cold-file-workflows.json --repetitions 5
```

Give `CHECKOUT`, `BASE_WHEEL`, `ENGINE_WHEEL` and `RUN_DIR` absolute paths.
All 18 normal variants and 10 legacy RLE workloads use the same inputs
and settings as the codec-only matrix. Each measured pair publishes a
framed recording and an NPZ export. Before retaining a sample, the
runner checks the compressor-specific reference payload and compares the exported fields.
[Measured file workflow results and hardware](../docs/benchmarks/BENCHMARKS.md#cold-process-codec-file-workflows).

For a second run with [recording byte limits](../docs/guides/spike_codec_cli.md#recording-byte-limits),
choose a new output file and add `--max-output-bytes 1048576 --max-decoded-bytes 2097152`.
The encoder limits the complete file. The decoder limits all array values
in a recording together. The report records both settings under `limits`.
An omitted limit appears as `null` and leaves the corresponding command
unchanged. If any input exceeds a limit the runner stops without writing
a comparison. Keep runs with different settings separate. The earlier
Linux and Windows reports linked above predate these options. They
measure the commands without limits.

### Windows codec measurements

Install the matching base and Rust wheels with the locked wheel-test
dependencies. Use the installed CPython 3.14 interpreter from a new
output directory outside the checkout. Set `$checkout`, `$base`,
`$engine` and `$wav` to absolute paths. The recorded run used logical
CPU 4. Choose a CPU available to the process and record the actual mask.

```powershell
$cpu = (Get-CimInstance Win32_Processor).Name.Trim()
$process = Get-Process -Id $PID
$process.ProcessorAffinity = 16
$process.Refresh()
if ($process.ProcessorAffinity.ToInt64() -ne 16) { throw 'Unexpected CPU affinity' }
$env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = $env:RAYON_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = $env:NUMEXPR_NUM_THREADS = '1'
$env:BLIS_NUM_THREADS = $env:VECLIB_MAXIMUM_THREADS = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$wheels = @('--base-wheel', $base, '--engine-wheel', $engine, '--processor', $cpu)
python -I -B "$checkout/tools/installed_codec_acceptance.py" @wheels --checkout $checkout --profile native --recording $wav --repetitions 7 --output installed.json
if ($LASTEXITCODE) { throw 'Installed acceptance failed' }
python -I -B "$checkout/benchmarks/bench_codec_file_workflows.py" @wheels --repetitions 5 --output files.json
if ($LASTEXITCODE) { throw 'File workflows failed' }
python -I -B "$checkout/benchmarks/bench_codec_cli.py" @wheels --repetitions 5 --output commands.json
if ($LASTEXITCODE) { throw 'Command comparison failed' }
```

Run these commands sequentially. The Windows file runner uses the
installed `sc-neurocore.exe` directly. It reports null for GNU time
metadata and peak RSS. Linux requires a positive RSS reading from GNU time.
For the retained PCM16 fixture, full and waveform modes select fixed
packet hashes and byte counts for the active compressor. The full-mode
decoded digest also depends on the background filter.
The [paired Windows results](../docs/benchmarks/BENCHMARKS.md#windows-codec-workflows)
include hardware details and measurement boundaries.

### Lossless waveform file baselines

Install matching SC-NeuroCore base and engine wheels with the locked
`requirements/wheels-test.txt` dependencies. Use Python 3.14, which reads
multichannel WAV input. Make FLAC, WavPack and WvUnpack, Zstandard, and xz
available on the executable search path. The zlib baseline uses the
installed interpreter's standard library.

Run outside the checkout on an existing output volume. Supply the retained
mono challenge WAV and the four-channel [synthetic fixture](fixtures/codec_cli_pcm16.wav).
The recorded input hashes identify the exact corpus.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1

cpu=4
taskset -c "$cpu" /path/to/venv/bin/python -I -B \
  /path/to/checkout/benchmarks/bench_waveform_lossless_files.py \
  --base-wheel /path/to/base.whl --engine-wheel /path/to/matching-engine.whl \
  --processor 'CPU model' --repetitions 5 --output waveform-files.json \
  /path/to/0052503c-2849-4f41-ab51-db382103690c.wav \
  /path/to/checkout/benchmarks/fixtures/codec_cli_pcm16.wav
```

The file comparison uses the same PCM16 checks as the waveform container
and spike event comparisons. It checks every input before inspecting
the wheels or running an encoder. Both source and decoded WAV files must contain
the complete declared data chunk and a whole number of frames. The report
includes the SHA-256 digest of the shared input reader.

For multichannel input the runner writes a standard PCM WAV header before
timing. It keeps the sample ordering and rate, and all methods read the
same prepared file. Each measurement includes executable startup and file
I/O. The report records the exact commands, both input hashes, reconstructed
PCM digests and the complete compressed sizes.

The external compressors run as separate processes. Their command
documentation and upstream licences are available from
[FLAC options](https://xiph.org/flac/documentation_tools_flac.html),
[FLAC licence](https://xiph.org/flac/license.html),
[WavPack options](https://www.wavpack.com/wavpack_doc.html),
[WavPack licence](https://github.com/dbry/WavPack/blob/master/COPYING),
[Zstandard options](https://github.com/meta/zstd/blob/dev/programs/zstd.1),
[Zstandard licence](https://github.com/meta/zstd/blob/dev/LICENSE),
[zlib licence](https://zlib.net/zlib_license.html) and
[xz options and licence](https://www.tukaani.org/xz/).

The [measured comparison](../docs/benchmarks/BENCHMARKS.md#lossless-waveform-file-baselines)
defines the timing boundary and links the raw samples.

### Installed codec catalogue

Install the base wheel and matching engine wheel in a clean environment
using the pinned dependencies in `requirements/wheels-test.txt`. Run
from outside the checkout. The original mono PCM16 challenge recording
supplies the waveform and event samples. The installed check requires
a nonempty PCM16 WAV sampled at 3 kHz or higher. It checks the declared
precision and frame size and rejects partial frames and truncated audio
before writing a report. Raster families use the
deterministic LIF simulation. Omit the recording to use simulated input
for both.

```sh
export RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1

cpu=4
taskset -c "$cpu" /path/to/venv/bin/python -I -B \
  /path/to/checkout/tools/installed_codec_acceptance.py \
  --checkout /path/to/checkout --profile native \
  --base-wheel /path/to/sc_neurocore-4.3.0-py3-none-any.whl \
  --engine-wheel /path/to/matching-engine.whl \
  --recording /path/to/0052503c-2849-4f41-ab51-db382103690c.wav \
  --processor 'CPU model' --repetitions 7 --output installed-codecs.json
```

Choose an available CPU and observe activity on its SMT sibling.
Omit `--repetitions` and `--processor` for installation acceptance.
For base-only acceptance, use a separate environment, `--profile python`
and no engine wheel. For older engine compatibility, use
`--profile legacy` with the current base package and the earlier engine
wheel. Each result reports `native_scope` for encoding and
`decoder_native_scope` for decoding. A full-mode waveform reader can
still use an earlier Rust container when its writer lacks channel
feedback. The report then lists `rust` under `decoder_only_backends`.
The runner checks that explicit Rust encoding fails in this configuration
and reads the Python packet with the older Rust decoder.
The paired benchmark rotates backend order and retains each full
round-trip duration. [Measured hardware and results](../docs/benchmarks/BENCHMARKS.md#installed-codec-catalogue).

### Recorded spike-event and band-power streams

Install the matching Python and optimised engine wheels in a fresh environment.
The spike-event and whole-waveform runners require nonempty PCM16 WAV
data. Each frame must include one 16-bit sample per channel. If the final frame
is incomplete or the declared data are truncated, the runner stops before
measuring either backend. Use the original PCM16 challenge recording and
[S001R01.edf](https://physionet.org/files/eegmmidb/1.0.0/S001/S001R01.edf).

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 BLIS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1

taskset -c 4 python -B benchmarks/bench_spike_event_stream.py \
  --wav /path/to/0052503c-2849-4f41-ab51-db382103690c.wav \
  --edf /path/to/S001R01.edf --repetitions 7 --output spike-events.json
```

The Linux workstation used logical CPU 4 on sibling pair 4 / 10. Choose an available physical
core and observe activity on both siblings when using another host.
The output includes the acquisition hashes, installed module hashes, measured
setup and encoding/decoding times, packet latency, event rate and bitrate.
The two backends must encode the same bytes, cross-decode the packets and
return identical bins, offsets and band-power values.

### Whole waveform containers

The whole waveform benchmark runs all five WFC2 modes through installed
Python and whole-container Rust wheels. Use the original mono challenge
file `0052503c-2849-4f41-ab51-db382103690c.wav` and the pinned 64-channel
PhysioNet EEG recording. The [packet record](results/waveform_container_quality.json)
gives the input SHA-256 values, all five modes and per-channel errors.
For each dependency set, compare the `packet_sha256`, `packet_bytes` and
`quality` fields in the output with the corresponding profile. The
record omits timings because the measurements used shared processors.

```sh
curl -fLO https://physionet.org/files/eegmmidb/1.0.0/S001/S001R01.edf
export RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1

cpu=4
taskset -c "$cpu" python benchmarks/bench_waveform_container.py \
  --wav 0052503c-2849-4f41-ab51-db382103690c.wav --edf S001R01.edf \
  --repetitions 5 --output wfc2-comparison.json
```

Choose an available CPU and observe activity on its SMT sibling. Run in a
plain environment with the two release wheels, then repeat in a separate
environment with the same wheels and pinned `zstandard==0.26.0` and
`PyWavelets==1.10.0`. Use a separate output file for each environment.

For each input and mode, the benchmark checks both writers and both
readers once before the measured calls. Each timed packet must match
the warmup packet. The benchmark repeats the cross-decode after timing.
Each result includes the setup, encode and decode times in nanoseconds.
Compare `input_sha256` for the file and `samples_sha256` for the sample
matrix. The decoded sample and event hashes cover the arrays in C order.
Samples are float32 for the two lossy modes that reconstruct a waveform
and int16 for lossless modes. Rasters use int8. Record the host byte order.

The `channel_rmse_adc_units` and `channel_max_abs_error_adc_units` arrays
follow the original electrode order. A recording with no detected events
has undefined precision and recall, reported as `null`. The detector
comparison still checks every position. The signal-to-error ratio is
undefined when the input or error power is zero. A silent recording
therefore has no finite ratio even when it round-trips exactly.

On Windows, use the same inputs and thread counts in two clean Python 3.14
environments. From the checkout root, with the installed wheels active,
run the following in PowerShell. Change the output filename for the second
profile. The measured runs used logical CPU 8. Pick an available logical
processor on the measurement host and record its index. The child process
inherits the shell's CPU affinity.

```powershell
$env:RAYON_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = $env:NUMEXPR_NUM_THREADS = $env:BLIS_NUM_THREADS = "1"
$env:VECLIB_MAXIMUM_THREADS = "1"
$process = Get-Process -Id $PID
$process.ProcessorAffinity = 1 -shl 8
$process.Refresh()
if ($process.ProcessorAffinity.ToInt64() -ne 256) { throw 'Unexpected CPU affinity' }
python -B benchmarks/bench_waveform_container.py `
  --wav 0052503c-2849-4f41-ab51-db382103690c.wav --edf S001R01.edf `
  --repetitions 5 --output wfc2-windows-base.json
```

The base profile uses Zstandard when Python ships zlib-ng and
`compression.zstd`. Keep the default Rust wheel features enabled.
Compare the source and installed hashes for both the waveform codec and
its section compressor before interpreting a timing difference.

[Measured hardware and paired results](../docs/benchmarks/BENCHMARKS.md#whole-waveform-containers).

The lossless waveform benchmark measures stream setup and every packet
encode and decode on the pinned PhysioNet EEG recording. Install the
Python wheel and the Rust release wheel built with Cargo's `gpu` feature.

```sh
curl -fLO https://physionet.org/files/eegmmidb/1.0.0/S001/S001R01.edf
export RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1

cpu=5
adapter='GeForce GTX 1070 Ti'
driver='NVIDIA 580.196.07'
SC_GPU_ADAPTER="$adapter" taskset -c "$cpu" \
    python benchmarks/bench_waveform_stream_backends.py S001R01.edf \
    --repetitions 5 --gpu --gpu-driver "$driver" --output waveform-backends.json
```

Replace the CPU, adapter and driver values with the executing machine's
values and observe competing activity on the SMT sibling. The benchmark
verifies the recording SHA-256, every packet and every decoded sample.
Omit both GPU options for a CPU comparison. The GPU path uses one group
per channel and the Rust CPU decoder.
[Measured profiles and hardware](../docs/benchmarks/BENCHMARKS.md#lossless-waveform-streaming-backends).

### Address-event packets and localhost UDP

The address-event harness measures full AERX and AERI containers and runs
two separate UDP measurements. The first uses raw events on localhost.
The second uses the raster adapter, including conversion on both sides.
Install the matching Python and Rust wheels and h5py 3.16.0. Use the
original SHD test split. The Linux workstation used logical CPU 4 on
sibling pair 4 / 10. Choose an available CPU and observe activity on the
physical core when reproducing on another host.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 BLIS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1

for bits in 8 16; do
    taskset -c 4 python -B benchmarks/bench_address_events.py compare \
        --timestamp-bits "$bits" --output "address-events-synthetic-$bits.json"
    taskset -c 4 python -B benchmarks/bench_address_events.py compare \
        --timestamp-bits "$bits" --shd shd_test.h5 --recording 0 \
        --output "address-events-shd-$bits.json"
done
```

Each comparison uses two warmups, nine resident pairs and five fresh
processes per backend and input. The result includes packet sizes, raw
samples and first-call RSS.
[Hardware and paired results](../docs/benchmarks/BENCHMARKS.md#address-event-packets-and-localhost-udp).

The Linux raster, delta, ISI and predictive reports below use installed
wheels on a shared HP ProLiant ML350p Gen8. The examples reproduce
individual cases. The recorded workers ran concurrently, one per physical
core with both backends pinned to the same logical CPU. Each report lists
the actual affinity, competing activity and timing samples for its cases.
For a latency baseline, repeat on reserved cores and record the new load.

Install the Python and Rust wheels to measure complete SSCF packets and
bounded pull streams. Pin both paths to one logical CPU and monitor
activity on its SMT sibling. The sample rate labels acquisition time.
The timings measure processing time separately.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 BLIS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
cpu=4
for window in 8 20 64; do
    taskset -c "$cpu" python benchmarks/bench_raster_stream.py compare \
        --window-size "$window" --chunk-size 37 --sample-rate-hz 20000 \
        --warmups 2 --repetitions 9 --cold-repetitions 5 \
        --output "framed-raster-synthetic-$window.json"
    taskset -c "$cpu" python benchmarks/bench_raster_stream.py compare \
        --window-size "$window" --chunk-size 37 --sample-rate-hz 1000 \
        --shd shd_test.h5 --recording 0 --warmups 2 --repetitions 9 \
        --cold-repetitions 5 --output "framed-raster-shd-$window.json"
done
```

Recorded input requires `h5py`. The report includes whole-packet and
independent-frame digests and the last frame's actual row count. It
records encode, decode and round-trip durations, pull throughput and
the executed interpreter's Linux peak RSS.
[Measured results and hardware](../docs/benchmarks/BENCHMARKS.md#framed-spike-rasters-in-python-and-rust).

Install both wheels to compare Python and Rust DSCX and ISI on matching
binary rasters. The benchmark uses resident input, rotates backend order,
cross-decodes the packets and checks output before and after timing.
Run each group and precision with two warmups, nine timings and five
fresh interpreters for each lane.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 BLIS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
cpu=4
for group in 1 8 256; do
    for precision in 1 5; do
        taskset -c "$cpu" python benchmarks/bench_delta_codec.py compare \
            --group-size "$group" --precision "$precision" --host-profile shared \
            --warmups 2 --repetitions 9 --cold-repetitions 5 \
            --output "delta-synthetic-$group-$precision.json"
        taskset -c "$cpu" python benchmarks/bench_delta_codec.py compare \
            --group-size "$group" --precision "$precision" --host-profile shared \
            --warmups 2 --repetitions 9 --cold-repetitions 5 \
            --shd shd_test.h5 --recording 0 \
            --output "delta-shd-$group-$precision.json"
    done
done
```

Select a local logical CPU and observe competing work on its physical
core and SMT sibling. Use `--host-profile shared` for a functional run
without isolation. Recorded input uses the SHD test corpus and requires
`h5py`. Cold calls include input load and setup, process wall time and
Linux executed-interpreter peak RSS. Quantised results include occupancy
deviations relative to direct binning.
[ML350 results and hardware profile](../docs/benchmarks/BENCHMARKS.md#inter-channel-delta-codec-in-python-and-rust).

Run the ISI comparison with the normal Python and Rust wheels installed.
The harness validates matching packets and cross-decoding before and after
timing. Each report separates encode, decode and round trip timing and
retains every measured sample. Fresh interpreter timings use the first
recording as a representative input and include separate import and process
costs. Warm throughput uses the sum of resident codec call durations over
the whole cohort. Compare runs on the same physical core and record
competing work on that core and its SMT sibling.
The [Linux comparison](results/isi_codec_backends.json) and the
[Windows comparison](results/isi_codec_windows.json) report
Python and Rust timings with the hardware specified for every case.
Raw reports use schema version 3 and record the sample-grid conversion under
`rasterisation`. The value is null for synthetic input. The combined
comparison uses the same spelling for the recorded cohort.

```sh
python benchmarks/bench_isi_codec.py --entropy auto --repetitions 63 --output isi-synthetic.json
python benchmarks/bench_isi_codec.py --shd shd_test.h5 --entropy huffman \
  --precision 5 --output isi-shd-huffman-quantised.json
```

The recorded-input run requires `h5py` and the uncompressed
[Spiking Heidelberg Digits test split](https://zenkelab.org/resources/spiking-heidelberg-datasets-shd/).
Cramer, Stradmann, Schemmel and Zenke provide the dataset under CC BY 4.0.
The harness uses all 700 channels and bins each recording to millisecond
indices through its last event. Events that occupy the same channel and bin
coalesce in the binary raster. Quantised runs apply the requested precision
to that raster and retain their separate timing and packet sizes.

For the [Windows ISI comparison](../docs/benchmarks/BENCHMARKS.md#windows-isi-measurements-under-concurrent-load),
start one PowerShell session for each entropy and precision pair.
Use logical processors 0 and 2 for auto, 4 and 6 for Huffman, and 8 and
10 for varint, with precision 1 first and 5 second in each pair.
Select available processors on other hardware. Run the two commands in
order for each worker, using a new output directory on repeat runs.
The example below shows the first worker.

```powershell
$entropy = "auto"
$precision = 1
$cpu = 0
$worker = Get-Process -Id $PID
$worker.ProcessorAffinity = 1 -shl $cpu
$env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = "1"
$env:RAYON_NUM_THREADS = $env:NUMEXPR_NUM_THREADS = $env:BLIS_NUM_THREADS = "1"
$env:VECLIB_MAXIMUM_THREADS = "1"
python -B benchmarks/bench_isi_codec.py --entropy $entropy --precision $precision `
  --warmups 2 --repetitions 63 --cold-repetitions 5 `
  --output "synthetic-$entropy-precision-$precision.json"
if ($LASTEXITCODE -ne 0) { throw "Synthetic measurement failed" }
python -B benchmarks/bench_isi_codec.py --shd shd_test.h5 --entropy $entropy `
  --precision $precision --warmups 2 --repetitions 7 --cold-repetitions 5 `
  --output "shd-$entropy-precision-$precision.json"
if ($LASTEXITCODE -ne 0) { throw "SHD measurement failed" }
```

The predictive comparison exercises complete packets through
`PredictiveSpikeCodec` with both wheels installed. It times each predictor
independently and checks exact packets, statistics and cross-decoding before
and after each measured workload. Precision 1 is lossless. Larger precision
merges complete time bins before prediction. Use the same affinity and
single-thread numerical-library settings for both backends.

```sh
cpu=4
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1
export BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
taskset -c "$cpu" python benchmarks/bench_predictive_codec.py compare \
  --predictor context --precision 1 --host-profile shared \
  --warmups 1 --repetitions 5 --cold-repetitions 5 \
  --output predictive-context-synthetic.json
taskset -c "$cpu" python benchmarks/bench_predictive_codec.py compare \
  --predictor world_model --precision 2 --host-profile shared \
  --warmups 1 --repetitions 5 --cold-repetitions 5 \
  --shd shd_test.h5 --recording 0 --output predictive-world-model-shd.json
```

Set `cpu` to an available logical CPU and record its physical core's sibling
activity. Each report retains the affinity, host loads, dataset and packet
digests, source and extension digests, all timing samples and the first
call in separate interpreter processes. On Linux, cold peak resident memory
is read from the executed interpreter's `VmHWM`. The `world_model` Rust path
retains NumPy for probability evaluation and uses Rust for the weight update
and ISI packet. See the [paired results](../docs/benchmarks/BENCHMARKS.md#predictive-codec-python-and-rust-timing).

| Script | Description |
|--------|-------------|
| `bench_nir_graph.py` | Interleaved monolithic-parent/modular-candidate comparison for NIR import, hardware-graph lowering, FPGA compilation, process wall time, and RSS; fails on generated-byte drift unless `--allow-output-change` states an intentional one, always fails when the compared networks differ, and records source hashes, affinity, governor, frequency, host load, and polyglot applicability |
| `bench_bioware.py` | Interleaved monolithic-parent/modular-candidate comparison for cold import and a deterministic MEA→AER→SC→opto pipeline; fails on canonical-output drift and records all Bioware source hashes, affinity, load, RSS, and truthful Python-only applicability |
| `bench_asic_flow.py` | Interleaved monolithic-parent/modular-candidate comparison for cold import, deterministic ASIC deck generation, manifest-bearing bundle writes, process wall time, and RSS; fails on generated-byte drift and records source hashes, affinity, load, and removed-mirror applicability |
| `bench_quantum_annealing_modularisation.py` | Interleaved single-file-parent/modular-candidate comparison for cold import, deterministic SC-to-Ising compilation, Python solve, process wall time, and RSS; records raw samples, source hashes, affinity, and host-load limits |
| `bench_safety_certification.py` | Interleaved parent/candidate comparison for safety-package import and deterministic in-memory evidence generation; records raw samples, source hashes, affinity, host-load limits, and non-applicability of removed report-generator mirrors |
| `bench_cli_startup.py` | Interleaved parent/candidate cold-start comparison for Python CLI import, `--version` dispatch, process wall time, and maximum RSS; records source hashes, affinity, governor, and host-load limits |
| `bench_dna_mapper_import.py` | Interleaved flat-parent/modular comparison for DNA mapper import, repeated one-gate compilation, process wall time, and maximum RSS; records raw samples, source hashes, and host limitations |
| `bench_evo_substrate.py` | Source-bound Python evolutionary-operator timings with raw samples, summary statistics, affinity, governor, frequency, and host-load evidence |
| `bench_evo_substrate_multilang.py` | Fail-closed Rust/Julia/Go/Mojo/Python kernel parity and timing with interleaved samples, source digest, toolchain context, and explicit unavailable-backend reporting |
| `bench_connor_stevens_mojo.py` | Source-hashed Python/Rust/Mojo parity and timing for the executable Connor-Stevens Mojo lane, including exact events, bounded six-state traces, affinity, runtime versions, and host load |
| `bench_hodgkin_huxley_mojo.py` | Source-hashed Python/Rust/Mojo parity and timing for the executable Hodgkin-Huxley Mojo lane, including exact events, bounded four-state traces, affinity, runtime versions, governor, and host load |
| `bench_adex.py` | Source-hashed Python/Rust/Julia/Go/Mojo parity and timing for the maintained AdEx baseline-Euler recurrence, including exact event vectors, bounded voltage/adaptation traces, complete packet digests, final state, affinity, runtime versions, governor, and host load |
| `bench_model_expif.py` | Source-hashed Python/Rust/Julia/Go/Mojo parity and timing for the deterministic zero-noise Fourcaud-Trocmé ExpIF source profile, including complete voltage/refractory/event packets, exact events, bounded state traces, affinity, runtime versions, governor, and host load |
| `bench_model_lapicque.py` | Source-hashed Python/Rust/Julia/Go/Mojo public-dispatch parity and timing for the Lapicque exact constant-current RC flow, including exact events, bounded voltage traces, measured order, final state, affinity, runtime versions, governor, and host load |
| `bench_model_perfect_integrator.py` | Source-hashed Python/Rust/Julia/Go/Mojo public-dispatch parity and timing for the Naud-Gerstner 2012 exact held-current integral, including strict-boundary complete voltage/event packets, digests, measured order, final state, affinity, runtime versions, governor, and host load |
| `bench_model_quadratic_if.py` | Source-hashed Python/Rust/Julia/Go/Mojo public-dispatch parity and timing for the Latham 2000 normalised QIF source profile, including complete voltage/event packets, arbitrary source parameters, executable Rust-safety evidence, receipt/schema/RTL custody, measured warm-call order, final state, affinity, runtime versions, governor, and host load |
| `bench_model_theta.py` | Source-hashed Python/Rust/Julia/Go/Mojo complete-packet parity and timing for the Theta exact held-drive flow, including byte-identical aligned events, bounded circular phase, arbitrary phase/timestep Rust/PyO3, executable safety Rust, receipt/descriptor/schema/RTL/formal/Yosys/readiness custody, stable dispatcher and measured warm-call orders, final state, affinity, runtime versions, governor, and host load |
| `bench_model_dpi_neuron.py` | Source-hashed Python/Rust/Julia/Go/Mojo public-dispatch parity and timing for the coupled Indiveri-Stefanini-Chicca (2010) DPI equations, including exact events, bounded membrane traces, all final states, executable Rust-safety evidence, stable dispatcher and measured warm-call orders, affinity, runtime versions, governor, and host load |
| `bench_neuron_integrators.py` | Research-only cross-language RK4 neuron integrator parity and timing for Python / Rust / Julia / Go / Mojo |
| `bench_live_control_updates.py` | Local regression evidence for generated live-control update sequences, static RTL regeneration, staged overflow/underflow trap capture, and selected sticky-trap clear semantics |
| `benchmark_regression_gates.json` | Manifest of benchmark artefacts and metrics enforced by `tools/benchmark_evidence_gate.py` |
| `bench_v2_vs_v3.py` | Compare v2 (pure-Python) vs v3 (Rust engine) performance |
| `benchmark_advanced_modules.py` | Benchmark advanced module operations |
| `benchmark_sc.py` | Core stochastic computing primitives |
| `benchmark_suite.py` | Full 14-benchmark suite across 5 categories |

## Running

```bash
# Quick run
python benchmarks/benchmark_suite.py

# Full run (10x iterations) with markdown output
python benchmarks/benchmark_suite.py --full --markdown

# v2 vs v3 comparison
python benchmarks/bench_v2_vs_v3.py

# RK4 neuron integrator parity + timing
python benchmarks/bench_neuron_integrators.py

# Connor-Stevens executable Mojo-lane closure
PYTHONPATH=src taskset -c <cpu> .venv/bin/python \
  benchmarks/bench_connor_stevens_mojo.py \
  --json benchmarks/results/bench_connor_stevens_mojo.json

# Hodgkin-Huxley executable Mojo-lane closure
PYTHONPATH=src:bridge taskset -c <cpu> .venv/bin/python \
  benchmarks/bench_hodgkin_huxley_mojo.py \
  --json benchmarks/results/bench_hodgkin_huxley_mojo.json

# AdEx five-backend baseline-Euler closure
PYTHONPATH=src:bridge taskset -c <cpu> .venv/bin/python \
  benchmarks/bench_adex.py \
  --json benchmarks/results/bench_adex.json

# ExpIF five-backend Fourcaud-Trocmé source-profile closure
PYTHONPATH=src:bridge taskset -c <cpu> .venv/bin/python \
  benchmarks/bench_model_expif.py \
  --json benchmarks/results/bench_expif.json

# Lapicque five-backend exact-flow closure
PYTHONPATH=src:bridge taskset -c <cpu> .venv/bin/python \
  benchmarks/bench_model_lapicque.py \
  --json benchmarks/results/bench_lapicque.json

# Perfect Integrator five-backend source-equation closure
PYTHONPATH=src:bridge taskset -c <cpu> .venv/bin/python \
  benchmarks/bench_model_perfect_integrator.py \
  --json benchmarks/results/bench_perfect_integrator.json

# Quadratic IF five-backend exact-flow closure
PYTHONPATH=src:bridge taskset -c <cpu> .venv/bin/python \
  benchmarks/bench_model_quadratic_if.py \
  --json benchmarks/results/local_python_2026-06-16_quadratic_if_exact_flow.json

# Theta five-backend exact-flow closure
PYTHONPATH=src:bridge taskset -c <cpu> .venv/bin/python \
  benchmarks/bench_model_theta.py \
  --json benchmarks/results/local_python_2026-06-16_theta_exact_flow.json

# DPI five-backend coupled-circuit Euler closure
PYTHONPATH=src taskset -c <cpu> .venv/bin/python \
  benchmarks/bench_model_dpi_neuron.py \
  --json benchmarks/results/local_python_2026-12-15_dpi_neuron_circuit.json

# DNA mapper refactor regression evidence
python benchmarks/bench_dna_mapper_import.py \
  --baseline-root <parent-root> \
  --candidate-root . \
  --output benchmarks/results/local_python_2026-07-12_dna_mapper_import.json

# Safety-evidence modularisation regression evidence
python benchmarks/bench_safety_certification.py \
  --baseline-root <parent-root> \
  --candidate-root . \
  --output benchmarks/results/local_python_2026-07-12_safety_certification.json

# Quantum-annealing modularisation regression evidence
python benchmarks/bench_quantum_annealing_modularisation.py \
  --baseline-root <parent-root> \
  --candidate-root . \
  --output benchmarks/results/local_python_2026-07-12_quantum_annealing_modularisation.json

# ASIC-flow modularisation regression evidence
PYTHONHASHSEED=0 PYTHONPATH=src python benchmarks/bench_asic_flow.py \
  --baseline-root <parent-root> \
  --baseline-ref <parent-sha> \
  --candidate-root . \
  --iterations 30 --warmups 2 \
  --output benchmarks/results/bench_asic_flow.json

# NIR hardware-graph modularisation regression evidence
PYTHONHASHSEED=0 PYTHONPATH=src taskset -c <cpu> \
  .venv/bin/python benchmarks/bench_nir_graph.py \
  --baseline-root <parent-root> \
  --baseline-ref <parent-sha> \
  --candidate-root . \
  --iterations 30 --warmups 2 \
  --output benchmarks/results/bench_nir_graph.json

# Bioware modularisation regression evidence
PYTHONHASHSEED=0 PYTHONPATH=src taskset -c <cpu> \
  .venv/bin/python benchmarks/bench_bioware.py \
  --baseline-root <parent-root> \
  --baseline-ref <parent-sha> \
  --candidate-root . \
  --iterations 30 --warmups 2 \
  --output benchmarks/results/bench_bioware.json

# Autonomous-learning Python/Rust/Torch/Go/Julia regression evidence
PYTHONHASHSEED=0 PYTHONPATH=src \
  .venv/bin/python benchmarks/bench_autonomous_learning.py \
  --baseline-root <parent-root> \
  --baseline-lib <parent-libautonomous_learning.so> \
  --baseline-ref <parent-sha> \
  --candidate-root . \
  --candidate-lib <candidate-libautonomous_learning.so> \
  --candidate-ref working-tree-learning-bridge \
  --iterations 5 --warmups 1 --steps 1024 \
  --output benchmarks/results/bench_learning_bridge.json

# Evolutionary substrate on Linux, from a clean checkout without the extension.
# Set CPU to one available logical processor and BUILD to an empty absolute directory.
PYTHONHASHSEED=0 PYTHONPATH=src taskset -c "$CPU" \
  .venv/bin/python benchmarks/bench_evo_substrate.py \
  --samples 30 --warmups 2 \
  --output benchmarks/results/bench_evo_substrate.json

# Build the three native libraries or executables from the same revision.
PYO3_PYTHON="$PWD/.venv/bin/python" cargo build --locked --release \
  --manifest-path crates/evo_substrate_core/Cargo.toml --target-dir "$BUILD/rust"
suffix="$(.venv/bin/python -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"
cp "$BUILD/rust/release/libevo_substrate_core.so" \
  "src/sc_neurocore/evo_substrate/evo_substrate_core$suffix"
GO_BINARY="$BUILD/evo-go"
MOJO_BINARY="$BUILD/evo-mojo"
(cd src/sc_neurocore/accel/go/evo_substrate && go build -o "$GO_BINARY" .)
(cd src/sc_neurocore/accel/mojo && pixi run --locked mojo build \
  --target-cpu x86-64-v3 -o "$MOJO_BINARY" kernels/evo_substrate_bench.mojo)
export JULIA_DEPOT_PATH="$BUILD/julia-depot"
julia --startup-file=no --project=src/sc_neurocore/accel/julia/evo_substrate \
  -e 'using Pkg; Pkg.instantiate(); using JSON'
PYTHONHASHSEED=0 PYTHONPATH=src taskset -c "$CPU" .venv/bin/python \
  benchmarks/bench_evo_substrate_multilang.py \
  --samples 30 --warmups 2 --go-binary "$GO_BINARY" --mojo-binary "$MOJO_BINARY" \
  --output benchmarks/results/bench_evo_substrate_multilang.json
```

The first command measures the Python workflow with NumPy. A second run
after building the extension will use Rust for genomic distance. Use a
different output file to retain both runs. Check `runtime.distance_backend`
before comparing timings.

For the five-language comparison, the report records SHA-256 digests of
the Go and Mojo executables and the Rust library. If you omit
`--go-binary`, the script builds Go once in a temporary directory.
Without `--mojo-binary` it invokes the compiler for every sample, outside
the measured loop. Use the locked build above for a recorded comparison.
Keep the raw samples and the host load and affinity with each report.
Reserve isolated cores and record clock frequency and governor before
publishing performance claims.

The Connor-Stevens closure artefact was captured with single-logical-CPU
affinity but without a kernel-reserved core while the workstation was loaded.
Its timings are local regression evidence only. Its scientific contract is the
exact `0/2/9` event envelope at `I=0/10/20` and the measured `2e-6` Mojo trace
bound over 100 candidate-first RK4 macro-steps.

The DNA import harness measures Python orchestration only. Its maintained Rust
safety mirror has a separate six-test contract. Earlier generated Julia and
Mojo DNA files did not parse, and the Go file contained only empty functions;
those false surfaces are not performance evidence and are no longer shipped.

The safety-evidence harness also measures Python orchestration rather than a
numerical kernel. Its committed 30-sample local run is source-hash bound and
records the non-exclusive workstation load. Median cold import, in-memory
generation, process wall, and maximum RSS changed by +16.62%, +37.31%, +6.18%,
and -1.31%, respectively. The generation median remains 0.172 ms while the
modular path performs full-field hashing and emits fail-closed reports. These
measurements are regression context, not publishable throughput claims. The
separate `SafetyMonitor` acceleration chain is outside this benchmark.

The quantum-annealing modularisation harness measures Python orchestration and
an explicitly selected Python solver. Its committed 30-sample local run is
source-hash bound and records median compile, cold import, solve, process wall,
and RSS changes of +99.65%, -25.37%, -16.67%, -23.21%, and -3.48%. Compile
remains 0.078 ms. CPU affinity was not exclusive and host load rose during the
capture, so the artefact is regression context rather than publishable
throughput or quantum-speedup evidence. The maintained Rust authority is
`engine/src/quantum.rs`; removed generated Rust safety, Go, Julia, and Mojo
files were nonfunctional mirrors, not comparison backends.

The ASIC-flow harness measures Python deck and bundle orchestration without
executing external EDA. Its parent and candidate payloads are byte-identical at
SHA-256 `ae901f9b10bdc61f0997964d6143568994625bdf89080f02cd58efbc83099653`.
The 30-sample capture records median cold import, deck generation, bundle write,
process wall, and RSS changes of +9.81%, +3.07%, +22.61%, -8.33%, and -7.41%.
CPU affinity was not exclusive and the workstation was under concurrent load,
so the timings are diagnostic only. Rust, Go, Julia, and Mojo entries record
the removal of nonfunctional mirrors rather than invented speed comparisons;
the maintained execution boundary is Yosys/OpenROAD/OpenSTA/KLayout/Magic/Netgen.

The NIR hardware-graph harness measures typed parser-to-FPGA orchestration rather
than neuron-dynamics arithmetic. Its parent and candidate payloads are
byte-identical at SHA-256
`32498fa1106229a4fe064862e20b86e0f0b1f0d42f8598d1988e06e68c13ef13` and
22,860 bytes. Across 30 interleaved samples, graph-lowering, FPGA-compilation,
cold-import, process-wall, and maximum-RSS medians changed by +7.09%, +24.98%,
-23.26%, -16.98%, and -0.97%. The run used CPU affinity without a reserved
core while other jobs could be active, so these values are local regression
diagnostics only. Rust, Go, Julia, and Mojo are not applicable to this metadata
lowering surface; the model-specific cross-language dynamics paths are separate.

## Rust Benchmarks

Criterion benchmarks are defined in `engine/benches/` and run via:

```bash
cd engine && cargo bench
```
