# Neuromorphic Datasets

**Module:** `sc_neurocore.datasets`
**Source:** `src/sc_neurocore/datasets/` — 8 files, 1832 lines
**Status (v3.16.0):** 18 package-level public symbols; 153 collected tests across the dataset and
`dataset` CLI test files; NumPy and h5py I/O with optional native decoding of
N-MNIST binary records through Go, Rust, Mojo or Julia, no synaptic kinetics. The "Poisson" encoder is actually
Bernoulli (§3.1, same wording issue as `network/stimulus.PoissonInput`).

This page covers the two encoders (`poisson_encode`, `latency_encode`),
the three event-camera / cochlear loaders (`load_nmnist`, `load_shd`,
`load_dvs_cifar10`), each of which can fall back to synthetic data when the
real archive is not on disk, and what a study needs to say which data it
used and how: manifests of the files on disk (§2.5), splits that keep every
speaker or recording on one side (§2.6) and encoders declared completely
enough to rebuild them (§3.3).

---

## 1. Public surface

`sc_neurocore.datasets.__init__` re-exports 18 symbols:

| Symbol | Source file | Role |
|--------|-------------|------|
| `poisson_encode` | `encoding.py` | Per-neuron Bernoulli draw → spike train |
| `latency_encode` | `encoding.py` | Continuous value → first-spike-time |
| `load_nmnist` | `loaders.py` | N-MNIST (Orchard 2015), 34×34 DVS |
| `load_shd` | `loaders.py` | Spiking Heidelberg Digits (Cramer 2022), 700 channels |
| `load_dvs_cifar10` | `loaders.py` | DVS-CIFAR10 (Li 2017), 128×128 DVS |
| `EventBinning`, `PoissonRates`, `FirstSpikeLatency` | `encoders.py` | Encoders with a complete declaration |
| `encoder_from_declaration` | `encoders.py` | Rebuild an encoder from its declaration |
| `EventDatasetManifest`, `build_manifest` | `manifest.py` | Files by SHA-256, samples by split, label and group |
| `verify_manifest`, `manifest_from_dict` | `manifest.py` | Compare a directory with a manifest; read one back |
| `SplitPlan`, `group_split`, `split_plan_from_dict` | `splits.py` | Divide a published split by whole groups |
| `group_overlap`, `leaked_groups` | `splits.py` | Groups shared by published splits; groups a plan leaks |

Each loader accepts `synthetic=True` to bypass disk reads — useful
for unit tests and for CI where the real archives are not stored.

Deliberate manifest, split and encoder validation messages raise
`sc_neurocore.datasets.refusals.DatasetRefusal`, a `ValueError` subclass.
Existing `except ValueError` callers remain compatible. Conversion and decoder
faults retain their original types. Studio training admission preserves only
marked validation reasons and maps unmarked parser faults to a fixed refusal;
Python-generated exception text is not included in HTTP responses.

---

## 2. Loaders

### 2.1 `load_nmnist`

```python
def load_nmnist(
    root: str | Path = "data/nmnist",
    train: bool = True,
    dt_ms: float = 1.0,
    T: int = 300,
    synthetic: bool = False,
    n_samples: int = 100,
    seed: int = 42,
) -> tuple[list[np.ndarray], np.ndarray]:
```

Loads the **N-MNIST** dataset:

> Orchard G., Cohen G., Jayawant A., Thakor N. "Converting Static
> Image Datasets to Spiking Neuromorphic Datasets Using Saccades."
> *Front Neurosci* 9:437 (2015).

34×34 ATIS DVS recordings of MNIST digits moved across the sensor by
saccadic eye movements. 10 classes.

Returns `(samples, labels)`:

- `samples`: list of `(N_events, 4)` arrays with columns
  `[x, y, polarity, timestamp_ms]`; real N-MNIST recordings use `float64`
  to retain timestamp precision before binning. Synthetic samples use `float32`.
- `labels`: `int64` array of length `len(samples)`

The real-data path expects the directory layout
`root/{Train,Test}/<class_id>/<sample>.bin`. Each `.bin` file is a
sequence of 40-bit events in the format published with the dataset,
parsed by the helper `_parse_nmnist_bin`:

| Bits | Meaning |
|------|---------|
| 39–32 (byte 0) | x address in pixels |
| 31–24 (byte 1) | y address in pixels |
| 23 | polarity (0 OFF, 1 ON) |
| 22–0 | timestamp in microseconds |

Incomplete 40-bit records are refused instead of silently discarded.
Timestamp conversion retains float64: narrowing to float32 can move events
across fractional bin and window boundaries.

Timestamps are returned in milliseconds (microseconds / 1000); `dt_ms`
does not affect the real path. The 34 × 34 sensor needs six address bits
per axis, which is why the addresses are whole bytes.

#### Native indexed SHD readers

`sc_neurocore.accel.shd_recordings.read_shd_recording(path, index)` returns one
float64 event matrix and its integer label. The manifest sample reader uses
this interface and refuses a recording whose actual label differs from the
manifest. Numeric variable-length time/channel vectors and the integer labels
must have matching recording counts. Seconds are widened before conversion to
milliseconds; an empty recording stays empty.

The Python/h5py reader is always available. Build the optional Rust reader using
the existing system HDF5 library and `pkg-config`; this standalone crate has no
Cargo dependency downloads:

```sh
cargo build --offline --locked --release --manifest-path src/sc_neurocore/accel/rust/safety/shd_native/Cargo.toml --target-dir /absolute/operator/path/shd-target
```

Set `SC_NEUROCORE_SHD_RUST_LIBRARY` to the generated
`/absolute/operator/path/shd-target/release/libsc_neurocore_shd.so`.
The public Rust API is `sc_neurocore_shd::read_shd_recording`; the shared C ABI
returns an owning result with `shd_read_c` and releases it with `shd_free_c`.
Rust owns selected HDF5 ids, native variable-length reclaim and result buffers;
its mutex serialises this reader's HDF5 calls.

Build the optional Go reader from
`src/sc_neurocore/accel/go` with system HDF5 headers/library and `pkg-config`:

```sh
go build -tags=hdf5 -buildmode=c-shared -o /absolute/operator/path/libshd.so ./services/loaders/cshared
```

Set `SC_NEUROCORE_SHD_GO_LIBRARY` to that absolute file before reading. This is
separate from the N-MNIST library setting. Julia uses the existing absolute executable
selected by `SC_NEUROCORE_SHD_JULIA_EXE`, with `backend="julia"`. Its standalone
standard-library CLI calls system HDF5 directly; no JuliaCall project is required.
On Linux, `SC_NEUROCORE_SHD_JULIA_HDF5_LIBRARY` can select an existing absolute
HDF5 library; otherwise the library name is `libhdf5_serial.so`.
Explicit `backend="rust"`, `backend="go"` or `backend="numpy"` selects those readers;
auto considers measured `shd-recording` backend order, otherwise Rust, Go, configured Julia and configured Mojo before Python. A configured native failure refuses the
read without substitution.

Rust and Go execute in fresh Python processes loading their actual HDF5 C ABIs.
Julia executes in its own runtime process. This
keeps Julia's already-loaded dependencies separate from system HDF5; direct
same-process library coexistence is not required. Each native read has a
30-second lifetime, inherits the caller's process group for supervised
cancellation, and exits if its parent dies. The caller reaps it. Julia installs
its Linux parent-death guard and 30-second alarm after runtime startup, before
loading and compiling the reader, and checks the expected parent before opening
HDF5. The Linux signal tracks
the creating parent thread. Startup still relies on the caller deadline and
supervisor process-group ownership; it is not guarded before Julia begins
executing the CLI. Actual blocked-open tests separately exercise parent death,
the native alarm, stale-parent refusal and public-call timeout/reaping. Library code
is operator-owned, never supplied by an experiment request.

`maximum_bytes` defaults to 64 MiB and limits the returned event matrix. It
is not an aggregate memory cap: HDF5 vectors, native copies and IPC buffers
use additional transient memory. This bound is distinct from the Studio
encoded-input admission budget. Cross-language
SHD comparison benchmarks remain under implementation; these native paths do not
establish whole-chain performance parity.

#### Mojo native SHD API

From a source checkout, the `shd` module in
`src/sc_neurocore/accel/mojo/kernels` provides
`read_shd_recording(path, index, maximum_bytes=67108864,
hdf5_library="libhdf5_serial.so")`. It returns owned row-major double values
and an int64 label, using direct system HDF5 calls through Mojo's dynamic FFI.
Compile the caller with that kernel directory on the Mojo import path, on a
64-bit host with system HDF5. No Python decoder is called. The owning context
closes identifiers in reverse order and reclaims each selected VLEN buffer;
errors propagate after cleanup. This API does not serialise foreign HDF5
callers and should run in an isolated process.

Compile the supervised standalone CLI from the checkout root:

```sh
mojo build --Werror --fp-mode contract=off src/sc_neurocore/accel/mojo/kernels/shd_cli.mojo -o /absolute/operator/path/shd-reader
```

Set `SC_NEUROCORE_SHD_MOJO_EXE` to that existing absolute executable and select
`backend="mojo"`. `SC_NEUROCORE_SHD_MOJO_HDF5_LIBRARY` optionally selects an
existing absolute system HDF5 file. This Linux CLI emits the same bounded
SHD protocol, arms a parent-death guard and native 30-second alarm before
reading, and runs in the caller's process group. The caller checks the whole
result and reaps the process. A declared incompatible library or executable
refuses without Python substitution. Actual blocked-FIFO tests independently
verify parent-death SIGKILL, process-group cancellation, the native SIGALRM
deadline and stale-parent refusal; the contained subreaper reaps its owned
reader. The guard is installed when the CLI begins execution, so runtime
startup remains under the caller deadline and supervisor ownership. Linux
parent-death signals follow the creating parent thread. These checks do not
establish full coverage or cross-language performance parity.

#### Optional native decoders

Both `load_nmnist` and the manifest-bound `read_event_sample` use the same
decoder. By default NumPy is available without a native build. To compile the
Go implementation from a checkout, run from `src/sc_neurocore/accel/go`:

```sh
go build -buildmode=c-shared -o /absolute/operator/path/libloaders.so ./services/loaders/cshared
export SC_NEUROCORE_DATASET_GO_LIBRARY=/absolute/operator/path/libloaders.so
```

The same C interface is available from Rust. From the checkout root:

```sh
cargo build --release --locked --manifest-path src/sc_neurocore/accel/rust/safety/nmnist_native/Cargo.toml --target-dir /absolute/operator/path/nmnist-target
export SC_NEUROCORE_DATASET_RUST_LIBRARY=/absolute/operator/path/nmnist-target/release/libsc_neurocore_nmnist.so
```

Automatic decoding uses the host's recorded `nmnist-recording` benchmark order.
Without matching measurements, Rust precedes Mojo, Julia and Go; NumPy remains the final floor.
Mojo uses the same C interface; build from the checkout root:

```sh
mojo build --Werror --fp-mode contract=off --emit shared-lib -o /absolute/operator/path/libnmnist.so src/sc_neurocore/accel/mojo/kernels/nmnist.mojo
export SC_NEUROCORE_DATASET_MOJO_LIBRARY=/absolute/operator/path/libnmnist.so
```

Julia uses an existing JuliaCall/PythonCall environment with matching package
versions. Configure it before starting Studio; reads do not install packages:

```sh
export SC_NEUROCORE_DATASET_JULIA_ENABLED=1
export PYTHON_JULIACALL_EXE=/absolute/operator/path/julia
export PYTHON_JULIACALL_PROJECT=/absolute/operator/path/julia-project
export PYTHON_JULIACALL_THREADS=1
export PYTHON_JULIACALL_HANDLE_SIGNALS=yes
export PYTHON_JULIACALL_STARTUP_FILE=no
```

The project must already contain PythonCall matching the installed JuliaCall.
JuliaCall performs JIT compilation on first use; warmup excludes that startup
from decoder timing. Disabled Julia is skipped by automatic selection, while
explicit Julia selection requires opt-in. Invalid runtime settings refuse the
read, including after a kernel has already been loaded. Runtime settings are
process-wide and cannot be changed after JuliaCall starts.

The library path is an operator setting, never part of an imported dataset or
workspace. Python does not build or download native libraries during reads.
An explicitly selected missing, unreadable or incompatible native library refuses
the read; it does not silently switch backends. The native decoder retains
float64 timestamps and refuses incomplete records before output mutation.
`sc_neurocore.accel.event_recordings.decode_nmnist_recording` also offers
explicit `backend="numpy"`, `backend="rust"`, `backend="mojo"`, `backend="julia"` or `backend="go"` selection for parity measurements.
This native path decodes the raw bytes; manifest verification, file selection
and encoder validation still use the same public dataset contracts.

`benchmarks/bench_event_recordings.py` compares the executable Rust, Mojo, Julia,
Go and NumPy decoders on a caller-supplied `.bin` recording. It checks exact output
parity before timing and records the file digest, CPU, warmup and repetitions.
All three native libraries and the configured Julia runtime must be available;
missing implementations are refused.
File I/O is outside the timed region; output allocation and the native call
are included. A format fixture can exercise the command, but its timings do
not qualify publisher datasets, training performance, latency or power.

### 2.2 `load_shd`

Loads the **Spiking Heidelberg Digits** dataset:

> Cramer B., Stradmann Y., Schemmel J., Zenke F. "The Heidelberg
> Spiking Data Sets for the Systematic Evaluation of Spiking Neural
> Networks." *IEEE Transactions on Neural Networks and Learning
> Systems* 33(7):2744-2757 (2022).

20-class English/German digit utterances (0–9 in two languages)
spike-encoded through Lauscher's artificial cochlea model. 700 input
channels.

Returns `(samples, labels)`:

- `samples`: list of `(T_per_sample, 700)` `bool` arrays (binned spike
  rasters). `T_per_sample` is `min(ceil(times.max() / (dt_ms/1000)) + 1, T)`.
- `labels`: `int64` array

The real-data path requires `h5py` (declared in extras) and reads
`root/shd_{train,test}.h5`. The H5 layout is the standard SHD release:
`/spikes/times[i]` in seconds, `/spikes/units[i]`, `/labels`, and
`/extra/speaker`. Spikes after the `T`-step window are dropped rather than
merged into the last bin.

Stored seconds are widened to `float64` before conversion to milliseconds and
binning, matching the manifest-bound training reader. Arithmetic in the source
`float16` dtype can shift events to an earlier bin even when the recorded time
itself is exact. Widening retains stored values; it cannot recover precision
lost when recordings were written.

#### Publisher integrity and release metadata

The [publisher's resource page](https://zenkelab.org/resources/spiking-heidelberg-datasets-shd/)
licenses SHD under CC BY 4.0 and supplies the dataset citation. Its
[checksum list](https://zenkelab.org/datasets/md5sums.txt) identifies the
compressed `shd_train.h5.gz` and `shd_test.h5.gz` files. Verify those archives
against the publisher list, then compare the SHA-256 of their complete
decompressed streams with the HDF5 files used by the manifest. A matching
archive does not prove that a separately cached HDF5 file is unchanged.
Publisher MD5 is an integrity reference; it is not a signed SHA-256 receipt.

The [publisher README](https://zenkelab.org/datasets/README.md) names release
1.0 but lists 8,332 training and 2,088 test recordings; the resource page lists
8,156 and 2,264. Record the actual file digests and sample counts, and retain
this metadata disagreement when declaring a release. Do not infer an
unpublished revision from the counts. Published train/test partitions also
share speakers: use the manifest's group-overlap report to distinguish the
publisher benchmark from a split that holds out every evaluation speaker.
A correct reader and encoder do not establish classifier accuracy or hardware
performance.

### 2.3 `load_dvs_cifar10`

Loads the **DVS-CIFAR10** dataset:

> Li H., Liu H., Ji X., Li G., Shi L. "CIFAR10-DVS: An Event-Stream
> Dataset for Object Classification." *Front Neurosci* 11:309 (2017).

CIFAR-10 images displayed on a monitor and recorded by a 128×128 DVS
camera. 10 classes.

Returns `(samples, labels)` in the same shape as `load_nmnist`. The
real-data path expects `.npy` files (one per sample) under
`root/{train,test}/<class_id>/`. Each `.npy` must be an array with
columns `[x, y, polarity, timestamp_ms]`. Raw `.aedat` / `.mat`
conversion is left to the caller.

Both the eager loader and the manifest-bound single-recording reader refuse
arrays without four columns, complex/text/object values, malformed or ambiguous
headers, truncated payloads and additional file content. Pickle is never read.
NPY versions 1.0/2.0/3.0, C/Fortran order and either byte order are accepted.
Real integer, Boolean and floating arrays become writable owned `float64`
matrices, preserving the NumPy conversion of their stored values before binning;
synthetic recordings remain `float32`. Conversion cannot recover precision
already lost when the source file was written.

The public `sc_neurocore.accel.dvs_recordings.read_dvs_recording(path,
maximum_bytes=67108864)` reference reader checks shape and a 64 MiB returned
matrix budget before reading the payload. Its header limit is 10,000 bytes;
input bytes and temporary copies consume additional memory. Each converted file
must contain exactly one event array. Geometry, finite values and time ordering
remain the encoder's responsibility. Native Go, Rust, Julia and Mojo readers
share this format contract. The DVS benchmark below measures actual public reader
calls across all five paths; format checks are not publisher-data or
target-hardware acceptance.

The native Go API `loaders.ReadDVSRecording(path, maximumBytes)` returns an
owned row-major `[]float64` with the same four columns. Its standalone command
is built from `services/loaders/dvscli` in the Go module. Arguments are the NPY
path, returned matrix byte budget and optional expected parent PID. The command
requires Linux, arms parent-death termination and exits with status 124 after
30 seconds, including blocked file or output I/O. Supplying the creating
parent's PID also refuses stale startup. The caller must reap the process and
reject incomplete output frames. The 16-byte extended floating representation
is qualified for an x86-64 host.

Python `read_dvs_recording(..., backend="auto")` selects the explicitly declared
`SC_NEUROCORE_DVS_GO_EXE`, `SC_NEUROCORE_DVS_RUST_EXE`,
`SC_NEUROCORE_DVS_JULIA_EXE` or `SC_NEUROCORE_DVS_MOJO_EXE`; without a declaration it uses NumPy. Multiple
declarations refuse automatic selection. `backend="go"`, `backend="rust"` or
`backend="julia"` or `backend="mojo"` requires its own setting, while `backend="numpy"` selects the reference.
An attempted native read never falls back after failure. Eager DVS loading and
manifest-bound lazy samples use the same automatic selection. Isolated Studio
workers receive the setting only from the operator's `event_input.dvs_go_executable`
or `event_input.dvs_rust_executable`, `event_input.dvs_julia_executable` or
`event_input.dvs_mojo_executable`
configuration, validated as an existing absolute executable. Job requests do not
supply executable paths. The parent checks the complete binary result, bounds
its wait and kills/reaps the child on timeout or interruption. Input/native
buffers and pipe copies consume additional memory beyond the returned matrix.

Rust `sc_neurocore_dvs::read_dvs_recording(path, maximum_bytes)` returns an owned
row-major `Vec<f64>` under the same recording contract. Build the command from
the repository root:

```bash
cargo build --offline --locked --release --manifest-path src/sc_neurocore/accel/rust/safety/dvs_native/Cargo.toml
```

It accepts the same
arguments and emits the same little-endian frame as Go. Linux parent death is
SIGKILL; the independent 30-second deadline terminates with SIGALRM. The caller
must reap it and reject partial frames. Extended scalars use the host C
`long double` conversion and require a 16-byte ABI; representation follows that
host. Geometry, timestamp ordering and manifest validation remain caller duties.

Julia `DVSRecordings.read_dvs_recording(path; maximum_bytes=64*1024*1024)` in
`accel/julia/datasets/dvs.jl` returns an independent `Matrix{Float64}` with four
event columns. The decoder uses Julia Base and supports the same NPY versions,
byte orders and C/Fortran input layouts. Its extended conversion interprets the
padded x87 encoding on Linux x86-64 and rounds to float64 through `BigFloat`.
The direct command is:

```bash
julia --startup-file=no --check-bounds=yes --depwarn=error src/sc_neurocore/accel/julia/datasets/dvs_cli.jl PATH BYTE_BUDGET [EXPECTED_PARENT]
```

It emits the same row-major little-endian DVS1 frame in bounded output blocks
and arms Linux parent-death
termination and a 30-second input/output alarm before loading and compiling
the recording reader. Julia
runtime startup is additional time; callers must bound the complete process
lifetime and reap it. Python selects the explicitly declared installed Julia
runtime and supplies the packaged script, `--startup-file=no`,
`--check-bounds=yes`, `--depwarn=error`, `--threads=1`, and `--optimize=0`.
Each read starts a fresh process, so the lower optimisation level reduces
compilation time for individual recordings. Its 30-second
communication deadline includes runtime startup; timeout and interruption kill
and reap the child. No JuliaCall project or package installation is involved.

The Mojo `read_dvs_recording(path, maximum_bytes)` API in
`accel/mojo/kernels/dvs_recordings.mojo` returns an owned row-major
`List[Float64]`. It parses inert NPY metadata and converts stored scalars natively;
Python is not used to decode the recording. Build its standalone command with the
same host C extended-precision conversion used by the Rust reader:

```bash
cc -fPIC -c src/sc_neurocore/accel/rust/safety/dvs_native/src/extended.c -o /tmp/sc-neurocore-dvs-extended.o
mojo build src/sc_neurocore/accel/mojo/kernels/dvs_cli.mojo --Werror --fp-mode contract=off -j 2 -Xlinker /tmp/sc-neurocore-dvs-extended.o -o /tmp/sc-neurocore-dvs-mojo
```

Set `SC_NEUROCORE_DVS_MOJO_EXE` to the compiled command's absolute path, or
use the operator's `event_input.dvs_mojo_executable` setting for isolated Studio
workers. Arguments and `DVS1` output framing match the other native commands.
Linux parent-death termination and a 30-second alarm cover input and output
blocking. The command completes decoding before emitting its frame; native
refusal never selects NumPy. This implementation targets little-endian x86-64
Linux with a 16-byte host C long-double ABI.

### 2.4 Common contracts

All three loaders:

- Raise `FileNotFoundError` with the dataset's download URL embedded
  in the message when `root` does not exist (`_check_root`,
  `loaders.py:73`).
- Raise `FileNotFoundError` when `root` exists but the train/test
  subdirectory is missing.
- Accept `synthetic=True` to bypass disk reads entirely; the
  synthetic path uses `_synthetic_event_dataset` (event-based
  loaders) or `_synthetic_shd` (binned-raster loader). Both pin
  their RNG to `seed` for reproducibility.

The synthetic generators draw class-conditional rate templates from
`U(0, 0.3)` (event loaders) or `U(0, 0.1)` (SHD), then expand them
through `poisson_encode` to per-sample spike trains. Polarities for
event loaders are `randint(0, 2)`.

### 2.5 Manifests of the files on disk

`build_manifest(name, root, version=...)` records one dataset directory in
the layout its loader reads: every file with its size and SHA-256, and every
sample with its published split, label and group. The dataset description
it carries is the publisher's: citation and DOI, where the files are
distributed, the data licence, the sensor geometry and the unit of time the
files store.

| Dataset | Licence | Sensor | File times | Group |
|---------|---------|--------|------------|-------|
| `nmnist` | CC-BY-SA-4.0 | DVS 34 × 34, 2 polarities | microseconds | recording file |
| `shd` | CC-BY-4.0 | cochlea, 700 channels | seconds | speaker |
| `dvs_cifar10` | CC-BY-4.0 | DVS 128 × 128, 2 polarities | ms, in user-converted `.npy` | recording file |

The group is the unit that must stay on one side of a split. SHD records a
speaker for every sample; N-MNIST and CIFAR10-DVS name no identity finer than
the recording, so each file is its own group. CIFAR10-DVS publishes no
train/test split: the `train`/`test` folders the loader reads are the user's.

The version is stated by the user, because the files do not carry it.
Nothing is downloaded. `verify_manifest(manifest, root)` lists files that are
missing, changed in size or bytes, or present in the layout but not in the
manifest; `ok` is true only when there are none. `manifest.digest` identifies
the exact manifest and can be recorded with a result.
`manifest_from_dict` reads the JSON form back and refuses another schema, an
unknown field, or a dataset description that differs from the one this
version ships.

### 2.6 Group splits

`group_split(manifest, fractions={"train": 0.8, "validation": 0.2},
source_split="train", seed=0)` divides one published split by whole groups.
Groups are taken in an order fixed by the seed, and each goes to the part
furthest below its requested share of samples, so the shares are met as
closely as whole groups allow. Every part receives at least one group; a
request for more parts than there are groups is refused. The other published
splits are untouched.

The plan records the manifest digest it was drawn from.
`leaked_groups(manifest, plan)` returns the groups with samples in more than
one part — empty for a plan `group_split` made, and the check to run on a
plan read back with `split_plan_from_dict`. `group_overlap(manifest)` reports
groups the publisher's own splits share, which matters before comparing a
score with published ones. The SHD release states that two of its twelve
speakers appear only in the test set; which training speakers the test set
also holds is what `group_overlap` reports for the files on disk.

---

## 3. Encoders

### 3.1 `poisson_encode` (actually Bernoulli)

```python
def poisson_encode(
    rates: npt.ArrayLike,
    T: int,
    dt_ms: float = 1.0,
    seed: int | None = None,
) -> np.ndarray:  # shape (T, N), bool
```

Returns `(T, N)` boolean spike train: each cell is
`rng.random() < min(rate * dt_ms, 1)`. The function name says
"Poisson" but the per-step sample is **Bernoulli**, not a true
Poisson draw. For low `rate * dt_ms` (< 0.1) the Bernoulli /
Poisson distinction is < 5 % — the two distributions agree to
first order. For high `rate * dt_ms` (> 0.5) Bernoulli under-counts
because it cannot emit more than one spike per timestep; a true
Poisson would.

Same wording issue as
[`PoissonInput` in `network/stimulus.py`](network.md#7-stimulus-sources).
Either rename to `bernoulli_encode` or replace the `< scaled` line
with `rng.poisson(scaled, size)` and accept fractional spike counts.
Tracked as task #26.

### 3.2 `latency_encode` (first-spike-time, FIXED by task #27)

```python
def latency_encode(
    values: npt.ArrayLike,
    T: int,
    tau: float = 5.0,
    strict: bool = True,
) -> np.ndarray:  # shape (T, N), bool
```

Each value `v ∈ [0, 1]` produces exactly one spike at timestep
`int(tau * (1 - v))`, clamped to `[0, T-1]`. Higher value → earlier
spike.

**Input range guard (`strict=True` default):** the function now
raises `ValueError` when any element of `values` is outside
`[0, 1]`. The error message reports the offending min/max and
suggests `strict=False` for the legacy silent-clip behaviour.
This closes the contract gap that the original docstring claimed
but did not enforce.

`strict=False` keeps the v3.14.0 behaviour: `values=1.5` clips to
spike-time 0, `values=-0.5` clips toward T-1.

`tau = 5.0` (default) means the latest possible spike (for v=0) is
at timestep 5. For larger `T`, most timesteps are silent.

### 3.3 Declared encoders

How events or values become the tensor a network sees changes every result
downstream. `EventBinning`, `PoissonRates` and `FirstSpikeLatency` are frozen
values whose `declaration()` states everything they do, and
`encoder_from_declaration` rebuilds the identical encoder from it; `digest`
identifies the declaration.

- `EventBinning(dt_ms, n_steps, width, height, polarity="separate")` puts an
  event at `t` ms in step `floor(t / dt_ms)` and drops events at or after
  `n_steps * dt_ms`. With `"separate"` ON and OFF events have their own
  channels (OFF first); with `"merge"` they share one. Events outside the
  sensor, with a polarity other than 0 or 1, or at a negative or non-finite
  time are refused, not clipped.
- `PoissonRates(n_steps, dt_ms, seed)` wraps `poisson_encode` with its seed.
- `FirstSpikeLatency(n_steps, tau)` wraps `latency_encode` with `strict=True`.

A declaration the running version would not reproduce exactly — an unknown
encoder, another schema, or a changed rule such as `late_events` — is refused
rather than rebuilt approximately.

---

## 4. Performance — measured (this workstation)

Hardware: Intel i5-11600K, 32 GB DDR4, Python 3.12.3, NumPy 2.2.6.

### 4.1 Encoder throughput (mean of 20 calls)

| Encoder | N | T | Per-call wall | Spike-cells/s |
|---------|---:|---:|--------------:|--------------:|
| `poisson_encode` | 100 | 300 | 0.37 ms | 81.1 M |
| `poisson_encode` | 1 000 | 300 | 3.33 ms | 90.0 M |
| `poisson_encode` | 10 000 | 300 | 37.38 ms | 80.3 M |
| `latency_encode` | 100 | 300 | 0.06 ms | — |
| `latency_encode` | 1 000 | 300 | 0.05 ms | — |
| `latency_encode` | 10 000 | 300 | 0.63 ms | — |

`poisson_encode` is dominated by the `rng.random((T, N))` call
(uniform draw of `T*N` floats). Throughput is ~80 M spike-cells/s
across all sizes, which matches NumPy's PRNG cost (~10 ns/element).

`latency_encode` is much faster because it draws **no** random
numbers — just one fancy-indexed write per call. The
`(T=300, N=10000)` call still runs in under 1 ms.

### 4.2 Synthetic loader cost

Loading N-MNIST in synthetic mode at `T = 300`, single-threaded:

| `n_samples` | Wall | Total events generated |
|------------:|-----:|-----------------------:|
| 10 | 170.7 ms | 515 780 |
| 100 | 1 739.8 ms | 5 168 651 |
| 500 | 7 566.2 ms | 25 894 833 |

Linear in `n_samples`: ~17 ms per sample, ~50 k events per sample.
The cost is split between `poisson_encode` and the per-event
`np.column_stack` + dtype cast inside `_synthetic_event_dataset`.

### 4.3 Native recording path and NumPy encoders

N-MNIST recording decoding has Rust, Mojo, Julia and Go implementations as
specified above. Indexed SHD reads have Rust and Go implementations using
separate native processes. Representative SHD timing comparisons have not yet
been recorded; process startup and file I/O belong in that measurement. The
historical encoder and synthetic tables above do not qualify SHD throughput.
Event encoders and synthetic generation continue to use the
NumPy implementations. Decoder-call measurements exclude file I/O and cannot
be used to infer full loader, encoder or training performance.

---

### 4.4 DVS public reader calls

`benchmarks/bench_dvs_recordings.py` requires one existing converted NPY recording
and all four explicitly configured native executables. It selects each backend
explicitly; regular automatic reading still requires one native declaration.
It refuses an unavailable backend or any difference in returned float64 storage
bits. Example after setting
`SC_NEUROCORE_DVS_{GO,RUST,JULIA,MOJO}_EXE` separately to the actual commands:

```bash
python benchmarks/bench_dvs_recordings.py /operator/recording.npy --corpus-kind operator-converted --repetitions 25 --warmup 3 --output dvs-reader-measurement.json
```

The timed region includes file I/O, output allocation, process startup and
transport. Every Julia call starts a new runtime and includes compilation;
warmup warms host caches. Output retains individual samples, affinity, load,
source and native artefact SHA-256 values, recording digest and declared
provenance. Exact output comparison occurs outside each timed region. These
numbers measure reader calls and establish neither training speed nor physical
target latency or energy. A generated-format fixture must use that provenance
label and cannot qualify publisher acceptance.

---

## 5. Pipeline wiring

| Surface | How it's wired | Verifier |
|---------|---------------|----------|
| `from sc_neurocore.datasets import load_nmnist, ...` | `__init__.py:8-9` re-export | `tests/test_datasets*.py` |
| Synthetic fallback path | each loader checks `synthetic` first | `TestSyntheticLoaders` |
| Real-data path | `_check_root` raises with download URL | `TestNMNISTRealLoader::test_load_nmnist_real_path`, etc. |
| `_synthetic_event_dataset` calls `poisson_encode` | `loaders.py:56` | covered transitively |
| H5 path imports `h5py` lazily | inside `load_shd` body | works without h5py if `synthetic=True` |

No orphan helpers; `_parse_nmnist_bin` and `_check_root` are private
but reachable from public loaders.

---

## 6. Audit (7-point checklist)

| # | Dimension | Status | Detail |
|---|-----------|--------|--------|
| 1 | Pipeline wiring | ✅ PASS | All 18 symbols wired; loaders → encoders → synthetic fallbacks; manifests → group splits; `sc-neurocore dataset` |
| 2 | Multi-angle tests | ✅ PASS | 23 tests across 6 classes (TestCheckRoot, TestSyntheticLoaders, TestEncoding, TestNMNISTRealLoader, TestSHDRealLoader, TestDVSCIFAR10RealLoader); covers shape, reproducibility, file-not-found, real-data parse, encoder rate correlation |
| 3 | Native recording decoding | N-MNIST and indexed SHD | N-MNIST: Rust/Mojo/Julia/Go; SHD: Rust/Go; encoders and synthetic paths remain NumPy |
| 4 | Benchmarks | Historical encoder/synthetic baseline | §4.1 + §4.2 do not measure the indexed SHD process path |
| 5 | Performance docs | Partial | SHD representative timing comparisons remain unmeasured |
| 6 | Documentation page | ✅ PASS | This page |
| 7 | Rules followed | ⚠️ WARN | SPDX header on every file ✅. **`poisson_encode` is misnamed** — it is Bernoulli, not Poisson (§3.1). **`latency_encode` has an unenforced `[0, 1]` input contract** (§3.2). British English consistent. |

The encoder caveats below apply independently of native recording parity.
The historical tables do not establish complete loader, SHD process, encoder
or training performance.

---

## 7. Known issues

### 7.1 `poisson_encode` is Bernoulli (task #26)

For low rates this is fine; for high rates it under-counts. Either
rename to `bernoulli_encode` (preferred — the function does not
implement what the name claims) or replace the body with an actual
Poisson draw and accept fractional spike counts (wider behaviour
change).

### 7.2 `latency_encode` silently clips out-of-range input (FIXED by task #27)

The function now raises `ValueError` by default when any value is
outside `[0, 1]`. Pass `strict=False` to keep the legacy silent-clip
behaviour. Regression tests:
`tests/test_datasets_latency_encode_strict.py::TestLatencyEncodeStrict`
(above-1 raises, negative raises, strict=False keeps clip, boundary
values 0.0 / 1.0 accepted, interior values correctly ordered).

### 7.3 N-MNIST `_NMNIST_RES` constant is unused on the real path

`loaders.py` declares `_NMNIST_RES = 34` but the real-data parser
(`_parse_nmnist_bin`) decodes coordinates from whole address bytes
(0–255) without referring to the constant, which is used only on the
synthetic path. A corrupt file can therefore yield addresses beyond the
sensor; `EventBinning` refuses such events rather than placing them.

### 7.4 `load_dvs_cifar10` real path requires `.npy` not raw

The docstring says "DVS-CIFAR10 event-camera dataset" but the loader
expects pre-converted `.npy` files, not the raw `.aedat`/`.mat`
released by Li et al. 2017. The error message at line 329-332 makes
this clear, but the docstring at line 271-300 does not. Either
add a one-line "Note: requires `.npy`-converted input" to the
docstring, or ship a `convert_dvs_cifar10_to_npy` utility.

### 7.5 Synthetic SHD differs from real SHD distributionally

`_synthetic_shd` draws class templates from `U(0, 0.1)` independently
per channel, then Poisson-encodes them. Real SHD has rich temporal
structure (cochlear filter banks, formants). The synthetic data
produces correct shapes and labels for unit testing but **trains a
classifier to chance** if used for actual learning. Document this
constraint in the loader docstring.

---

## 8. Tests

```bash
PYTHONPATH=src python3 -m pytest tests/test_datasets*.py -q
# 23 passed in 10.04s (verified 2026-04-17)
```

Coverage breakdown:

- **TestCheckRoot** (2): `_check_root` returns Path on existing dir,
  raises `FileNotFoundError` with URL on missing dir.
- **TestSyntheticLoaders** (7): synthetic-shape correctness for all 3
  loaders, missing-root paths raise even with bad inputs,
  reproducibility across two same-seed calls.
- **TestEncoding** (6): `poisson_encode` shape + rate correlation +
  zero/ones edge cases; `latency_encode` shape + monotonic
  earlier-fire-for-higher-value.
- **TestNMNISTRealLoader** (3): `_parse_nmnist_bin` decodes a
  hand-crafted 5-byte event correctly; `load_nmnist` real path with
  a synthesised directory tree; missing-split raises.
- **TestSHDRealLoader** (2): real-path with synthesised H5 file;
  missing-h5 raises.
- **TestDVSCIFAR10RealLoader** (3): real-path with synthesised npy
  tree; missing-split raises; empty-dir raises.

Not covered:

- **High-rate Poisson distinction** — no test asserts that
  `poisson_encode(rates=1.5, T=10)` saturates at 1 spike/step (the
  Bernoulli ceiling). A test would document the §3.1 issue.
- **Latency input range** — no test asserts behaviour for `value > 1`
  or `value < 0`.
- **Published files** — the SHD tests write real HDF5 files in the
  release layout with `h5py`, and the N-MNIST tests pack real 40-bit
  records, but the published archives themselves are not downloaded in
  CI.

Manifests, splits, declared encoders and the `dataset` command are held by
`tests/test_datasets_manifest.py`, `tests/test_datasets_splits.py`,
`tests/test_datasets_encoders.py` and `tests/test_cli_dataset.py`, on files
written in the published formats by `tests/event_dataset_support.py`.

---

## 9. References

Datasets (cited by source):

- Orchard G. *et al.* "Converting Static Image Datasets to Spiking
  Neuromorphic Datasets Using Saccades." *Front Neurosci* 9:437
  (2015). N-MNIST.
- Cramer B., Stradmann Y., Schemmel J., Zenke F. "The Heidelberg
  Spiking Data Sets for the Systematic Evaluation of Spiking Neural
  Networks." *IEEE TNNLS* 33(7):2744-2757 (2022). SHD.
- Li H. *et al.* "CIFAR10-DVS: An Event-Stream Dataset for Object
  Classification." *Front Neurosci* 11:309 (2017). DVS-CIFAR10.

Data licences, as the publishers state them: N-MNIST under CC BY-SA 4.0
(garrickorchard.com/datasets/n-mnist), SHD under CC BY 4.0
(zenkelab.org), CIFAR10-DVS under CC BY 4.0 (figshare 4724671, version 2).

Encoders (background):

- Gerstner W., Kistler W. M. *Spiking Neuron Models: Single Neurons,
  Populations, Plasticity*. Cambridge UP (2002). Chapters on rate
  vs latency coding.
- Thorpe S., Fize D., Marlot C. "Speed of processing in the human
  visual system." *Nature* 381:520-522 (1996). The original
  motivation for first-spike-time / latency coding.

Internal:

- Network simulation engine (Poisson stimulus): [`api/network.md`](network.md)
- Monitors & stimulus: [`api/monitor.md`](monitor.md)

---

## 10. Auto-rendered API

::: sc_neurocore.datasets
    options:
      show_root_heading: true
      show_source: true
      members:
        - load_nmnist
        - load_shd
        - load_dvs_cifar10
        - poisson_encode
        - latency_encode
        - EventBinning
        - PoissonRates
        - FirstSpikeLatency
        - encoder_from_declaration
        - EventDatasetManifest
        - build_manifest
        - verify_manifest
        - manifest_from_dict
        - SplitPlan
        - group_split
        - group_overlap
        - leaked_groups
        - split_plan_from_dict
