# Mojo SIMD Kernels

Optional Mojo acceleration layer for stochastic-computing hot paths.
A pure-Mojo kernel bundle (``kernels.mojo``) provides
vector-lane SC primitives; a Python façade
(:class:`MojoKernelRunner`) launches the build and whole-suite benchmark
through the pixi-managed Mojo toolchain as a subprocess. Scalar helper
methods are explicit Python fallbacks today, not hidden Mojo IPC calls.

```python
from sc_neurocore.accel.mojo import MojoKernelRunner, _HAS_MOJO

if _HAS_MOJO:
    runner = MojoKernelRunner()
    ok = runner.build()                          # pixi run mojo build
    pop = runner.popcount([0xFF00, 0x0FF0])      # maintained Python fallback
```

The ``sc_neurocore.accel.mojo`` import never raises. ``_HAS_MOJO`` is
``False`` when the optional runner cannot be imported, and
``_mojo_import_reason`` records the captured failure. The
``MojoKernelRunner`` symbol remains importable in that state, but
constructing it raises a ``RuntimeError`` with the same reason instead of
silently reusing a stale runner binding. Downstream code gates on
``_HAS_MOJO`` before constructing the runner.

---

## 1. Mathematical formalism

### 1.1 Stochastic-computing bit operations (packed `UInt32`)

SC primitives operate on Bernoulli bitstreams stored packed into
``UInt32`` words. Let $a, b \in \{0, 1\}^{32}$ be length-32 bitstreams
of independent streams and $w_a, w_b \in \text{UInt32}$ their packed
representations. The kernel correspondences are:

| Operation       | Gate             | Packed-word identity               |
| --------------- | ---------------- | ---------------------------------- |
| ``sc_and``      | $a \wedge b$     | `w_a & w_b`                        |
| ``sc_or``       | $a \vee b$       | `w_a | w_b`                        |
| ``sc_xor``      | $a \oplus b$     | `w_a ^ w_b`                        |
| ``sc_not``      | $\neg a$         | `~w_a`                             |
| ``sc_sub``      | $a \wedge \neg b$| `w_a & ~w_b`                       |
| ``sc_mux(a,b,s)``| `s ? a : b`    | `(w_a & w_s) | (w_b & ~w_s)`       |

For independent streams with probabilities $p_a, p_b$ these map to
the standard SC identities:

$$
\begin{aligned}
\mathrm{AND:} &\qquad \mathbb{E}[a \wedge b] = p_a p_b \\
\mathrm{OR:} &\qquad \mathbb{E}[a \vee b] = p_a + p_b - p_a p_b \\
\mathrm{XOR:} &\qquad \mathbb{E}[a \oplus b] = p_a + p_b - 2 p_a p_b \\
\mathrm{MUX(s=\frac{1}{2}):} &\qquad \mathbb{E}[\text{out}] = \frac{p_a + p_b}{2} \\
\mathrm{NOT:} &\qquad \mathbb{E}[\neg a] = 1 - p_a.
\end{aligned}
$$

The "packed" variants (``and_packed``, ``or_packed``, ``xor_packed``,
``mux_packed``) simply iterate across a ``List[UInt32]`` with Mojo's
SIMD lanes.

### 1.2 Popcount — Hamming-weight estimator for SC density

Given packed bits $w \in \text{UInt32}$, ``popcount_u32`` returns the
Hamming weight $\|w\|_1$. For a length-$N$ bitstream the density
estimator $\hat p = \|b\|_1 / N$ is the maximum-likelihood estimate of
the underlying Bernoulli parameter $p$, with variance $p(1-p)/N \le
1/(4N)$ (Cramér-Rao bound for Bernoulli).

Popcount uses folded addition on each 32-bit word.

### 1.3 Stochastic cross-correlation numerator

For equal-length packed inputs let N be 32 times the number of words,
A and B the respective set-bit counts, and C the set-bit count of their
bitwise AND. `scc_numerator(a, b)` returns **N × C − A × B**.
It counts every bit, including padding. The result is signed and unnormalised.

### 1.4 Vector MAC

``vec_mac(weights, inputs, n_neurons, n_words)`` computes

$$
y_j = \sum_{i=1}^{n_\text{inputs}}
W_{j,i} \cdot \|b_i\|_1, \qquad j \in [0, n_\text{neurons}),
$$

where $b_i \in \text{List[UInt32]}$ is the packed input bitstream and
$W_{j,i} \in \mathbb{N}$ is the integer weight. The inner sum uses
``popcount_slice`` + multiplication; Mojo lanes parallelise across
outputs $j$.

### 1.5 Mask-based plasticity

`stdp_update` sets bits selected by the coincidence and potentiation
masks. It clears bits selected by the pre-only and depression masks.
`eligibility_trace_update` shifts and masks the trace before adding spikes
with OR. `reward_modulated_stdp` sets eligible bits selected by the reward
mask. These operations act on packed bits.

The separate `kernels/bcm.mojo` module defines `BCMSynapse`. A step updates
the Float64 weight using the current threshold, clips it to the configured
bounds and advances the threshold towards the squared postsynaptic rate.
Reset restores the initial threshold and retains the learned weight.

### 1.6 HDC bind

``hdc_bind(a, b)`` is a vector-wide XOR matching the binding operator
of classical hyperdimensional computing (Plate 1995, Kanerva 2009):

$$
\mathrm{bind}(a, b)_i = a_i \oplus b_i.
$$

For the packed representation this is just element-wise XOR over the
``List[UInt32]``.

---

## 2. Theoretical context

**Why Mojo, specifically.** Mojo (Modular 2023) is a Python-compatible
systems language with native SIMD types (`SIMD[DType, Width]`),
MLIR-based codegen, and a strict ownership model. For SC workloads
the `SIMD[UInt32, 8]` vector type maps directly onto AVX-2 ymm
registers — one lane per 32-bit word, so a 256-bit vector processes
256 SC bits per instruction. The Rust `autonomous_learning` engine
gets the same throughput via `std::simd`, but Mojo's syntax stays
inside Python's type system, so closing the performance gap without
leaving the Python dev loop is possible.

**Execution paths.** `MojoKernelRunner` runs the bundle through pixi.
Its scalar helpers use the Python edge routines. Separate backends such as
`mixed_dense` load native shared libraries through `ctypes.CDLL`.
The timing harness compares the bundle with Python. Section 8d describes
the independent checks against NumPy.

---

## 3. Pipeline position

Mojo acceleration is a *peer* of the Rust engine — both sit below the
Python simulation layer and accelerate the same class of hot paths.
Users pick one via configuration; defaults remain Rust.

```text
 Python SC network (src/sc_neurocore/)
        │
        ▼
 ┌────────────────────────────────────────────┐
 │        Accelerator dispatch                │
 │     ┌──────────┬───────────┬─────────┐     │
 │     ▼          ▼           ▼         ▼     │
 │  NumPy      Rust (FFI)   Mojo     Julia    │
 │            libsc_neur… (subproc)  (subproc)│
 │  default   default       opt-in   opt-in   │
 └────────────────────────────────────────────┘
        │          │          │        │
        ▼          ▼          ▼        ▼
 (pure py)  x86 SIMD  AVX/Mojo      DiffEq.jl
                      lanes         ODEs
```

**Inputs** — Python lists of ``int`` or NumPy arrays. The façade
converts to the Mojo-friendly format (typically ``List[UInt32]``).

**Outputs** — Python ``int`` / ``list[int]``. The subprocess writes
benchmark timings to stdout in regex-parseable millisecond lines, which
the façade extracts as ``dict[str, float]``. Scalar helper outputs come
from the Python fallback path and do not launch Mojo.

**Dispatch policy** — Mojo is **opt-in** via explicit instantiation
of :class:`MojoKernelRunner`. No SC-NeuroCore core component silently
routes through Mojo today (as of 2026-04-20); the kernel bundle is
available to users who want to benchmark or experiment with
Mojo-level SC primitives.

---

## 4. Features

| Feature                                            | Detail                                                                  |
| -------------------------------------------------- | ----------------------------------------------------------------------- |
| SC bit primitives (and/or/xor/not/sub/mux)         | Scalar on `UInt32`; packed `List[UInt32]` for and/or/xor/mux            |
| Packing utilities (pack_bits / unpack_bits)        | One bit per `UInt32` ↔ 32 bits per `UInt32`, lowest bit first           |
| Popcount (`popcount_u32`, `popcount_slice`)        | Folded-add over `UInt32`; one `popcnt` on x86-64-v3 with Mojo 1.0.0     |
| SC metric (`scc_numerator`)                        | Unnormalised SC cross-correlation                                       |
| Vector MAC (`vec_mac`)                             | Matrix × packed-bitstream input; returns integer accumulators            |
| STDP / R-STDP / eligibility trace kernels          | Packed bit masks for coincidence, depression and reward                                |
| HDC primitive (`hdc_bind`)                         | Packed XOR binding                                                      |
| Toolchain manifest (``pixi.toml`` + ``pixi.lock``) | Reproducible Mojo install via pixi                                      |
| Graceful degradation (`_HAS_MOJO`)                 | Import never raises when Mojo/pixi missing                              |
| Benchmark harness (``bench_mojo_vs_rust.py``)      | Mojo and pure Python timing                         |
| Build helper (`build()`)                           | Thin `pixi run mojo build kernels.mojo` wrapper                         |
| Helper capability flags                            | `MOJO_HELPER_BACKEND="python-fallback"` and `MOJO_HELPER_IPC_AVAILABLE=False` |

---

## 5. Usage example with output

```python
from sc_neurocore.accel.mojo import MojoKernelRunner, _HAS_MOJO

assert _HAS_MOJO, "install Mojo + pixi"

r = MojoKernelRunner()
print(f"kernel dir : {r._mojo_dir}")
print(f"pixi bin   : {r._pixi_bin}")

# Popcount a small batch. The maintained scalar helper uses the Python
# fallback and does not attempt direct Mojo IPC.
bits = [0xFF00, 0x0FF0, 0xCAFEBABE]
v = r.popcount(bits)
print(f"popcount({bits}) = {v}")   # 8 + 8 + 22 = 38
```

Verified output on the reference host (Linux x86-64, Mojo from pixi,
2026-04-20):

```text
kernel dir : /<repo>/src/sc_neurocore/accel/mojo
pixi bin   : <your-home>/.pixi/bin/pixi
popcount([65280, 4080, 3405691582]) = 38
```

The popcount number matches the expected $\mathrm{popcount}(0xFF00) +
\mathrm{popcount}(0x0FF0) + \mathrm{popcount}(0xCAFEBABE) = 8 + 8 + 22
= 38$. This helper is intentionally kept bit-exact with the Python fallback
while direct Mojo IPC is unavailable for scalar helper calls.

---

## 6. Technical reference

### 6.1 `MojoKernelRunner`

```python
MOJO_HELPER_BACKEND = "python-fallback"
MOJO_HELPER_IPC_AVAILABLE = False

@dataclass
class MojoKernelRunner:
    _mojo_dir: Path = field(...)
    _pixi_bin: str = field(default_factory=lambda: os.path.expanduser("~/.pixi/bin/pixi"))

    def __post_init__(self): ...
    def build(self) -> bool: ...
    def run_benchmark(self, timeout_sec: int = 60) -> dict[str, float]: ...
    def popcount(self, data: list[int]) -> int: ...
    def lfsr_encode(self, seed: int, threshold: int, bits: int) -> list[int]: ...
```

| Method                                              | Semantic                                                                                       |
| --------------------------------------------------- | ---------------------------------------------------------------------------------------------- |
| `__post_init__`                                     | Locates `kernels.mojo` (source-tree first, then installed package). Raises on neither present. |
| `build() -> bool`                                   | Builds to a temporary path and removes the executable on exit. Returns `False` on launch or build failure. |
| `run_benchmark(timeout_sec=60) -> dict[str, float]` | Runs the full kernel benchmark once and parses stdout. Returns `{}` on failure, timeout, or missing toolchain. |
| `popcount(data) -> int`                             | Returns the total Hamming weight through the maintained Python fallback; no Mojo IPC is attempted. |
| `lfsr_encode(seed, threshold, bits) -> list[int]`   | Generates an LFSR-encoded 16-bit stream through the maintained Python fallback; no Mojo IPC is attempted. |

Construction fails closed when ``kernels.mojo`` is unavailable. Build and
benchmark calls degrade to ``False`` / ``{}`` when Mojo or pixi cannot run, and
callers still gate default runtime dispatch on ``_HAS_MOJO``.

### 6.2 Kernel inventory (`kernels.mojo`)

Selected entry points operate on individual words and packed lists.
Line numbers refer to `kernels.mojo`.

```text
popcount_u32             (L19)   scalar
popcount_slice           (L27)   reduction
sc_and, sc_or, sc_xor    (L33–)  scalar
sc_mux, sc_sub, sc_not   (L42–)  scalar
and_packed               (L52)   elementwise
or_packed                (L58)   elementwise
xor_packed               (L64)   elementwise
mux_packed               (L70)   elementwise
scc_numerator            (L80)   SC metric
pack_bits                (L125)  conversion
unpack_bits              (L135)  conversion
vec_mac                  (L180)  matrix × packed bits
stdp_update              (L219)  mask-based STDP
eligibility_trace_update (L243)  trace decay
reward_modulated_stdp    (L255)  R-STDP full rule
hdc_bind                 (L271)  HDC XOR bind
```

Helper structs + SIMD-laned loops interleave between these entry
points.

### 6.3 Toolchain expectations

- **pixi** at ``~/.pixi/bin/pixi`` (override via ``_pixi_bin``).
- **Mojo 1.0.0** — pinned for the maintained C-ABI kernels; earlier versions
  reject the current ``def``-based source surface and newer unpinned versions
  may introduce compiler migration drift. The kernels retain the legacy
  ``UnsafePointer`` FFI pattern internally. Install via the pixi env
  manifest ``src/sc_neurocore/accel/mojo/pixi.toml`` + lock file.

### 6.4 Error modes

| Condition                              | Behaviour                                                         |
| -------------------------------------- | ----------------------------------------------------------------- |
| `kernels.mojo` missing entirely        | `__init__` raises `FileNotFoundError` with install instructions   |
| `pixi` not on `PATH` during build      | `build()` returns `False` and prints the failure                  |
| Mojo compilation fails                 | `build()` returns `False` and prints the failure                  |
| Benchmark subprocess timeout           | `run_benchmark()` returns `{}` after printing the timeout         |
| Benchmark subprocess launch failure    | `run_benchmark()` returns `{}` after printing the missing-toolchain path |
| Scalar helper capability check         | `MOJO_HELPER_IPC_AVAILABLE` is `False`; helpers use `MOJO_HELPER_BACKEND` |
| `_HAS_MOJO == False` at import time    | Call sites should skip; `from sc_neurocore.accel.mojo import ...` stays safe |

---

## 7. Performance benchmarks

One run on 2026-12-23 used Linux x86-64, an Intel i5-11600K, CPython
3.12.16 and Mojo 1.0.0 targeting x86-64-v3. These are elapsed nanoseconds
per inner call under shared host load. The timing excludes compiler startup.
The loops run different iteration counts and some discard their results,
so optimiser behaviour can affect the measurements. Use the table for
reproduction, not as a throughput guarantee.

| Workload | Mojo (ns) | Python (ns) |
| --- | ---: | ---: |
| `attention_256w` | 585.9 | — |
| `dna_hamming_256w` | 2010.7 | — |
| `dvs_pack_4k` | 7760.0 | — |
| `hdc_similarity_256w` | 1814.4 | — |
| `histogram_1024w` | 1506.2 | — |
| `lfsr_encode_1024bit` | 3756.5 | 533996.3 |
| `lif_batch_64` | 443.0 | — |
| `popcount_1024w` | 3130.8 | 531763.7 |
| `ring_topo_64` | 24079.3 | — |
| `scc_numerator_256w` | 1325.1 | 451204.7 |
| `sobol_1024bit` | 2325.7 | — |
| `spike_bin_10k` | 35089.9 | — |
| `stdp_update_1024w` | 5696.0 | — |

The HDC timing measures similarity. The numerical check exercises binding.
The Python helpers `popcount` and `lfsr_encode` do not invoke Mojo.

```bash
PYTHONPATH=src python benchmarks/bench_mojo_vs_rust.py
cd src/sc_neurocore/accel/mojo
pixi run mojo run --target-cpu x86-64-v3 kernels.mojo
```

---

## 8. Citations

1. **Alaghi, A. & Hayes, J. P.** (2013). *Survey of stochastic
   computing.* ACM Transactions on Embedded Computing Systems 12(2s):
   92. — SC arithmetic identities (§1.1), correlation coefficient
   definition (§1.3).
2. **Kanerva, P.** (2009). *Hyperdimensional computing: an
   introduction to computing in distributed representation with
   high-dimensional random vectors.* Cognitive Computation 1(2):
   139–159. — Hyperdimensional binding (§1.6).
3. **Izhikevich, E. M.** (2007). *Solving the distal reward problem
   through linkage of STDP and dopamine signaling.* Cerebral Cortex
   17(10): 2443–2452. — Reward-modulated STDP variant used by
   ``reward_modulated_stdp``.
4. **Plate, T. A.** (1995). *Holographic reduced representations.*
   IEEE Transactions on Neural Networks 6(3): 623–641. — Foundational
   paper for the HDC bind operator.
5. **Modular, Inc.** (2023). *Mojo Language Reference.* — Language
   manual, SIMD typing, subprocess-stable ABI policy. URL:
   <https://docs.modular.com/mojo/manual>.

---

## 8b. Full kernel-group inventory

Stars identify the benchmark groups. The separate BCM implementation
lives in `kernels/bcm.mojo` and is exercised by the native test in §8d.

| §    | Group                             | Representative function            |
| ---- | --------------------------------- | ---------------------------------- |
| ★§1  | Popcount (1024 word slice)       | ``popcount_slice``                 |
| ★§2  | SCC numerator                     | ``scc_numerator``                  |
| ★§3  | LFSR-16 encoder                   | ``Lfsr16.encode_into``             |
| §4   | SC binary ops (scalar)           | ``sc_and``, ``sc_or``, ``sc_xor``  |
| §5   | SC binary ops (packed)            | ``and_packed``, ``or_packed``      |
| §6   | Pack / unpack bits                | ``pack_bits``, ``unpack_bits``     |
| ★§7  | Mask-based STDP                    | ``stdp_update``                    |
| ★§8  | HDC similarity                    | ``hdc_similarity``                       |
| §9   | Evo fitness scorer                | ``evo_fitness_score``              |
| §10  | Vector MAC                        | ``vec_mac``                        |
| §11  | Eligibility trace update          | ``eligibility_trace_update``       |
| §12  | Reward-modulated STDP             | ``reward_modulated_stdp``          |
| §13  | Learning-rate masks               | ``meta_plasticity_update``                     |
| ★§14 | Attention scores                  | ``attention_score``                |
| §15  | Softmax (SIMD-laned)              | ``softmax_simd``                   |
| §16  | Layer norm                        | ``layernorm``                      |
| §17  | Dropout (stochastic mask)         | ``dropout_packed``                 |
| ★§18 | Histogram (fixed-bin)             | ``histogram_fixed``                |
| ★§19 | LIF batched step                  | ``lif_batch_step``                 |
| §20  | Sparsity mask                     | ``sparsity_mask``                  |
| §21  | Quantile (percentile)             | ``quantile_packed``                |
| §22  | KNN search (L2)                   | ``knn_l2_packed``                  |
| ★§23 | Sobol quasi-random                | ``Sobol32.generate``               |
| §24  | Halton quasi-random               | ``Halton32.generate``              |
| §25  | Xorshift64 RNG                    | ``Xorshift64.next``                |
| §26  | Hamming ECC                       | ``hamming_ecc_encode``             |
| §27  | Reed-Solomon (GF(256))            | ``rs_encode_gf256``                |
| §28  | CRC-32                            | ``crc32_packed``                   |
| §29  | LZSS (streaming)                  | ``lzss_compress_stream``           |
| §30  | Bit-interleave (Morton)           | ``morton_encode_2d``               |
| ★§31 | Spike bin (time → bin index)      | ``spike_bin``                      |
| §32  | Spike raster → rate               | ``spike_rate_from_raster``         |
| ★§33 | DVS frame pack                    | ``dvs_pack_frame``                 |
| §34  | DVS polarity map                  | ``dvs_polarity_map``               |
| ★§35 | Ring topology iteration           | ``ring_topo_step``                 |
| §36  | Grid-4 topology                   | ``grid4_step``                     |
| ★§37 | DNA Hamming distance              | ``dna_hamming``                    |
| §38  | DNA Levenshtein                   | ``dna_levenshtein``                |
| §39  | DNA encoding (2-bit)              | ``dna_2bit_encode``                |
| §40  | FFT (radix-2)                     | ``fft_radix2``                     |
| §41  | Wavelet (Haar)                    | ``wavelet_haar``                   |
| §42  | Median filter                     | ``median_filter``                  |
| §43  | Outlier rejection                 | ``outlier_reject``                 |
| §44  | Z-score normalisation             | ``zscore_normalise``               |
| §45  | Exponential moving average        | ``exponential_moving_average``     |

The sections are deliberately laid out as flat Mojo functions — no
traits / inheritance / classes — so the Mojo compiler has maximum
freedom to vectorise. This matches the Rust engine's flat-function
policy for hot paths.

## 8c. Build + test workflow

Getting the Mojo path running from scratch on a clean host:

```bash
# 1. Install pixi (Modular's package manager).
curl -fsSL https://pixi.sh/install.sh | sh

# 2. Install Mojo via pixi — uses the Modular conda channel declared
#    in src/sc_neurocore/accel/mojo/pixi.toml.
cd src/sc_neurocore/accel/mojo
pixi install

# 3. Smoke-test: run the full kernel suite.
pixi run mojo run --target-cpu x86-64-v3 kernels.mojo

# 4. Bench harness from the repo root.
cd ../../../..
PYTHONPATH=src python benchmarks/bench_mojo_vs_rust.py
#   → 13-row table with Mojo ns/call, Python ns/call, Speedup column.
```

The ``pixi.toml`` manifest declares ``channels = ["https://conda.modular.com/max", "conda-forge"]``
so both the Modular Mojo build and conda-forge standard libraries
are resolvable. The ``pixi.lock`` file pins exact versions for
reproducibility across machines.

## 8d. Cross-validation against NumPy

The accelerator job runs `tests/test_accel/mojo_bundle_parity.py` explicitly
with its pinned Mojo compiler. The driver imports the actual kernel modules.
A missing toolchain or incomplete trace fails the check. From the repository
root with the pixi environment active, run

```bash
python -m pytest -q --no-cov tests/test_accel/mojo_bundle_parity.py
```

Popcounts, signed SCC numerators, HDC XOR binding and STDP masks must match
exactly. The LFSR test compares both the state and LSB-first packed words
across consecutive requests for 0, 1, 31, 32, 33 and 65 bits, including a
zero seed. The BCM trace checks a Python synapse and native Mojo against
NumPy, including both clipping bounds and reset. Float64 comparisons use
relative tolerance 1e-13 and absolute tolerance 1e-15 to allow rounding in
successive multiply-adds and values near zero. These tests do not establish
Rust equivalence.

## 9. Limitations

- **Startup.** The runner launches pixi for each build or benchmark.
- **Native libraries.** The ctypes loaders are specific to individual
  backends. The bundled runner uses a subprocess.
- **Platform.** The pinned Mojo 1.0.0 toolchain is Linux x86-64 first-class. macOS support
  tracks upstream Modular; Windows support is not on the near-term
  roadmap.
- **No GPU kernels in this module.** The WGPU path lives under
  :doc:`optics` and the Rust engine; Mojo GPU kernels are on the
  backlog pending Mojo's own GPU surface stabilising.
- **Results must be parsed from stdout.** No binary protocol; the
  subprocess writes plain-text ``RESULT: <value>`` lines that the
  Python façade regex-parses. Noisy kernels that print additional
  diagnostics can confuse the parser — keep kernel stdout clean.

---

## Reference

- Source: `src/sc_neurocore/accel/mojo/runner.py` (~115 lines),
  `src/sc_neurocore/accel/mojo/kernels.mojo`.
- Manifest: `src/sc_neurocore/accel/mojo/pixi.toml` + `pixi.lock`.
- Benchmark: `benchmarks/bench_mojo_vs_rust.py`.
- Package entry: `src/sc_neurocore/accel/mojo/__init__.py` (exports
  `MojoKernelRunner` + `_HAS_MOJO` flag).

::: sc_neurocore.accel.mojo.runner
    options:
      show_root_heading: true
