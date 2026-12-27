# Mojo Kernels

An optional bundle of Mojo kernels for stochastic computing, and a Python
runner that builds and times it. The bundle is one file, ``kernels.mojo``.
Its kernels are scalar code, mostly on 32-bit words. The runner,
:class:`MojoKernelRunner`, starts the build and the whole-suite benchmark
through the pixi-managed Mojo toolchain as a subprocess. Its scalar helper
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
silently reusing a stale runner binding. ``_HAS_MOJO`` says only that the
runner module could be imported. It does not look for pixi or Mojo.

The bundle is part of the repository, not of the wheel. Without
``kernels.mojo`` the constructor raises ``FileNotFoundError``.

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
``mux_packed``) apply the same identities to a ``List[UInt32]``, one word at
a time. NOT and SUB have no packed variant.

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
It counts every bit, including padding. The result is signed and unnormalised:
it is N² times the difference between the joint density and the product of the
two densities.

### 1.4 Vector MAC

``vec_mac(weights, inputs, n_neurons, n_words)`` computes

$$
y_j = \sum_{i=0}^{n_\text{words}-1}
\| W_{j,i} \wedge x_i \|_1, \qquad j \in [0, n_\text{neurons}),
$$

where $x_i$ is word $i$ of the packed input and $W_{j,i}$ is word $i$ of
the packed weights of neuron $j$. The weight is a bitstream too, so the AND
is the stochastic multiplication of §1.1 and the popcount adds up the
products. For example, the weight words ``0xFF, 3`` and the input words
``0x0F, 1`` give 4 + 1 = 5. Two plain loops run over the neurons and the
words.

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

``hdc_bind(a, b)`` is a bitwise XOR, the binding operator for binary
hypervectors (Kanerva 2009):

$$
\mathrm{bind}(a, b)_i = a_i \oplus b_i.
$$

For the packed representation this is just element-wise XOR over the
``List[UInt32]``.

---

## 2. Theoretical context

**What the bundle uses of Mojo.** Mojo is a compiled systems language with
Python-like syntax and explicit SIMD types (`SIMD[DType, Width]`). The bundle
does not use those types. It is written as plain loops, and any
vectorisation is left to the compiler. Some of the separate kernels do use
them, for example `kernels/hodgkin_huxley.mojo`.

**Execution paths.** `MojoKernelRunner` runs the bundle through pixi.
Its scalar helpers use the Python edge routines. Separate backends such as
`mixed_dense` load native shared libraries through `ctypes.CDLL`.
The timing harness compares the bundle with Python. Section 8d describes
the independent checks against NumPy.

---

## 3. Pipeline position

The bundle stands beside the package, not inside its simulation path. Apart
from the runner, no part of the package uses it. The benchmark script and the
check in §8d do.

```text
 MojoKernelRunner (accel/mojo/runner.py)
   ├── build()          ── pixi run mojo build kernels.mojo ── True or False
   ├── run_benchmark()  ── pixi run mojo run kernels.mojo   ── timings from stdout
   ├── popcount()       ── sc_neurocore.edge.bitstream (Python)
   └── lfsr_encode()    ── sc_neurocore.edge.lfsr (Python)

 Model backends, separate from the bundle
   dispatcher in accel/ ── load_mojo_library() ── compiled Mojo library
```

**Inputs** — the two helpers take Python integers: ``popcount`` a list of
packed words, ``lfsr_encode`` a seed, a threshold and a number of bits.

**Outputs** — ``popcount`` returns an ``int`` and ``lfsr_encode`` a list of
packed words, both computed in Python. ``run_benchmark`` reads the
millisecond timings that the bundle prints and returns them as
``dict[str, float]``.

**Dispatch policy** — using the bundle is **opt-in**: a caller creates a
:class:`MojoKernelRunner`. No setting of the package selects it. The model
backends are a different matter. Where a dispatcher has a Mojo backend and
its library is built, ``backend="auto"`` may choose it.

---

## 4. Features

| Feature                                            | Detail                                                                  |
| -------------------------------------------------- | ----------------------------------------------------------------------- |
| SC bit primitives (and/or/xor/not/sub/mux)         | Scalar on `UInt32`; packed `List[UInt32]` for and/or/xor/mux            |
| Packing utilities (pack_bits / unpack_bits)        | One bit per `UInt32` ↔ 32 bits per `UInt32`, lowest bit first           |
| Popcount (`popcount_u32`, `popcount_slice`)        | Folded-add over `UInt32`; one `popcnt` on x86-64-v3 with Mojo 1.0.0     |
| SC metric (`scc_numerator`)                        | Unnormalised SC cross-correlation                                       |
| Vector MAC (`vec_mac`)                             | Packed weights AND packed input; one bit count per neuron                |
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

assert _HAS_MOJO  # the runner module could be imported

r = MojoKernelRunner()
print(f"kernel dir : {r._mojo_dir}")
print(f"pixi bin   : {r._pixi_bin}")

# Popcount a small batch. The helper counts in Python, so this example
# needs neither pixi nor Mojo.
bits = [0xFF00, 0x0FF0, 0xCAFEBABE]
v = r.popcount(bits)
print(f"popcount({bits}) = {v}")   # 8 + 8 + 22 = 38
```

Output, with the two paths shortened:

```text
kernel dir : /<repo>/src/sc_neurocore/accel/mojo
pixi bin   : <your-home>/.pixi/bin/pixi
popcount([65280, 4080, 3405691582]) = 38
```

The number is $\mathrm{popcount}(0xFF00) + \mathrm{popcount}(0x0FF0) +
\mathrm{popcount}(0xCAFEBABE) = 8 + 8 + 22 = 38$.

---

## 6. Technical reference

### 6.1 `MojoKernelRunner`

```python
MOJO_HELPER_BACKEND = "python-fallback"
MOJO_HELPER_IPC_AVAILABLE = False

@dataclass
class MojoKernelRunner:
    _mojo_dir: Path = Path(__file__).parent
    _pixi_bin: str = field(default_factory=lambda: os.path.expanduser("~/.pixi/bin/pixi"))

    def __post_init__(self): ...
    def build(self) -> bool: ...
    def run_benchmark(self, timeout_sec: int = 60) -> dict[str, float]: ...
    def popcount(self, data: list[int]) -> int: ...
    def lfsr_encode(self, seed: int, threshold: int, bits: int) -> list[int]: ...
```

| Method                                              | Semantic                                                                                       |
| --------------------------------------------------- | ---------------------------------------------------------------------------------------------- |
| `__post_init__`                                     | Looks for `kernels.mojo` in `_mojo_dir`, then in the package's own folder. Raises `FileNotFoundError` when neither holds it. |
| `build() -> bool`                                   | Checks that the bundle builds, in a temporary folder that is removed afterwards. Returns `False` on launch or build failure. |
| `run_benchmark(timeout_sec=60) -> dict[str, float]` | Runs the bundle's benchmark once and returns milliseconds by printed label. Returns `{}` when the run fails or times out, or when pixi is missing. |
| `popcount(data) -> int`                             | Returns the total Hamming weight, counted in Python; no Mojo IPC is attempted. |
| `lfsr_encode(seed, threshold, bits) -> list[int]`   | Returns the packed 32-bit words of a stream of `bits` bits from the 16-bit LFSR in Python; no Mojo IPC is attempted. |

Both subprocess calls compile for ``x86-64-v3``. The runner prints nothing: it
reports failures through the logger ``sc_neurocore.accel.mojo.runner``.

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
vec_mac                  (L180)  popcount of weight AND input
stdp_update              (L219)  mask-based STDP
eligibility_trace_update (L243)  shift, mask, add spikes
reward_modulated_stdp    (L255)  mask-based reward step
hdc_bind                 (L271)  HDC XOR bind
```

The structs ``Lfsr16``, ``SparseSpikeLayer`` and ``LifNeuron`` stand between
these functions. §8b lists the whole file.

### 6.3 Toolchain expectations

- **pixi** at ``~/.pixi/bin/pixi`` (another path through ``_pixi_bin``).
- **Mojo 1.0.0**, pinned in ``src/sc_neurocore/accel/mojo/pixi.toml`` and its
  lock file. CI tests no other version.
- **Linux x86-64**, the only platform of the manifest.

The bundle has no C interface and does not use ``UnsafePointer``. The Mojo
backends that Python loads as libraries have one, and most of them use that
pointer type.

### 6.4 Error modes

| Condition                              | Behaviour                                                         |
| -------------------------------------- | ----------------------------------------------------------------- |
| `kernels.mojo` missing in both places  | The constructor raises `FileNotFoundError`                        |
| `pixi` missing at `_pixi_bin`, build   | `build()` logs the error and returns `False`                      |
| Mojo compilation fails                 | `build()` logs the error and returns `False`                      |
| Benchmark run fails                    | `run_benchmark()` logs the error output and returns `{}`          |
| Benchmark run exceeds `timeout_sec`    | `run_benchmark()` logs the timeout and returns `{}`               |
| `pixi` missing at `_pixi_bin`, benchmark | `run_benchmark()` logs the path and returns `{}`                |
| Scalar helper capability check         | `MOJO_HELPER_IPC_AVAILABLE` is `False`; helpers use `MOJO_HELPER_BACKEND` |
| `_HAS_MOJO == False` at import time    | The import succeeds; constructing `MojoKernelRunner` raises `RuntimeError` |

---

## 7. Performance benchmarks

The repository holds no recorded result for the bundle, so this page states
no timings. ``benchmarks/bench_mojo_vs_rust.py`` measures them on your
machine. Despite its name, the script compares Mojo with pure Python, not with
Rust. It runs the bundle once and prints nanoseconds per inner call for 13
workloads. Three of them have a Python counterpart.

| Workload | Kernel | Python counterpart |
| --- | --- | --- |
| `attention_256w` | `sc_attention_score` | — |
| `dna_hamming_256w` | `dna_hamming_distance` | — |
| `dvs_pack_4k` | `dvs_pack_events` | — |
| `hdc_similarity_256w` | `hdc_similarity` | — |
| `histogram_1024w` | `bitstream_histogram` | — |
| `lfsr_encode_1024bit` | `Lfsr16.encode_into` | `edge.lfsr.Lfsr16.encode` |
| `lif_batch_64` | `LifBatch.tick_all` | — |
| `popcount_1024w` | `popcount_slice` | `edge.bitstream.popcount_slice` |
| `ring_topo_64` | `generate_ring_topology` | — |
| `scc_numerator_256w` | `scc_numerator` | the formula of §1.3 with `edge.bitstream.popcount32` |
| `sobol_1024bit` | `Sobol32.encode` | — |
| `spike_bin_10k` | `bin_spike_train` | — |
| `stdp_update_1024w` | `stdp_update` | — |

The Mojo timers run inside the compiled program, so they leave out the
compiler and the start of pixi. The loops run different iteration counts.
Only the popcount and SCC loops use their results. The other results are
discarded, so the optimiser can remove work and make a time too short.

```bash
PYTHONPATH=src python benchmarks/bench_mojo_vs_rust.py
cd src/sc_neurocore/accel/mojo
pixi run mojo run --target-cpu x86-64-v3 kernels.mojo
```

---

## 8. Citations

1. **Alaghi, A. & Hayes, J. P.** (2013). *Survey of stochastic
   computing.* ACM Transactions on Embedded Computing Systems 12(2s):
   92. — SC arithmetic identities (§1.1) and correlation (§1.3).
2. **Kanerva, P.** (2009). *Hyperdimensional computing: an
   introduction to computing in distributed representation with
   high-dimensional random vectors.* Cognitive Computation 1(2):
   139–159. — Hyperdimensional binding (§1.6).
3. **Izhikevich, E. M.** (2007). *Solving the distal reward problem
   through linkage of STDP and dopamine signaling.* Cerebral Cortex
   17(10): 2443–2452. — Background to reward-modulated STDP. The kernel
   ``reward_modulated_stdp`` is a bit mask, not the model of this paper.
4. **Plate, T. A.** (1995). *Holographic reduced representations.*
   IEEE Transactions on Neural Networks 6(3): 623–641. — Binding by
   circular convolution, where ``hdc_bind`` uses XOR.
5. **Modular, Inc.** (2023). *Mojo Manual.* — Language manual. URL:
   <https://docs.modular.com/mojo/manual>.

---

## 8b. Full kernel-group inventory

``kernels.mojo`` has 45 numbered sections. The table lists every function and
struct of the file, apart from ``main``, under these numbers. Stars mark the
sections that the benchmark script reports. The bundle also times §9, §20 and
§26. The separate BCM implementation lives in `kernels/bcm.mojo` and is
exercised by the native test in §8d.

The names state a purpose. Most kernels are short bit operations, not
complete implementations of the method they are named after. Only the kernels
named in §8d are compared with NumPy. The others have no numerical test.

| § | What the code does | Functions and structs |
| --- | --- | --- |
| ★§1 | Popcount; bit operations on words and packed lists | ``popcount_u32``, ``popcount_slice``, ``sc_and``, ``sc_or``, ``sc_xor``, ``sc_mux``, ``sc_sub``, ``sc_not``, ``and_packed``, ``or_packed``, ``xor_packed``, ``mux_packed`` |
| ★§2 | Correlation numerator (§1.3) | ``scc_numerator`` |
| ★§3 | Threshold encoder on a 16-bit LFSR | ``Lfsr16`` |
| §4 | One bit per word ↔ 32 bits per word | ``pack_bits``, ``unpack_bits`` |
| §5 | Popcount of weight AND input, with and without a threshold | ``SparseSpikeLayer``, ``vec_mac`` |
| §6 | One integer leaky integrate-and-fire neuron | ``LifNeuron`` |
| ★§7 | Plasticity by bit masks (§1.5) | ``stdp_update``, ``eligibility_trace_update``, ``reward_modulated_stdp`` |
| ★§8 | XOR binding, majority bundling, similarity, rotation | ``hdc_bind``, ``hdc_bundle_majority``, ``hdc_similarity``, ``hdc_permute`` |
| §9 | Count of equal bits, masked crossover and bit flips, tournament | ``evo_fitness_bitstream``, ``evo_crossover_uniform``, ``evo_mutate``, ``evo_tournament_selection`` |
| §10 | OR of masked streams; count of differing bits | ``fusion_weighted_mux``, ``fusion_conflict_detect`` |
| §11 | One flipped bit at each position; one flipped burst | ``fault_inject_sweep``, ``fault_inject_burst`` |
| §12 | Change in active neurons when one input word is zero | ``saliency_perturbation_scan`` |
| §13 | Learning-rate masks; threshold steps towards a target rate | ``meta_plasticity_update``, ``homeostatic_threshold_adjust`` |
| ★§14 | Popcount of query AND key; masked value; best key per head | ``sc_attention_score``, ``sc_attention_weighted_value``, ``sc_multi_head_attention`` |
| §15 | Popcount of conductance AND input; masked write | ``crossbar_mac``, ``conductance_update`` |
| §16 | Bitwise majority vote; masked bit flips | ``federated_majority_vote``, ``federated_differential_privacy`` |
| §17 | Spikes along a non-zero adjacency entry | ``adjacency_spike_propagate`` |
| ★§18 | Popcount per window; pairwise correlation numerators | ``bitstream_histogram``, ``correlation_matrix`` |
| ★§19 | Batch of integer leaky integrate-and-fire neurons | ``LifBatch`` |
| §20 | Zeroes or masks words with few set bits; counts zero words | ``prune_below_threshold``, ``sparsity_ratio``, ``generate_prune_mask`` |
| §21 | AND, OR and AND NOT gates; popcount threshold per window | ``spike_and_gate``, ``spike_or_gate``, ``spike_inhibit``, ``spike_threshold_gate`` |
| §22 | XOR error; masked correction | ``prediction_error``, ``prediction_update`` |
| ★§23 | Threshold encoder on the Gray code of a counter | ``Sobol32`` |
| §24 | XOR with the previous word and its inverse; count of changed bits | ``delta_encode``, ``delta_decode``, ``run_length_count`` |
| §25 | Masked copy; Hamming distance; mask of important words | ``selective_weight_transfer``, ``weight_distance``, ``freeze_mask`` |
| §26 | Hamming(7,4) code; the lowest byte of each word encoded | ``hamming_encode_7_4``, ``hamming_decode_7_4``, ``ecc_protect_stream`` |
| §27 | Node degrees; count of non-zero adjacency entries | ``degree_vector``, ``graph_density`` |
| §28 | Sets active bits and clears selected inactive bits | ``sleep_consolidation`` |
| §29 | The bit count and the bit flips of §9 under other names | ``nas_evaluate_architecture``, ``nas_mutate_architecture`` |
| §30 | Batch of two-variable neurons in fixed point | ``IzhikevichBatch`` |
| ★§31 | Counts per time bin; count in a window; mean preferred direction | ``bin_spike_train``, ``spike_count_in_window``, ``population_vector_decode`` |
| §32 | Level to bitstream and back; AND count; vote of the other genes | ``gene_to_bitstream``, ``bitstream_to_gene``, ``gene_coexpression``, ``masked_gene_prediction`` |
| ★§33 | Packed event frames; changed pixels; pixels active in enough frames | ``dvs_pack_events``, ``dvs_frame_diff``, ``dvs_temporal_filter`` |
| §34 | Copy into a grid-sized list; occupied voxels on the grid's border | ``bitstream_to_voxel_grid``, ``voxel_surface_area`` |
| ★§35 | Ring and grid adjacency matrices; triangle count | ``generate_ring_topology``, ``generate_grid_topology``, ``graph_clustering_coefficient`` |
| §36 | Density error; stream length for a granularity; truncation | ``bitstream_quality_metric``, ``optimal_bitstream_length``, ``truncate_bitstream`` |
| ★§37 | Hamming distance, set bits, complement, count of equal bits | ``dna_hamming_distance``, ``dna_gc_content``, ``dna_complement``, ``dna_alignment_score`` |
| §38 | Energy from equal spin bits and coupling masks; masked bit flips | ``ising_energy``, ``simulated_annealing_step``, ``quantum_tunneling_operator`` |
| §39 | Window around the threshold; AND of masks; majority vote | ``surrogate_gradient_fast_sigmoid``, ``backward_weight_update``, ``accumulate_gradients`` |
| §40 | Bit masks that raise or lower the density; running mean | ``bitstream_normalize``, ``running_mean_update`` |
| §41 | Convolution by AND and popcount; pooling by OR | ``sc_conv_1d``, ``sc_conv_2d_single``, ``sc_maxpool_2d`` |
| §42 | Lowest bits of each word; count of differing bits; cycle count | ``quantize_weights_to_bitwidth``, ``power_estimation``, ``latency_estimation`` |
| §43 | Positions of a word; repeated words merged; masked words | ``match_constant_pattern``, ``fold_constants``, ``dead_code_elimination`` |
| §44 | NOT, XOR and popcount under the names of quantum gates | ``pauli_x_bitstream``, ``pauli_z_bitstream``, ``cnot_bitstream``, ``measure_bitstream``, ``variational_layer`` |
| §45 | Bits set and cleared by dopamine masks; shifted trace | ``dopamine_stdp_update``, ``eligibility_decay`` |

Most sections hold plain functions. The six structs, ``Lfsr16``,
``SparseSpikeLayer``, ``LifNeuron``, ``LifBatch``, ``Sobol32`` and
``IzhikevichBatch``, hold parameters and state. The file declares no traits.

## 8c. Build + test workflow

Getting the Mojo path running from scratch on a clean host:

```bash
# 1. Install pixi, the package manager of prefix.dev.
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
A missing toolchain or incomplete trace fails the check. ``MOJO_BIN`` names the
Mojo executable; without it the test takes ``mojo`` from ``PATH``.

Use the project's Python, not the one of the pixi environment, which has
neither NumPy nor pytest. The job therefore puts pixi behind a small wrapper.
The wrapper must be called ``mojo``, because the test adds the
``x86-64-v3`` target by that name. From the repository root:

```bash
mkdir -p build/mojo-bin
cat > build/mojo-bin/mojo <<SH
#!/usr/bin/env bash
exec pixi run --locked --manifest-path "$PWD/src/sc_neurocore/accel/mojo/pixi.toml" mojo "\$@"
SH
chmod +x build/mojo-bin/mojo
MOJO_BIN="$PWD/build/mojo-bin/mojo" python -m pytest -q --no-cov tests/test_accel/mojo_bundle_parity.py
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
- **Platform.** The manifest resolves Linux x86-64 only.
- **CPU only.** The bundle has no GPU kernels. The project's WGPU code is in
  the Rust engine and in the `autonomous_learning` crate.
- **Results come from stdout.** The bundle prints lines such as
  ``§3  LFSR 1024-bit × 100k: <milliseconds> ms``. The runner takes every line
  with a colon and a number before ``ms``, so any other output of that form
  is read as a timing.
- **Transcripts beside the bundle.** Many files under `accel/mojo/kernels/`
  hold only the text of a Python original. Those of compute kernels will be
  replaced by real implementations with parity tests; see
  [Acceleration Mirror Authority](../guides/accel_mirror_authority.md).

---

## Reference

- Source: `src/sc_neurocore/accel/mojo/runner.py`,
  `src/sc_neurocore/accel/mojo/kernels.mojo`.
- Manifest: `src/sc_neurocore/accel/mojo/pixi.toml` + `pixi.lock`.
- Benchmark: `benchmarks/bench_mojo_vs_rust.py`.
- Package entry: `src/sc_neurocore/accel/mojo/__init__.py`, which exports
  `MojoKernelRunner` and the `_HAS_MOJO` flag, among others.

::: sc_neurocore.accel.mojo.runner
    options:
      show_root_heading: true
