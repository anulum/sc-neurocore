# SC-NeuroCore Benchmarks

Performance measurements for SC-NeuroCore. Historical core engine rows come from v3.13.3, FPGA synthesis additions from v3.14.0, and documentation/release evidence is current for v3.15.8. All Python numbers are CPU-only unless a GPU environment is named. Rust numbers use Criterion and must be read with their recorded SIMD/environment context.

## Evidence boundary

This page is a curated benchmark report, not an authority for untracked local measurements or marketing estimates. Every quoted performance, power, utilisation, timing, or
hardware-efficiency number must remain traceable to a committed raw artefact:
JSON or CSV under `benchmarks/results/`, a named tool report under `hdl/` or
`build/`, or a companion paper artefact with command and environment
provenance.

When a newer local run exists but its raw output is not committed, cite it only
as local exploratory evidence. Do not promote it to README, roadmap, release,
or paper claims until the raw artefact and environment record are committed.

The 2026-06-04 local Python/Rust precision benchmark artefacts were captured on
a workstation under concurrent load and without an exclusive isolated CPU core
set.  Treat those medians as contract/regression context, not final throughput
claims.  Any production performance claim must be rerun on reserved isolated
cores, with CPU affinity, host-load, governor, and frequency evidence recorded
in the raw artefact.

The 2026-06-05 refreshed mixed-dense, block-floating, and precision-envelope
artefacts were executed with process affinity pinned to CPUs `8-9`.  The raw
JSON records host load, affinity, CPU governor, and sampled frequency context,
but the workstation still did not expose kernel-reserved isolated cores to this
user session.  Treat the refreshed medians as local regression evidence and the
proof fields as the authoritative contract evidence.

The 2026-07-14 live-control AXI4-Lite/PCIe-MMIO rerun was executed with
process affinity pinned to CPUs `8-9`, and the raw artefact records that the
process affinity matched the requested benchmark cpuset.  The workstation did
not expose kernel-reserved isolated cores to this user session, so these numbers
remain local regression evidence rather than production throughput claims.

The module-level pytest throughput checks use load-tolerant smoke thresholds
unless `SC_NEUROCORE_STRICT_THROUGHPUT=1` is set. The shared default smoke floor
is one percent of the historical strict rate, capped at 100 operations per
second; finite positive progress is always required. Use strict mode only for
isolated-core benchmark captures and commit the raw artefact before treating the
numbers as release evidence.

The 2026-06-04 AER priority queue benchmark follows the same boundary.  It was
run under a temporary runtime cpuset shield: system/user slices were moved off
the benchmark cores, the benchmark ran in its own `benchmark.slice`, and the raw
artefact records the process affinity plus cgroup effective CPU set.  This is
stronger than `taskset` pinning but still distinct from boot-time
`isolcpus`/`nohz_full` kernel isolation.  The artefact is
Python/SystemVerilog contract evidence for strict-priority ordering, FIFO ties,
backpressure drops, critical-deadline traps, and Yosys RTL elaboration; it is
not an FPGA throughput or latency measurement.

> **v3.14.0 additions:** out-of-context SHD synthesis on Zynq XC7Z020
> without weights or delays — 990 LUT (1.86%), 670 FF (0.63%), WNS +4.048 ns
> at 100 MHz (`sc_shd_top`). This is not the resource cost of the network with its weights.
> See `hdl/reports/vivado_util_xc7z020_100mhz.rpt` and `ARCHITECTURE.md` §SHD.

### Event-driven SHD FPGA synthesis and routing with loaded weights (`sc_shd_event_axi`)

Out-of-context Vivado v2025.2 synthesis and placed-and-routed implementation of
`hdl/shd_event/sc_shd_event_axi.v` (`P=8` lanes, full trained integer SHD
weights and 32-bucket time wheels in block RAM plus delay tables in `RAMD64E`
LUTRAM) on `xc7z020clg400-1` (`100 MHz` target constraint):

- **Synthesised (`hdl/reports/vivado_sc_shd_event_axi_synth_util_xc7z020_100mhz.rpt`):**
  `12,549` LUT (`23.59%`), `14,068` FF (`13.22%`), `21` Block RAM Tiles
  (`19 RAMB36E1 + 4 RAMB18E1`, `15.00%`), `0` DSP, `WNS -7.842 ns`, `WHS +0.173 ns`.
- **Placed and routed (`hdl/reports/vivado_sc_shd_event_axi_routed_util_xc7z020_100mhz.rpt`, `hdl/reports/vivado_sc_shd_event_axi_routed_timing_xc7z020_100mhz.rpt`, `hdl/reports/vivado_sc_shd_event_axi_routed_drc_xc7z020_100mhz.rpt`):**
  `12,605` LUT (`23.69%`), `14,075` FF (`13.23%`), `21` Block RAM Tiles
  (`15.00%`), `0` DSP, setup `WNS -4.901 ns` at `100 MHz` (`14.901 ns` implied
  minimum period: `67.11 MHz` `Fmax` and `+5.099 ns` setup slack at `50 MHz`,
  estimated from the 100 MHz run's WNS (not a run at that frequency); hold not
  closed out of context); routed DRC: `0` errors, `44` warnings, including `RAMB`
  async-control checks (`REQP-1839` ×20, `REQP-1840` ×20 at rule cap:
  asynchronously reset registers drive BRAM address and enable pins; not
  analysed by static timing). Physical board execution, hardware latency, and
  power are not measured.

---

## Repeated model trajectories

The source-bound MAT, resetting-MAT, non-resetting LIF and adaptive LIF
benchmarks retain each timed trajectory before a runtime can reuse its output
arrays. The default protocol remains 200,000 steps, five repetitions and all
five runtimes: Python, Rust, Julia, Go and Mojo. Run them from the checkout:

```bash
python -m benchmarks.bench_model_mat --output mat.json
python -m benchmarks.bench_model_sc_resetting_mat --output resetting-mat.json
python -m benchmarks.bench_model_non_resetting_lif --output non-resetting-lif.json
python -m benchmarks.bench_model_sc_non_resetting_adaptive_lif --output adaptive-lif.json
```

Each backend's `repetitions` array preserves one sample, state error, event
comparison, final state and trajectory digest per run. Aggregate timing uses
all samples, while aggregate parity requires every repetition to match the
first complete Python trajectory. The summary digest identifies the last
trajectory; individual digests remain beside their own samples. Incorrect
state dimensions, non-finite states or unequal events refuse the result,
including an intermediate failure followed by a successful final run.
Trajectory copies and comparisons take place outside the timed simulation.

The `measurement_context` records the observed CPU model, logical CPU count,
RAM, architecture, operating system, Python and NumPy versions, affinity,
governor, frequency and before/after load. Source hashes include the shared
measurement and context modules; native binary identities remain separate.
These commands label their output `local_regression_non_isolated` and make no
production speed claim. An unavailable required runtime returns a refusal
without writing a new result. Existing historical reports retain their
original measurement context and do not qualify the current source.

## Stochastic network CLI records

Run the maintained NumPy/native stochastic pipeline with its configured
dimensions, bitstream lengths, simulation steps and repetition count:

    python benchmarks/sc_network_benchmark.py --json report.json --markdown

Schema 2 JSON stores one row per completed repetition. Each row identifies the
backend, neuron count, bitstream length, zero-based repetition index, seed and
step count. The protocol object records the requested configuration; the
timestamp includes its UTC offset. Markdown retains the same repetition
identities. The console reports the mean total time separately from the last
repetition's throughput fields. Missing rows are not successful measurements.

Keep the actual CPU, RAM, operating system, Python/NumPy versions, native image
identity, thread limits and isolation conditions with each report. Functional
checks on a shared host do not qualify reference performance measurements.

NumPy component times are measured individually. Rust component times retain
the original 40/50/10 split of the measured fused total and are labelled as
estimates. These pipelines use different weight generation and normalization;
their timing rows do not establish identical recurrent trajectories. Existing
historical reports keep their original format and measurement context.

## 1. Environment

| Field | Value |
|-------|-------|
| Date | 2026-03-15 |
| Git tag | v3.13.3 |
| OS | Windows 11 Pro 10.0.26200 |
| CPU | Intel Core i5-11600K (6C/12T, 3.9 GHz base, AVX-512, DL Boost) |
| RAM | 32 GB DDR4-3200 |
| Python | 3.12.5 |
| NumPy | 1.26.4 |
| Rust | 1.86.0 (stable) |
| SIMD tier | avx512-vpopcntdq |
| GPU (NVIDIA) | GeForce GTX 1060 6GB — Pascal sm_61, PyTorch 2.6.0+cu124 |
| GPU (AMD) | Radeon RX 6600 XT — no ROCm on Windows, torch-directml incompatible |
| CuPy | unavailable — CUDA Toolkit 13.1 dropped Pascal (sm_61) support |

Current developer environments may run newer PyTorch wheels whose compiled CUDA
architecture list no longer includes Pascal `sm_61`. In that case
`sc_neurocore.training.auto_device()` falls back to CPU instead of selecting an
unsupported CUDA device. Historical PyTorch CUDA benchmark rows remain tied to
the PyTorch/CUDA build named in their evidence table and should not be reused
for newer wheels without a fresh benchmark artefact.

---

## 2. Scalar Primitives (Python)

| Operation | Iterations | Latency (µs) | Throughput |
|-----------|-----------|---------------|------------|
| LFSR step (16-bit) | 1,000,000 | 0.8 | 1.33 Mstep/s |
| Bitstream encoder step | 1,000,000 | 0.9 | 1.10 Mstep/s |
| LIF neuron step (Q8.8) | 1,000,000 | 0.9 | 1.07 Mstep/s |

---

## 3. Packed Bitstream Operations (Python/NumPy)

| Operation | Size | Iterations | Latency (µs) | Throughput |
|-----------|------|-----------|---------------|------------|
| pack_bitstream 1-D | 1,024 | 10,000 | 8.7 | 0.12 Gbit/s |
| pack_bitstream 1-D | 65,536 | 2,000 | 123.1 | 0.53 Gbit/s |
| pack_bitstream 2-D | 64×1,024 | 2,000 | 121.6 | 0.54 Gbit/s |
| vec_and | 1,024 words | 50,000 | 1.6 | 41.0 Gbit/s |
| vec_popcount SWAR | 1,024 words | 50,000 | 30.2 | 2.17 Gbit/s |

---

## 4. Dense Layer Forward Pass (Python)

| Configuration | Iterations | Latency (µs) | Throughput |
|---------------|-----------|---------------|------------|
| 16×8, L=256 | 500 | 352.7 | 0.09 GOP/s (SC) |
| 64×32, L=1,024 | 100 | 2,405.8 | 0.87 GOP/s (SC) |

### AER Priority Queue Backpressure Contract (2026-06-04)

This benchmark covers the NEU-C.4 event-control contract: AER fanout packets
with lower numeric priority must overtake best-effort packets while preserving
FIFO order within equal priority classes.  The committed artefact also records
finite-capacity backpressure, sticky drop traps, sticky critical-deadline traps,
CPU affinity, cgroup effective CPU set, host load, CPU governor, and Yosys
elaboration time.

| Path | Workload | Result | Raw evidence |
|------|----------|--------|--------------|
| Python reference model | 4,096 deterministic events x 100 repeats | 4.138 us/event under runtime cpuset shield `10-11`; `priority_violations=0`, `fifo_tie_violations=0` | `benchmarks/results/local_python_2026-06-04_aer_priority_queue.json` |
| SystemVerilog `sc_aer_priority_queue` | Yosys synthesis/elaboration | `yosys.exit_code=0`, 6,364 cells in the artefact | `benchmarks/results/local_python_2026-06-04_aer_priority_queue.json` |

No Rust, Julia, Go, or Mojo counterpart exists for this HDL-only queue surface
as of 2026-06-04.  Cross-language comparison therefore means Python reference
contract versus SystemVerilog RTL elaboration/simulation for this task.

### Live-control AXI4-Lite / PCIe-MMIO Register Window (2026-07-14)

This benchmark covers the live-parameter update contract for hot-swappable
weights and Kuramoto coupling parameters.  Both protocols use the same
CRC32-gated shadow-bank core: AXI4-Lite exposes the core directly, while the
PCIe path emits a PCIe-MMIO register-window adapter that expects upstream PCIe
hard IP to present decoded single-clock MMIO strobes.

| Path | Workload | Result | Raw evidence |
|------|----------|--------|--------------|
| Python update-sequence builder | 20,000 deterministic staged writes x 7 repeats | AXI4-Lite median `15.466 us/sequence`; PCIe-MMIO median `16.588 us/sequence` under process affinity `8-9` | `benchmarks/results/local_python_2026-06-04_live_control_updates.json` |
| Python static RTL regeneration | 7 batches of 7 generations per protocol | AXI4-Lite median `96.172 us/source`; PCIe-MMIO median `146.004 us/source` | `benchmarks/results/local_python_2026-06-04_live_control_updates.json` |
| SystemVerilog AXI4-Lite core | Generated trap-capture simulation | `trap_capture.passed=true`; staged overflow and underflow traps latched without mutating active coefficients | `benchmarks/results/local_python_2026-06-04_live_control_updates.json` |
| SystemVerilog PCIe-MMIO wrapper | Generated commit simulation | `pcie_mmio_commit_capture.passed=true`; partial write strobes raise sticky `partial_write`, stale CRC32 guard raises sticky `checksum_mismatch`, invalid bank selection and invalid active readback raise sticky `invalid_selection`, read-only bank writes raise sticky `read_only_bank`, and retargeting selection registers after shadow load cannot redirect the committed bank | `benchmarks/results/local_python_2026-06-04_live_control_updates.json` |

The 2026-07-14 capture used process affinity `8-9` but no kernel-reserved
isolated cores. One-minute host load was `10.132` before and `9.801` after the
run, and the CPU governor was `powersave`. These timings are local diagnostic
regression evidence only; the successful RTL simulations and deterministic
checksums are the functional evidence.

No Rust, Julia, Go, or Mojo counterpart exists for this HDL bus-adapter surface
as of 2026-07-14. Cross-language comparison therefore means Python control
contract generation versus SystemVerilog RTL simulation for AXI4-Lite and
PCIe-MMIO.

### Mixed Q8.8/Q16.16 Dense Contract (2026-06-04)

This benchmark covers the deterministic dense mixed-precision contract: stored
Q8.8 weights, Q16.16 inputs and outputs, signed arithmetic product scaling, and
explicit saturation/overflow handling.  The Python path is the deployment
reference and manifest writer; the Rust path is the low-latency integer mirror.
The Python path is run with `QFormatMixed(scale_per_tensor=False)` for this
benchmark so the Python, Rust, and HDL surfaces share the same raw Q8.8/Q16.16
arithmetic contract instead of Python-only per-tensor rescaling.

| Path | Workload | Median | Raw evidence |
|------|----------|-------:|--------------|
| Python `CompiledMixedDense.forward_accumulator_codes` | 64×32 dense, 2,000 calls × 7 repeats | 51.934 µs/call | `benchmarks/results/local_python_2026-06-04_mixed_dense.json` |
| Python `CompiledMixedDense.forward_with_overflow` | Same deterministic matrix/vector | 51.104 µs/call | `benchmarks/results/local_python_2026-06-04_mixed_dense.json` |
| NumPy float64 dot baseline | Same deterministic matrix/vector | 1.656 µs/call | `benchmarks/results/local_python_2026-06-04_mixed_dense.json` |
| Rust `mixed_dense_q88_q1616` | 64×32 dense, 20,000 calls × 7 repeats | 2.659 µs/call | `benchmarks/results/local_rust_2026-06-04_mixed_dense.json` |
| HDL `sc_mixed_precision_dense` Yosys RTLIL stat | Default 64×32 parameters | 12,708 cells, 2,048 multipliers | `hdl/reports/yosys_mixed_precision_dense_2026-06-04.json` |

The Python mixed path reconstructed the float64 dot product with maximum
absolute error `0.0` on the committed deterministic workload.
The Python and Rust artefacts both recorded safe-workload overflow count `0`
and saturating-probe overflow count `32`, matching the lane-level HDL
`overflow_vector` contract.  The same artefacts now record conservative
precision-envelope telemetry: Python and Rust safe max absolute bound `531400`,
and saturating-probe max absolute bound
`17454214414336`; the HDL exports the matching per-output `abs_bounds_q1616`
vector.  The refreshed Python and Rust artefacts also prove the signed
symmetric fixed-point width contract: the safe workload requires `21` signed
total bits, `5` Q16.16 integer bits, and has `11` bits of headroom; the
saturating probe requires `45` signed total bits and `29` Q16.16 integer bits,
has `-13` bits of headroom, and records `saturation_required=true`.

### Block-Floating Dense Contract (2026-06-04)

This benchmark covers dense `BFP16E3X32` weights with Q16.16 inputs and
saturated Q16.16 outputs.  The shared exponent path preserves larger dynamic
range per block than canonical Q8.8 weights, at the cost of dynamic shifts in
the HDL datapath.

| Path | Workload | Median | Raw evidence |
|------|----------|-------:|--------------|
| Python `CompiledBlockFloatingDense.forward_accumulator_codes` | 64×32 dense, 2,000 calls × 7 repeats | 38.760 µs/call | `benchmarks/results/local_python_2026-06-04_block_floating_dense.json` |
| Python `CompiledBlockFloatingDense.forward_with_overflow` | Same deterministic matrix/vector | 42.356 µs/call | `benchmarks/results/local_python_2026-06-04_block_floating_dense.json` |
| NumPy float64 dot baseline | Same deterministic matrix/vector | 1.029 µs/call | `benchmarks/results/local_python_2026-06-04_block_floating_dense.json` |
| Rust `block_floating_dense_q16` | 64×32 dense, 20,000 calls × 7 repeats | 11.471 µs/call | `benchmarks/results/local_rust_2026-06-04_block_floating_dense.json` |
| HDL `sc_block_floating_dense` Yosys RTLIL stat | Parameterised 2×2, `BLOCK_SIZE=2` elaboration copy | 96 cells, 4 multipliers | `hdl/reports/yosys_block_floating_dense_2026-06-04.json` |

The deterministic block-floating workload recorded maximum absolute error
`0.22306060791015625` versus float64 dot.  This reflects BFP16E3 block-scale
quantisation on the committed synthetic workload, not runtime nondeterminism.
The Python and Rust artefacts both recorded safe-workload overflow count `0`
and saturating-probe overflow count `32`, matching the lane-level HDL
`overflow_vector` contract.  Both languages now compare the same deterministic
BFP contract: mantissa checksum `-15`, exponent checksum `0`, exponent code
range `[0, 0]`, safe max absolute bound `610816`, and saturating-probe max
absolute bound `1125865547104256`.  The refreshed proof fields record safe
width `21` signed total bits, `5` Q16.16 integer bits, and `11` bits of
headroom; the saturating probe records `51` signed total bits, `35` Q16.16
integer bits, `-19` bits of headroom, and `saturation_required=true`.  The
64×32 payload records
`parameter_count=2048` and `block_exponent_count=64` in both the Python
manifest and Rust artefact.  The HDL exports per-output
`abs_bounds_q1616`; the
full-size 64×32 block-floating Yosys frontend path is documented as toolchain
debt because Yosys 0.33 elaborates the default procedural loops during
`read_verilog` before `chparam` can reduce the dimensions.

The same Python and Rust artefacts now include a seeded `BFP16E3X2` exponent
edge sweep.  Both languages agree on safe exponent codes `[0, 7, 0, 7]`, safe
Q16.16 output codes `[1056736, -1069024]`, safe overflow and underflow counts
`0`, conservative safe bound `1069024`, and headroom `2146414623`.  The
max-exponent saturation probe records exponent code `[7]`, saturated output
code `[2147483647]`, overflow count `1`, underflow count `0`, and conservative
bound `2251662376828928`.  The safe edge sweep requires `22` signed total
bits and `6` Q16.16 integer bits with `10` bits of headroom; the max-exponent
saturation probe requires `52` signed total bits and `36` Q16.16 integer bits
with `-20` bits of headroom, proving that max shared-exponent payloads trap
rather than silently wrapping.

### Precision Trap Reports (2026-06-04)

This benchmark covers the saturation telemetry path for mixed Q8.8/Q16.16 and
block-floating dense outputs.  The workload intentionally saturates all 32
output channels so the trap report has to preserve an exact overflow count
rather than only a collapsed Boolean.

| Path | Workload | Median | Raw evidence |
|------|----------|-------:|--------------|
| Python mixed `precision_trap_report` | 64×32 dense, 2,000 calls × 7 repeats | 44.744 µs/call | `benchmarks/results/local_python_2026-06-04_precision_traps.json` |
| Python BFP `precision_trap_report` | 64×32 dense, 2,000 calls × 7 repeats | 45.906 µs/call | `benchmarks/results/local_python_2026-06-04_precision_traps.json` |
| Rust mixed `PrecisionTrapReport` | 64×32 dense, 20,000 calls × 7 repeats | 2.506 µs/call | `benchmarks/results/local_rust_2026-06-04_precision_traps.json` |
| Rust BFP `PrecisionTrapReport` | 64×32 dense, 20,000 calls × 7 repeats | 8.777 µs/call | `benchmarks/results/local_rust_2026-06-04_precision_traps.json` |
| HDL `sc_precision_overflow_trap` Yosys stat | Default `TRAP_WIDTH=1` | 3 cells, 8 wire bits | `hdl/reports/yosys_precision_overflow_trap_2026-06-04.json` |

The committed Python and Rust trap workloads both report
`mixed_overflow_count=32` and `bfp_overflow_count=32`, matching the number of
output channels.  The HDL trap primitive synthesises to one `$adff`, one
`$mux`, and one `$or` cell at the default width.
The 2026-06-05 rerun also records matched sub-LSB underflow probes:
`mixed_underflow_count=32` and `bfp_underflow_count=32` in both Python and
Rust, while the saturating overflow workloads retain `underflow_count=0`.

### Precision Envelope Reports (2026-06-04)

This benchmark covers the conservative predeployment envelope path for mixed
Q8.8/Q16.16 and block-floating dense outputs.  The Python and Rust workloads
use matched fixed-point codes and report the same maximum absolute bounds:
`132850` for the mixed dense workload and `78032768` for the block-floating
workload.

| Path | Workload | Median | Raw evidence |
|------|----------|-------:|--------------|
| Python mixed `precision_envelope_report` | 64×32 dense, 2,000 calls × 7 repeats | 87.578 µs/call | `benchmarks/results/local_python_2026-06-04_precision_envelopes.json` |
| Python BFP `precision_envelope_report` | 64×32 dense, 2,000 calls × 7 repeats | 90.475 µs/call | `benchmarks/results/local_python_2026-06-04_precision_envelopes.json` |
| Rust mixed `PrecisionEnvelopeReport` | 64×32 dense, 20,000 calls × 7 repeats | 2.991 µs/call | `benchmarks/results/local_rust_2026-06-04_precision_envelopes.json` |
| Rust BFP `PrecisionEnvelopeReport` | 64×32 dense, 20,000 calls × 7 repeats | 9.874 µs/call | `benchmarks/results/local_rust_2026-06-04_precision_envelopes.json` |
| HDL `sc_precision_envelope_guard` Yosys stat | Default `N_OUTPUTS=32` | 67 cells, 1,701 wire bits | `hdl/reports/yosys_precision_envelope_guard_2026-06-04.json` |

Both Python and Rust envelope reports returned
`conservative_overflow_free=true` for the committed safe workload.  The HDL
guard synthesises to two `$adff`, thirty-two `$gt`, thirty-two `$mux`, and one
`$reduce_or` cell at the default width.
The raw artefacts now include `observed_underflow_free=true` for the safe
workload and matched underflow probes with `underflow_count=32` for mixed and
BFP dense paths in both Python and Rust.  The refreshed manifests expose
`proof_kind=signed_symmetric_fixed_point_width`: mixed dense requires `19`
signed total bits, `3` Q16.16 integer bits, and has `13` bits of headroom,
while block-floating dense requires `28` signed total bits, `12` Q16.16
integer bits, and has `4` bits of headroom.

---

## 5. Full Pipeline (Python)

encode → AND synapse → popcount → LIF neuron

| Configuration | Iterations | Latency (µs) | Throughput |
|---------------|-----------|---------------|------------|
| 4 synapses, 256 steps | 200 | 1,830 | 139.9 Kstep/s |
| 16 synapses, 256 steps | 50 | 8,679 | 29.5 Kstep/s |

---

## 6. GPU Backend

### 6a. Local CPU fallback (NumPy, no CuPy)

| Operation | Iterations | Latency (µs) | Throughput |
|-----------|-----------|---------------|------------|
| gpu_pack_bitstream (65,536) | 2,000 | 375.9 | 0.17 Gbit/s |
| gpu_vec_mac (64×32×16w) | 1,000 | 736.4 | 2.85 GOP/s |

### 6b. Cloud GPU — NVIDIA RTX A6000 (48 GB, CUDA 12.6)

Environment: JarvisLabs A6000, Xeon Silver 4216 (64 vCPU), PyTorch 2.6.0+cu124.
1000 ms simulation, 3 runs, AI regime (conn_prob=0.1).

| Neurons | Synapses | Wall (s) | Rate (Hz) | Syn events/s | Peak RSS |
|--------:|:--------:|:--------:|:---------:|:------------:|:--------:|
| 1,000 | 100K | 1.55 | 99.0 | 3.2 M | 12 MB |
| 2,000 | 400K | 1.80 | 85.5 | 9.5 M | 24 MB |
| 5,000 | 2.5M | 2.74 | 63.6 | 29.0 M | 104 MB |
| 20,000 | 40M | 8.80 | 26.1 | 59.2 M | 775 MB |
| 50,000 | 250M | 35.4 | 14.7 | 51.9 M | 4,793 MB |

Source: `benchmarks/results/jarvislabs_a6000/gpu_large_scale.json`,
`benchmarks/results/jarvislabs_a6000/scaling_4regime.json`.

---

## 7. Rust Engine — Criterion Results

All benchmarks run with `cargo bench --manifest-path engine/Cargo.toml` on
AVX-512 hardware. Times are Criterion medians.

> **Updated 2026-04-05** with UpCloud EPYC 9575F measurements. Previous values
> (25.4 µs, 446 µs) were from an unidentified earlier run.

### Bitstream Packing (1M bits = 1,048,576 bits)

| Variant | Time | Throughput | vs. Python |
|---------|------|------------|------------|
| `pack` (scalar) | 897 µs | 1.17 Gbit/s | 2.2× |
| `pack_fast` (u64 chunks) | 286 µs | 3.67 Gbit/s | 7× |
| `pack_dispatch` (AVX-512) | 8.85 µs | **113 Gbit/s** | **46.6×** |

### Popcount (16,384 u64 words = 1M bits)

| Variant | Time | Throughput | vs. Python |
|---------|------|------------|------------|
| `popcount_portable` | 12.1 µs | 86.6 Mword/s | 2.5× |
| `popcount_simd` (AVX-512) | 2.86 µs | **366 Mword/s** | **10.6×** |

### Fused AND+Popcount (16 words)

| Variant | Time |
|---------|------|
| Scalar (iter + count_ones) | 19.1 ns |
| SIMD dispatch (AVX-512) | 9.58 ns |

### Encoder / Neuron

| Operation | Time | Throughput |
|-----------|------|------------|
| LFSR encoder (64K steps) | 131 µs | 500 Mstep/s |
| LIF neuron (10K steps) | 47.9 µs | 209 Mstep/s |
| LIF neuron (100K steps) | 219 µs | 456 Mstep/s |

### Bernoulli Encoding (1,024-bit packed streams)

| Variant | Time | Notes |
|---------|------|-------|
| `bernoulli_stream` (unrolled) | 3.99 µs | generate bits then pack |
| `bernoulli_stream` + pack | 4.79 µs | two-pass |
| `bernoulli_packed` (ChaCha8) | 4.14 µs | direct packed generation |
| `bernoulli_packed_fast` (ChaCha8) | 1.72 µs | optimized threshold loop |
| `bernoulli_packed_simd` (ChaCha8) | 779 ns | SIMD comparison |
| `bernoulli_packed_simd` (Xoshiro) | **398 ns** | fastest: SIMD + fast PRNG |
| `encode_and_popcount` (Xoshiro) | **285 ns** | fused encode+AND+popcount |

### Dense Layer (64 inputs → 32 neurons, L=1024)

| Variant | Time | vs. Python |
|---------|------|------------|
| `forward` (baseline) | 1.22 ms | 2.0× |
| `forward_fast` (packed) | 337 µs | **7.1×** |
| `forward_fused` (encode+AND+pop) | 1.67 ms | 1.4× |
| `forward_prepacked` (pre-encoded) | 54.9 µs | **43.8×** |
| `forward_batch` (100 samples) | 13.7 ms | 17.6× per sample |

### PRNG Fill (1,024 bytes)

| Generator | Time | Throughput |
|-----------|------|------------|
| ChaCha8 | 320 ns | 3.13 GB/s |
| Xoshiro256++ | 191 ns | 5.24 GB/s |

### Domain-Specific

| Operation | Time |
|-----------|------|
| Kuramoto solver (100 osc, 1000 steps) | 199 ms |
| Stochastic attention (10×16 → 20×32) | 138 µs |
| Graph layer (20 nodes, 8 features) | 253 µs |

---

## 8. v2 (Python) vs v3 (Rust) Speedup

SIMD tier: avx512-vpopcntdq. The v3 engine wraps Rust via PyO3.

| Operation | v2 (ms) | v3 (ms) | Speedup |
|-----------|---------|---------|---------|
| pack_bitstream (1M bits) | 8.26 | 52.66 | 0.2× |
| popcount (1M bits) | 0.12 | 0.44 | 0.3× |
| LIF neuron (10K steps) | 8.58 | 4.48 | 1.9× |
| Dense forward (16→8, L=1024) | 0.49 | 0.18 | 2.7× |
| Dense forward (64→32, L=1024) | 4.48 | 4.05 | 1.1× |
| Dense forward (128→64, L=1024) | 8.02 | 1.10 | **7.3×** |
| Attention (10×16 → 20×32) | 0.03 | 0.28 | 0.1× |
| Attention (50×32 → 100×64) | 0.10 | 2.19 | 0.0× |

**Geometric mean speedup: 0.5×** — across all operations, the Rust FFI path is
slower than pure Python on average. PyO3 call overhead (argument marshalling,
GIL release/acquire) adds ~50–200 µs per invocation, which dominates when the
payload is small.

The Rust engine amortises FFI cost above ~64K bits per call. On payloads >1M
bits the SIMD kernel wins decisively (Dense 128→64 at 7.3×). For small
networks (<64 neurons), pure Python is faster. The Rust engine targets
large-payload inference (>=128 neurons, L>=1024).

The pure-Rust Criterion numbers in Section 7 show true engine throughput
without FFI overhead.

---

## 9. NeuroBench-Aligned Metrics

Aligned with the NeuroBench methodology (Yik et al., 2023; arXiv:2304.04640).

| Model | Neurons | SynOps | Act. Sparsity | Latency (µs) | Throughput (MOP/s) | Memory (B) |
|-------|--------:|-------:|--------------:|-------------:|-------------------:|-----------:|
| SCDenseLayer(8×4, L=256) | 4 | 409,600 | 0.00 | 1,293 | 6.3 | 256 |
| SCDenseLayer(16×8, L=512) | 8 | 1,966,080 | 0.00 | 2,446 | 26.8 | 1,024 |
| VectorizedSCLayer(16×8, L=512) | 8 | 3,276,800 | 0.00 | 348 | 188.1 | 1,024 |
| VectorizedSCLayer(64×32, L=1024) | 32 | 41,943,040 | 0.00 | 2,476 | **847.0** | 16,384 |

Activation sparsity is 0.00 because SC outputs are graded probabilities, not
binary spikes — every neuron produces a non-zero output on every step.

---

## 10. SNN Comparison: Brunel Balanced Network

### 4-Variant Translator Benchmark

1000 neurons (800E/200I), conn_prob=0.1, adapted params (weight_exc=5.0 mV,
external_rate=200 Hz), 1000 ms simulation. Delta-PSC semantics: synaptic
events applied as instantaneous voltage jumps (v += w), matching Brian2's
`on_pre="v_post += w"`.

| Variant | Spikes | Rate (Hz) | Brian2 Ratio | Wall (s) |
|---------|-------:|----------:|-------------:|---------:|
| Brian2 reference | 1,057,908 | 1057.9 | 1.00 | 1.11 |
| V1 StochasticLIF | 1,725,955 | 1726.0 | 1.63 | 30.23 |
| V2 RateMatched | N/A | 0.049 (prob) | — | 51.81 |
| V3 FixedPoint Q8.8 | 1,722,195 | 1722.2 | 1.63 | 15.41 |
| V4 Hybrid SC+LIF | 1,888,351 | 1888.4 | 1.78 | 46.23 |

#### Variant descriptions

- **V1 StochasticLIF**: Bug-fixed delta-PSC wiring. Previous benchmark passed
  input through `R * I * dt` (diluted by dt=0.1) and omitted `v_reset`. Fixed:
  synaptic events as `neuron.v += weight`, Poisson drive as voltage kicks,
  `v_reset=10.0` passed correctly.
- **V2 RateMatched**: VectorizedSCLayer in probability domain. Weights mapped
  to `p = w / v_threshold`. 100-neuron subset, bitstream_length=1024. Not
  spike-comparable; mean output probability = 0.0488.
- **V3 FixedPoint Q8.8**: Hardware-faithful FixedPointLIFNeuron. Params mapped
  to Q8.8 integers (scale=256). Rate 1.63x Brian2 (higher due to different noise model).
- **V4 Hybrid SC+LIF**: BitstreamSynapse AND gates → popcount → voltage →
  StochasticLIFNeuron. Higher rate due to stochastic amplification in the
  bitstream encoding.

#### Historical note (v3.9.0, resolved)

Prior to v3.10.0, three wiring bugs prevented the Brunel network
from firing. All three were fixed in v3.10.0:
1. `v_reset` never passed (defaulted to 0.0 instead of 10.0)
2. Delta-PSC diluted through `R * I * dt` instead of direct `v += w`
3. Poisson drive fed as steady current instead of voltage kicks

### 10b. 20-Variant Brunel Translator Suite

Adapted Brunel parameters (weight_exc=5.0, ext_rate=200 Hz), 1000 neurons,
1000 ms simulation. Brian2 2.10.1 reference: 748,777 spikes, 748.8 Hz.

| # | Variant | Spikes | Rate (Hz) | Brian2 Ratio | Wall (s) | Note |
|---|---------|-------:|----------:|-------------:|---------:|------|
| — | Brian2 reference | 748,777 | 748.8 | 1.00 | 1.60 | |
| V1 | StochasticLIF | 1,725,955 | 1726.0 | 2.31 | 49.33 | delta-PSC baseline |
| V2 | RateMatched | — | 0.0488 (prob) | — | 80.98 | probability domain |
| V3 | FixedPoint Q8.8 | 1,722,195 | 1722.2 | 2.30 | 20.79 | hardware-faithful |
| V4 | Hybrid SC+LIF | 1,571,994 | 1572.0 | 2.10 | 42.46 | bitstream synapse |
| V5 | Izhikevich | 15,331 | 15.3 | 0.02 | 11.49 | burst dynamics |
| V6 | Homeostatic LIF | 1,727,113 | 1727.1 | 2.31 | 39.36 | adaptive threshold |
| V7 | Noisy LIF | 1,714,361 | 1714.4 | 2.29 | 44.62 | noise_std=1.0 |
| V8 | Refractory LIF | 114,317 | 114.3 | 0.15 | 26.56 | 5-step refractory |
| V9 | Post-kick LIF | 1,671,636 | 1671.6 | 2.23 | 36.16 | Brian2 timing |
| V10 | Exact-leak LIF | 1,713,399 | 1713.4 | 2.29 | 32.78 | exp(-dt/tau) |
| V11 | Q16.12 FixedPoint | 464,644 | 464.6 | 0.62 | 18.19 | 32-bit, 12 frac |
| V12 | STDP LIF | 1,689,552 | 1689.6 | 2.26 | 758.21 | 2000 STDP synapses |
| V13 | DotProduct LIF | 497,647 | 9952.9 | — | 261.40 | n=50, bl=256 |
| V14 | Sobol bitstream | 780,390 | 780.4 | 1.04 | 220.46 | low-discrepancy |
| V15 | JAX vectorized | — | — | — | — | skipped: JAX not installed |
| V16 | Recurrent reservoir | — | 0.9997 (prob) | — | 16.21 | probability domain |
| V17 | Memristive defects | — | 48.7 | — | 51.62 | stuck=1%, var=5% |
| V18 | Numba JIT | 1,685,521 | 1685.5 | 2.25 | **5.20** | **9.5× vs V1** |
| V19 | PyTorch CUDA | 1,725,955 | 1726.0 | 2.31 | **5.70** | GTX 1060 6GB |
| V20 | Vectorized NumPy | 1,725,955 | 1726.0 | 2.31 | **10.27** | batch update |
| V21 | Sparse Numba (CSR) | 1,685,521 | 1685.5 | 2.25 | **0.49** | 10% connectivity |

#### Acceleration comparison (1000 neurons, 1000 ms)

| Backend | Wall (s) | Speedup vs V1 |
|---------|-------:|------:|
| V1 per-neuron Python | 49.33 | 1.0× |
| V20 vectorized NumPy | 10.27 | 4.8× |
| V18 Numba JIT | 5.20 | 9.5× |
| V19 PyTorch CUDA (GTX 1060) | 5.70 | 8.7× |
| V21 Sparse Numba (CSR) | 0.49 | **100.7×** |
| Brian2 (Cython) | 1.60 | 30.8× |

#### 10K neuron scaling

| Backend | Wall (s) | Memory |
|---------|-------:|--------|
| V18 Numba JIT (dense) | 15.3 | 800 MB (N²×8) |
| V21 Sparse Numba (CSR) | 22.6 | 80 MB (10% nnz) |
| Brian2 (C++ codegen) | 9.6 | sparse (internal) |

At 10K, Brian2's compiled C++ sparse codegen wins. V21 CSR reduces memory 10×
but scattered index access prevents SIMD vectorization. The Rust SIMD CSR
engine (planned) targets this gap.

#### Variant notes

- **V5 Izhikevich**: Low spike rate expected — Izhikevich dynamics (quadratic
  nonlinearity, v range -65 to +30) respond differently to delta-PSC drive.
  Tonic baseline current of 5.0 added for sub-threshold depolarization.
- **V8 Refractory**: 5-step (0.5 ms) dead time reduces max firing rate to
  ~2000 Hz, cutting observed rate by 15×.
- **V11 Q16.12**: Higher precision fixed-point produces fewer spikes than Q8.8
  due to more accurate leak computation (less rounding-induced depolarization).
- **V12 STDP**: Online weight learning with 2000 STDP synapses. 15× slower
  due to per-synapse process_step() calls.
- **V14 Sobol**: Low-discrepancy bitstream achieves 1.04× Brian2 ratio — closest
  match to reference among all spiking variants.
- **V18/V19/V20**: Acceleration variants show 5–10× speedup over per-neuron
  Python loop. Numba JIT and PyTorch CUDA achieve similar wall times on this
  workload (1000 neurons); GPU advantage grows with N.
- **V21 Sparse Numba**: scipy.sparse CSR connectivity. At 1K (10% connectivity):
  100× faster than V1, 3× faster than V18 dense. At 10K: 1.5× slower than V18
  due to scattered CSR index access, but uses 10× less memory (80 MB vs 800 MB).

---

## 11. Advanced Module Performance

| Module | Configuration | Latency (100 runs) | Per-run | Key metric |
|--------|---------------|--------------------:|--------:|------------|
| Quantum-Classical Hybrid | 64 qubits, L=1024 | 76.8 ms | 0.77 ms | cos²(θ/2) error < 0.03 |
| Event-Based GNN | 100 nodes, 5% density | 6.6 ms | 0.07 ms | 17× sparse reduction |
| Stochastic Transformer | d=64, 4 heads, L=512 | 1,691 ms | 16.9 ms | 196× energy vs FP32 MAC |
| BCI Decoder | 64 ch, 1s signal | 53.1 ms | 0.53 ms | Native bitstream encoding |
| DVS Input Layer | 128×128, 1000 events | 1,953 ms | 19.5 ms | 492× data reduction |
| Chaotic RNG | 100K samples | 13.5 ms | — | 7.42 Msample/s |
| Predictive World Model | 32-dim state, 50-step | 34.5 ms | 0.34 ms | 1000× sample efficiency |

---

## 12. FPGA Resource Utilization

Synthesis tooling (`tools/yosys_synth.py`) targets Xilinx 7-series via Yosys
`synth_xilinx`. Yosys is not installed on this machine; run when available:

```bash
python tools/yosys_synth.py --json benchmarks/results/yosys_synth.json --markdown
```

CI runs this command with `--allow-skips` so timeout-limited hosted runners
still publish `benchmarks/results/yosys_synth.json` as evidence. A skipped
module is not a hardware timing claim; it records that the bounded CI runner
could not complete that module inside the configured synthesis timeout. Local
or release-grade FPGA evidence should rerun without `--allow-skips` on an
isolated synthesis host.

Target modules: `sc_bitstream_encoder`, `sc_lif_neuron`, `sc_bitstream_synapse`,
`sc_dotproduct_to_current`, `sc_firing_rate_bank`, `sc_dense_layer_core`,
`sc_neurocore_top`.

Estimated: `sc_bitstream_encoder` < 100 LUTs (pending Yosys validation).

---

## 13. Bitstream Length Scaling (32x16 Dense)

Fixed network: 32 inputs, 16 neurons. Mean of 5 runs per length.
Expected: roughly linear scaling (2x L = 2x time).

| L | Mean Time (ms) | Throughput (Mbit/s) |
|--:|---------------:|--------------------:|
| 128 | 0.43 | 151 |
| 256 | 0.66 | 197 |
| 512 | 1.05 | 250 |
| 1024 | 1.14 | 459 |
| 2048 | 1.36 | 773 |
| 4096 | 4.22 | 497 |

Scaling is sub-linear up to L=2048 due to NumPy vectorization amortizing
fixed overhead. At L=4096, packed array allocation begins to dominate.

---

## 14. Memory Footprint (L=1024)

Peak allocation measured via `tracemalloc` (includes layer construction
and one forward pass). Weight matrix size is the float64 weight array only.

| Config | Weight Matrix (MB) | Peak Alloc (MB) | Forward Time (ms) |
|--------|-------------------:|----------------:|-------------------:|
| 32x16 (tiny) | 0.004 | 4.63 | 3.1 |
| 64x32 (small) | 0.016 | 18.33 | 7.5 |
| 128x64 (medium) | 0.062 | 73.13 | 13.2 |
| 256x128 (large) | 0.250 | 292.31 | 26.2 |

Peak allocation scales as O(N_neurons * N_inputs * L / 8) bytes for the
packed bitstream arrays, which dominate the weight matrix by ~1000x.

---

## 15. Reproducing

```bash
# Python benchmark suite (quick ~15s, full ~120s)
python benchmarks/benchmark_suite.py --full --markdown

# Rust Criterion benchmarks (~5 min)
cargo bench --manifest-path engine/Cargo.toml

# v2 vs v3 comparison (requires Rust wheel)
PYTHONPATH=src python benchmarks/bench_v2_vs_v3.py

# NeuroBench-aligned metrics
python benchmarks/neurobench_harness.py --json benchmarks/results/neurobench.json --markdown

# SNN comparison — 20 variants (requires brian2: pip install brian2)
python benchmarks/snn_comparison.py --all --adapted --sim-ms 1000 \
    --json benchmarks/results/snn_translator_20v.json --markdown

# Advanced modules
python benchmarks/benchmark_advanced_modules.py

# FPGA synthesis (requires yosys in PATH)
python tools/yosys_synth.py --json benchmarks/results/yosys_synth.json --markdown

# CI artifact mode: record timeout skips without treating hosted-runner
# synthesis incompletion as a design failure.
python tools/yosys_synth.py --json benchmarks/results/yosys_synth.json --markdown --allow-skips
```

---

## 12. snnTorch Head-to-Head Comparison

**Artifact:** `benchmarks/results/snntorch_vs_sc_microbench.json`

Three-way comparison: SC-NeuroCore (NumPy), SC-NeuroCore (Rust SIMD), snnTorch 0.9.4.

| Test | SC NumPy (us/step) | SC Rust SIMD (us/step) | snnTorch (us/step) |
|------|-------------------|----------------------|-------------------|
| Single neuron (1000 steps) | **3.7** | — | 876 |
| Dense 100->50 (500 steps) | 2,280 | **1,059** | 1,103 |
| Scale 500->500 (100 steps) | 158,741 | **17,473** | 35,998 |
| Scale 1000->1000 (50 steps) | 602,730 | 28,882 | **9,421** |

**Paradigm difference:** SC-NeuroCore performs bit-true stochastic computation
(uint64 popcount on packed bitstreams, L=256-512 bits per value). snnTorch does
float32 matrix multiply. SC-NeuroCore is hardware-faithful (maps directly to
Verilog RTL); snnTorch is GPU-optimized but not synthesizable.

- At small scale (1-100 neurons), SC-NeuroCore's zero-overhead Python step
  is 237x faster than snnTorch's PyTorch dispatch overhead.
- At medium scale (500 neurons), Rust SIMD engine is 2x faster than snnTorch.
- At large scale (1000+), snnTorch's O(n^2) float matmul beats bitstream
  packing at O(n^2 * L).
- Rust engine provides 9-21x speedup over Python SC at all scales.

```bash
python benchmarks/snntorch_vs_sc_microbench.py --runs 5 --scales 100 500 1000
```

---

## ISI codec Python and Rust timing

Each comparison measures both installed backends processing the same rasters
and producing identical packets. These measurements started on 2026-12-10
UTC. The source and wheel hashes, paired samples and hardware profile are in
`benchmarks/results/isi_codec_backends.json`. Raw reports use schema version 3
and record the sample-grid conversion under `rasterisation`.
The [installed-wheel catalogue comparison](#installed-codec-catalogue)
also measures whole-catalogue round trips on Linux.

The MSI GS73 Stealth 8RE has an Intel Core i7-8750H and
31.2 GiB of visible RAM. The comparison ran on
Ubuntu 24.04.5 LTS with kernel 7.0.0-44-generic and Cooler Boost enabled.
It used CPython 3.12.16, NumPy 2.5.4 and a native
wheel built with Rust 1.100.1. Both backends used logical CPU
4 with sibling 10, with the numerical libraries set to
one thread. Linux CPU counters and reaped process CPU time estimate
that other activity on the physical core reached 16.4% of one logical CPU.

Each warm timing is the median of sums of resident per-recording calls.
The SHD runs use seven repetitions and the synthetic runs use 63.
The speedup is the median of paired Python/Rust round-trip ratios.
The JSON contains paired quartiles and five independent fresh-interpreter
samples per backend for a representative recording.

| Input | Entropy | Timing precision | Hardware | Python encode / decode / round trip (ms) | Rust encode / decode / round trip (ms) | Paired round-trip speedup |
|---|---|---:|---|---:|---:|---:|
| SHD | auto | 1 | MSI Linux | 11763.659 / 12547.075 / 24288.398 | 1129.018 / 146.180 / 1193.552 | 20.27× |
| SHD | auto | 5 | MSI Linux | 9920.651 / 11533.809 / 21433.303 | 1110.151 / 117.502 / 1160.681 | 18.47× |
| SHD | huffman | 1 | MSI Linux | 11179.630 / 27206.500 / 38293.072 | 2263.637 / 2283.904 / 4454.566 | 8.61× |
| SHD | huffman | 5 | MSI Linux | 8431.118 / 18420.292 / 26796.411 | 2058.023 / 1392.039 / 3377.725 | 7.94× |
| SHD | varint | 1 | MSI Linux | 11737.281 / 12464.418 / 24200.328 | 1132.541 / 146.788 / 1193.460 | 20.26× |
| SHD | varint | 5 | MSI Linux | 9926.579 / 11598.388 / 21504.178 | 1110.647 / 117.526 / 1162.333 | 18.53× |
| Synthetic | auto | 1 | MSI Linux | 8.923 / 24.680 / 34.203 | 2.121 / 2.065 / 4.144 | 8.18× |
| Synthetic | auto | 5 | MSI Linux | 5.396 / 9.784 / 15.184 | 1.498 / 0.640 / 2.113 | 7.21× |
| Synthetic | huffman | 1 | MSI Linux | 9.496 / 31.075 / 40.628 | 2.476 / 2.900 / 5.301 | 7.63× |
| Synthetic | huffman | 5 | MSI Linux | 5.385 / 14.657 / 20.018 | 1.805 / 1.259 / 2.998 | 6.69× |
| Synthetic | varint | 1 | MSI Linux | 11.140 / 13.587 / 24.783 | 0.865 / 0.176 / 0.995 | 25.00× |
| Synthetic | varint | 5 | MSI Linux | 7.073 / 8.556 / 15.597 | 0.879 / 0.093 / 0.940 | 16.78× |

The JSON records peak memory charged to each benchmark worker's cgroup, in bytes. This covers the paired Python and Rust run, including its fresh-interpreter subprocesses. Cold samples' `peak_rss_bytes` values are diagnostic because the Linux high-water mark can include the launcher's memory before executing the child interpreter.

Synthetic inputs cover sparse, dense and bursting rasters. The recorded
cohort uses all 2,264 Spiking Heidelberg Digits test recordings from Cramer,
Stradmann, Schemmel and Zenke under CC BY 4.0. The harness bins events at one
millisecond across 700 channels and coalesces events in the same channel and
bin. At precision five, 3,761 raster events
fall in incomplete blocks and 693,674
merge with another event in the same channel and bin, leaving
17,934,027 reconstructed events out of
18,631,462. Direct grouping of the HDF5 events
independently checks the decoded hashes. Automatic selection produces the same
packet as the selected explicit encoder. [Dataset](https://zenkelab.org/resources/spiking-heidelberg-datasets-shd/).

To reproduce the table, install both wheels and use one logical CPU on an
otherwise idle physical core for both backends. Set `cpu` to the logical CPU
for the measured host. The MSI run used CPU 4 and monitored sibling CPU 10.
Verify the uncompressed test split against the SHA-256 in the benchmark
record before starting the SHD runs.

```sh
cpu=4
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1
export BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

for entropy in varint huffman auto; do
  for precision in 1 5; do
    taskset -c "$cpu" python benchmarks/bench_isi_codec.py \
      --entropy "$entropy" --precision "$precision" --warmups 2 \
      --repetitions 63 --cold-repetitions 5 \
      --output "synthetic-$entropy-precision-$precision.json"
  done
done

for entropy in varint huffman auto; do
  for precision in 1 5; do
    taskset -c "$cpu" python benchmarks/bench_isi_codec.py \
      --shd shd_test.h5 --entropy "$entropy" --precision "$precision" \
      --warmups 2 --repetitions 7 --cold-repetitions 5 \
      --output "shd-$entropy-precision-$precision.json"
  done
done
```

---

## Predictive codec Python and Rust timing

The paired comparison ran on 2026-12-10 UTC on an MSI GS73 Stealth 8RE
with an Intel(R) Core(TM) i7-8750H CPU @ 2.20GHz and 31.2 GiB of visible RAM.
The host ran Ubuntu 24.04.5 LTS with kernel 7.0.0-44-generic and
Cooler Boost enabled. The installed wheels used CPython 3.12.16,
NumPy 2.5.4 and Rust 1.100.1. Both backends ran on logical
CPU 4 with sibling 10 and one thread per numerical library.
Other activity on the measured physical core reached an estimated
18.6% of one logical CPU.
[Measured samples and provenance](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/results/predictive_codec_backends.json).

The synthetic cohort contains four deterministic sparse, dense and bursting
rasters. The recorded input is SHD test recording 0, rasterised to 731 × 700
at one millisecond per row. Precision 1 retains the original raster.
Precision 2 bins pairs of rows, discards the incomplete tail, and returns
the original-sized raster with the remaining rows set to zero. Both backends
produced identical packets and cross-decoded to the expected output.

Each reported latency is the median of five resident timings after one warmup.
The timings sum the four recordings within each synthetic trial. The paired
speedup is the median of the trialwise Python time divided by Rust time.
The World Model path uses NumPy for probabilities and native weight updates
and ISI in the Rust path.

### Lossless timing at precision 1

| Predictor | Input | Python encode / decode / round trip (ms) | Rust encode / decode / round trip (ms) | Paired round-trip speedup |
|---|---|---:|---:|---:|
| EMA | Synthetic | 56.308 / 64.052 / 121.762 | 3.885 / 2.772 / 6.573 | 18.52× |
| EMA | SHD recording 0 | 10.880 / 10.228 / 21.517 | 1.804 / 0.556 / 2.322 | 9.13× |
| LFSR | Synthetic | 876.073 / 891.731 / 1795.911 | 5.016 / 3.075 / 7.831 | 230.07× |
| LFSR | SHD recording 0 | 664.710 / 667.289 / 1329.174 | 2.592 / 0.812 / 3.246 | 407.58× |
| Context | Synthetic | 527.805 / 542.265 / 1076.512 | 17.372 / 16.772 / 33.896 | 31.51× |
| Context | SHD recording 0 | 414.415 / 418.770 / 830.422 | 14.968 / 14.462 / 29.647 | 28.01× |
| World Model | Synthetic | 889.048 / 925.882 / 1829.364 | 386.402 / 376.466 / 766.623 | 2.36× |
| World Model | SHD recording 0 | 6802.962 / 6836.751 / 13640.235 | 2667.740 / 2639.085 / 5296.241 | 2.58× |

### Quantised timing at precision 2

| Predictor | Input | Python encode / decode / round trip (ms) | Rust encode / decode / round trip (ms) | Paired round-trip speedup |
|---|---|---:|---:|---:|
| EMA | Synthetic | 33.511 / 37.039 / 70.337 | 3.536 / 1.852 / 5.239 | 13.14× |
| EMA | SHD recording 0 | 8.176 / 14.929 / 23.450 | 1.998 / 1.371 / 3.335 | 7.19× |
| LFSR | Synthetic | 451.589 / 453.258 / 889.193 | 3.911 / 1.999 / 5.850 | 152.28× |
| LFSR | SHD recording 0 | 341.615 / 340.053 / 686.977 | 2.370 / 1.468 / 3.861 | 177.95× |
| Context | Synthetic | 275.076 / 283.781 / 553.931 | 10.671 / 9.626 / 20.095 | 27.58× |
| Context | SHD recording 0 | 214.425 / 225.544 / 418.504 | 9.204 / 8.689 / 17.807 | 23.50× |
| World Model | Synthetic | 436.621 / 435.089 / 855.687 | 199.119 / 187.814 / 383.862 | 2.24× |
| World Model | SHD recording 0 | 3399.728 / 3457.995 / 6870.453 | 1381.501 / 1381.803 / 2741.706 | 2.51× |

The benchmark record includes raw encode, decode and round-trip samples,
packet sizes, hashes and five fresh-interpreter samples per backend.
On Linux, the cold process peak resident memory comes from its `VmHWM`.
Each worker cgroup peak covers the complete paired run including its child
processes. The earlier Windows timings are retained against their original
inputs. [Windows reference](https://github.com/anulum/sc-neurocore/blob/0f67e577b5f2252390aef27bbe1cf7aee9ff30c8/benchmarks/results/predictive_codec_backends.json).

Install both wheels and use the same isolated logical CPU for both backends.
Set `cpu` to an available logical CPU on the measured host. The recorded
profile above identifies the wheel and dataset hashes.

```sh
cpu=4
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1
export BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

for predictor in ema lfsr context world_model; do
  for precision in 1 2; do
    taskset -c "$cpu" python benchmarks/bench_predictive_codec.py compare \
      --predictor "$predictor" --precision "$precision" --warmups 1 \
      --repetitions 5 --cold-repetitions 5 --host-profile isolated \
      --output "synthetic-$predictor-precision-$precision.json"
    taskset -c "$cpu" python benchmarks/bench_predictive_codec.py compare \
      --shd shd_test.h5 --recording 0 --predictor "$predictor" \
      --precision "$precision" --warmups 1 --repetitions 5 \
      --cold-repetitions 5 --host-profile isolated \
      --output "shd-$predictor-precision-$precision.json"
  done
done
```

## Inter-channel delta codec in Python and Rust

Measured on 2026-12-10 UTC on an MSI GS73 Stealth 8RE with an Intel Core
i7-8750H, 31.18 GiB visible RAM and Ubuntu 24.04.5 LTS, kernel
`7.0.0-44-generic`. Both backends used CPython 3.12.16, NumPy
2.5.4 and logical CPU 4 on the core shared with logical CPU 10.
Numerical runtimes used one thread with Cooler Boost on and the
`powersave` governor. The release wheel used Rust 1.100.1.
Linux per-core ticks and measured workload CPU time put unrelated activity
at up to 12.6% of one logical CPU.

The tables report the median of nine resident encode–decode round trips
after two warmups. The Python/Rust column uses the median of the nine
paired delta ratios. Group sizes 1, 8 and 256 run on four deterministic
synthetic rasters and Spiking Heidelberg Digits (SHD) test recording 0.
The recorded raster uses 731 time bins at 1 ms and 700 channels. ISI uses
the same input and automatic entropy selection. Packet sizes include the
entire header and framed body.
[SHD dataset and licence](https://zenkelab.org/resources/spiking-heidelberg-datasets-shd/).

### Lossless packets

| Input | Group size | Delta (B) | ISI (B) | Delta Python (ms) | Delta Rust (ms) | ISI Python (ms) | ISI Rust (ms) | Delta Python / Rust |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Sparse short | 1 | 34 | 18 | 0.141 | 0.007 | 0.045 | 0.004 | 21.01× |
| Sparse long | 1 | 5807 | 5735 | 11.730 | 2.411 | 5.113 | 0.471 | 4.86× |
| Dense | 1 | 7668 | 7596 | 23.316 | 3.246 | 21.913 | 2.999 | 7.18× |
| Correlated bursts | 1 | 2690 | 2618 | 6.908 | 0.936 | 5.672 | 0.689 | 7.45× |
| Sparse short | 8 | 54 | 18 | 0.205 | 0.013 | 0.085 | 0.007 | 16.60× |
| Sparse long | 8 | 9674 | 5735 | 12.754 | 1.661 | 5.353 | 0.481 | 7.63× |
| Dense | 8 | 8479 | 7596 | 27.328 | 3.928 | 21.861 | 2.968 | 7.08× |
| Correlated bursts | 8 | 1755 | 2618 | 2.354 | 0.233 | 5.643 | 0.677 | 10.07× |
| Sparse short | 256 | 54 | 18 | 0.140 | 0.009 | 0.045 | 0.004 | 14.87× |
| Sparse long | 256 | 10644 | 5735 | 10.526 | 1.462 | 5.081 | 0.466 | 7.18× |
| Dense | 256 | 8480 | 7596 | 26.997 | 3.923 | 21.786 | 2.968 | 6.92× |
| Correlated bursts | 256 | 1338 | 2618 | 1.604 | 0.207 | 5.756 | 0.695 | 7.77× |
| SHD test recording 0 | 1 | 12978 | 12270 | 24.322 | 2.487 | 13.207 | 0.563 | 9.70× |
| SHD test recording 0 | 8 | 12353 | 12270 | 36.823 | 4.682 | 13.462 | 0.569 | 7.82× |
| SHD test recording 0 | 256 | 18065 | 12270 | 48.482 | 6.506 | 13.135 | 0.574 | 7.47× |

Choose group size from the measured packet size and the channel layout.
Group size 1 stores one reference per channel. Larger groups can save
bytes when nearby channels fire together and increase the residual
payload when channels are independent.

### Quantised packets with five samples per bin

The decoder returns complete bins and omits a final partial bin. ISI bins
each channel directly. Delta bins the reference and XOR residual before
reconstruction. The missing and extra event counts compare delta output
with direct ISI binning. The raw result also records occupancy RMSE and
decoded event counts.

| Input | Group size | Delta (B) | ISI (B) | Delta Python (ms) | Delta Rust (ms) | ISI Python (ms) | ISI Rust (ms) | Delta Python / Rust | Missing / extra events |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Sparse short | 1 | 33 | 17 | 0.137 | 0.006 | 0.048 | 0.004 | 22.50× | 0 / 0 |
| Sparse long | 1 | 4282 | 4210 | 8.891 | 1.722 | 4.097 | 0.441 | 5.13× | 0 / 0 |
| Dense | 1 | 1938 | 1866 | 8.365 | 1.344 | 7.378 | 1.181 | 6.19× | 0 / 0 |
| Correlated bursts | 1 | 1489 | 1417 | 4.540 | 0.661 | 3.623 | 0.485 | 6.89× | 0 / 0 |
| Sparse short | 8 | 26 | 17 | 0.092 | 0.007 | 0.049 | 0.004 | 14.23× | 0 / 0 |
| Sparse long | 8 | 8304 | 4210 | 11.034 | 1.382 | 4.129 | 0.440 | 7.99× | 137 / 0 |
| Dense | 8 | 1874 | 1866 | 8.242 | 1.348 | 7.365 | 1.184 | 6.12× | 7778 / 0 |
| Correlated bursts | 8 | 1619 | 1417 | 2.123 | 0.204 | 3.617 | 0.480 | 10.33× | 123 / 0 |
| Sparse short | 256 | 26 | 17 | 0.092 | 0.007 | 0.048 | 0.005 | 13.36× | 0 / 0 |
| Sparse long | 256 | 9148 | 4210 | 9.364 | 1.251 | 4.139 | 0.441 | 7.44× | 176 / 0 |
| Dense | 256 | 1867 | 1866 | 11.622 | 1.670 | 7.861 | 1.196 | 6.13× | 8642 / 0 |
| Correlated bursts | 256 | 1199 | 1417 | 1.437 | 0.176 | 3.610 | 0.472 | 8.22× | 145 / 0 |
| SHD test recording 0 | 1 | 12360 | 11652 | 22.430 | 1.839 | 12.945 | 0.550 | 12.14× | 0 / 0 |
| SHD test recording 0 | 8 | 15202 | 11652 | 19.161 | 1.518 | 11.694 | 0.555 | 12.72× | 2304 / 0 |
| SHD test recording 0 | 256 | 8091 | 11652 | 27.200 | 4.056 | 11.717 | 0.556 | 6.71× | 4868 / 0 |

The benchmark checks Python/Rust packet identity and bidirectional
cross-decoding within each format before and after timing. The raw record
contains individual encode, decode and round-trip samples, a per-worker
cgroup memory peak, and five fresh interpreters per row and backend.
Fresh calls record setup and process wall time as well as the executed
interpreter's Linux resident high-water mark. All 30 rows retain matching
wire and reconstructed-output hashes against the earlier Windows run.
[Linux samples and provenance](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/results/delta_codec_backends.json).
[Historical Windows samples](https://github.com/anulum/sc-neurocore/blob/5652af701064584ff288910345aaad6bffbb95d5/benchmarks/results/delta_codec_backends.json).
[Benchmark reproduction](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/README.md).


## Framed spike rasters in Python and Rust

Measured on 2026-12-10 UTC on an MSI GS73 Stealth 8RE with an Intel(R) Core(TM) i7-8750H CPU @ 2.20GHz,
31.18 GiB visible RAM, Ubuntu 24.04.5 LTS and Linux
`7.0.0-44-generic`. Both backends used CPython 3.12.16, NumPy 2.5.4
and one numerical thread on logical CPU 4, with SMT sibling 10. The
release wheel used Rust 1.100.1. The CPU governor was `powersave`
with Cooler Boost enabled. Unrelated work used at most
9.6% of one logical CPU during
accepted cases.

The deterministic synthetic rasters use a declared acquisition rate of
20 kHz. Frame sizes 8, 20 and 64 represent 0.4, 1.0 and 3.2 ms of input.
Spiking Heidelberg Digits test recording 0 uses 731 × 700 values at one
millisecond per input row. Its windows span 8, 20 and 64 ms. The timing
covers codec computation. Acquisition and transport have separate budgets.
[SHD dataset and licence](https://zenkelab.org/resources/spiking-heidelberg-datasets-shd/).

Each cell with two values gives Python then Rust. Warm latency is the
median of nine alternating calls after two warmups. The complete SSCF
packet counts its header and padded last frame. The bounded pull path
reads 37 rows at a time, emits independent frames and preserves the
actual number of rows in the last frame. Pull throughput counts all
time-by-channel raster values per second.

| Input | Samples per frame | SSCF (B) | Standalone stream (B) | SSCF round trip (ms) | First frame round trip (µs) | Pull round trip (million values/s) |
|---|---:|---:|---:|---:|---:|---:|
| Sparse short | 8 | 38 | 22 | 0.150 / 0.012 | 37.59 / 8.94 | 1.68 / 6.64 |
| Sparse long | 8 | 16365 | 16349 | 30.006 / 1.047 | 62.01 / 14.81 | 12.82 / 52.36 |
| Dense | 8 | 9303 | 9287 | 4.285 / 0.428 | 52.17 / 17.23 | 11.39 / 40.04 |
| Correlated bursts | 8 | 4008 | 3992 | 3.835 / 0.165 | 49.87 / 13.09 | 12.82 / 50.32 |
| Sparse short | 20 | 32 | 14 | 0.136 / 0.011 | 46.19 / 8.39 | 2.53 / 11.03 |
| Sparse long | 20 | 16552 | 16528 | 20.127 / 0.754 | 66.19 / 16.23 | 23.71 / 98.35 |
| Dense | 20 | 10576 | 10462 | 2.842 / 0.384 | 58.52 / 21.99 | 21.80 / 65.81 |
| Correlated bursts | 20 | 6862 | 6846 | 2.730 / 0.141 | 57.81 / 14.97 | 22.30 / 89.75 |
| Sparse short | 64 | 37 | 13 | 0.087 / 0.011 | 40.22 / 9.12 | 5.45 / 17.05 |
| Sparse long | 64 | 28056 | 28040 | 4.572 / 0.622 | 55.52 / 20.99 | 70.40 / 158.03 |
| Dense | 64 | 8400 | 8384 | 0.673 / 0.331 | 52.82 / 33.94 | 65.24 / 95.35 |
| Correlated bursts | 64 | 8040 | 8024 | 0.706 / 0.115 | 52.39 / 18.55 | 61.52 / 144.29 |
| SHD test recording 0 | 8 | 18540 | 18524 | 4.174 / 1.053 | 51.89 / 21.98 | 104.72 / 262.58 |
| SHD test recording 0 | 20 | 22287 | 22262 | 3.065 / 0.826 | 71.60 / 31.53 | 171.91 / 401.81 |
| SHD test recording 0 | 64 | 23968 | 23880 | 1.206 / 0.651 | 87.05 / 65.80 | 437.67 / 560.33 |

The raw result separates encode, decode, whole-packet, first-frame and
pull round trips and keeps their dispersion and paired ratios. It records
five fresh interpreters per backend and row, Linux interpreter RSS and
worker cgroup memory. The harness verifies the complete packet, standalone
frames and every decoded row before and after measurement. All fifteen
input and wire identities match the earlier ML350 capture. The historical
record also includes its Windows packet parity evidence.
[Linux samples and hardware](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/results/raster_stream_backends.json).
[Historical ML350 capture and Windows parity](https://github.com/anulum/sc-neurocore/blob/8d7a6f55046e635611290c47d6890c7f9725a603/benchmarks/results/raster_stream_backends.json).
[Reproduction commands](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/README.md).


## Whole waveform containers

These WFC2 comparisons process all 98,689 rows of the original mono
Neuralink challenge recording and all 9,760 rows of the 64-channel
PhysioNet `S001R01.edf`. Python and the whole-container Rust backend
produced identical packets, cross-decoded each other's packets and
matched the historical packet and reconstruction results.

Each entry is the median of five paired runs with alternating backend
order. Timing includes construction, whole-container encoding and
whole-container decoding. Both installed profiles ran on MSI Linux
with Intel(R) Core(TM) i7-8750H CPU @ 2.20GHz, 31.18 GiB visible
RAM, Linux `7.0.0-44-generic`, CPython 3.12.3,
NumPy 2.5.4 and Rust 1.100.1 in release mode.
The benchmark pinned each profile to one logical CPU on sibling pair
4 / 10, with one Rayon and one numerical thread. The firmware
regulated fan speed automatically. Unrelated CPU
activity averaged 0.8% in the plain
environment and 1.3% in the
compression environment. The environments use the same installed wheels.
The base profile uses zlib. The compression profile installs zstandard
0.25.0 and PyWavelets
1.10.0 and applies symmetric
db4 to the full-mode background.

| Profile | Recording | Mode | Python (ms) | Rust (ms) | Packet bytes | Reconstruction RMSE (ADC units) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| zlib | Mono challenge | `spike` | 18.17 | 0.94 | 45 | — |
| zlib | Mono challenge | `waveform` | 18.26 | 1.13 | 63 | 2,107.79 |
| zlib | Mono challenge | `full` | 74.81 | 2.28 | 3,613 | 333.18 |
| zlib | Mono challenge | `lossless` | 2,419.77 | 9.79 | 53,481 | 0.00 |
| zlib | Mono challenge | `lossless_rice` | 76.93 | 16.71 | 56,453 | 0.00 |
| zlib | 64-channel EEG | `spike` | 133.36 | 5.57 | 347 | — |
| zlib | 64-channel EEG | `waveform` | 136.11 | 7.27 | 3,805 | 54.18 |
| zlib | 64-channel EEG | `full` | 160.56 | 40.84 | 16,630 | 36.01 |
| zlib | 64-channel EEG | `lossless` | 17,186.79 | 60.14 | 476,169 | 0.00 |
| zlib | 64-channel EEG | `lossless_rice` | 397.50 | 114.45 | 489,725 | 0.00 |
| zstd + db4 | Mono challenge | `spike` | 18.05 | 0.95 | 45 | — |
| zstd + db4 | Mono challenge | `waveform` | 17.78 | 1.02 | 63 | 2,107.79 |
| zstd + db4 | Mono challenge | `full` | 78.16 | 2.89 | 3,264 | 333.18 |
| zstd + db4 | Mono challenge | `lossless` | 2,469.41 | 9.63 | 53,481 | 0.00 |
| zstd + db4 | Mono challenge | `lossless_rice` | 75.20 | 16.64 | 56,453 | 0.00 |
| zstd + db4 | 64-channel EEG | `spike` | 131.76 | 5.77 | 347 | — |
| zstd + db4 | 64-channel EEG | `waveform` | 138.73 | 7.15 | 3,711 | 54.18 |
| zstd + db4 | 64-channel EEG | `full` | 159.27 | 26.29 | 14,812 | 36.34 |
| zstd + db4 | 64-channel EEG | `lossless` | 17,142.46 | 59.90 | 476,169 | 0.00 |
| zstd + db4 | 64-channel EEG | `lossless_rice` | 407.18 | 114.74 | 489,725 | 0.00 |

Both lossless modes restored every sample. The detected raster in each
lossy mode matched the same threshold and refractory detector. The
waveform and full modes report deviation from the acquired signal in
ADC units.

[Current measurements and provenance](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/results/waveform_container_backends.json).
[Previous MSI results](https://github.com/anulum/sc-neurocore/blob/a568c6bd19f5f05a140b9b67d8d2bcc40ed9d242/benchmarks/results/waveform_container_backends.json).
[Reproduction commands](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/README.md).
[PhysioNet recording and licence](https://physionet.org/content/eegmmidb/1.0.0/).


## Lossless waveform streaming backends

The benchmark processes all 9,760 time rows of the original digital EEG
in PhysioNet EEGMMIDB 1.0.0 `S001R01.edf` at 160 Hz. Rows with one or
eight channels select the first electrodes. The 64-channel row uses the
complete simultaneous recording. All paths use a 16-bit ADC and
conserve exact packet bytes and decoded samples, including the short
final window. [Recording and licence](https://physionet.org/content/eegmmidb/1.0.0/).

Times are milliseconds for the whole recording, with encoder and decoder
construction, encoding and CPU decoding included. The GPU runs use
Vulkan and include upload and packet readback. Each cell is the median
of five runs with rotated backend order and one numerical thread.
Each measurement constructs a fresh stream inside the benchmark process.
Input parsing and verification run outside the measured interval.

| Host and physical adapter | Channels / groups | Window rows | Python CPU (ms) | Rust CPU (ms) | GPU encode + Rust CPU decode (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| MSI Linux · GeForce GTX 1060 | 1 / 1 | 17 | 303.76 | 4.56 | 310.49 |
| MSI Linux · GeForce GTX 1060 | 8 / 3 | 173 | 1,988.86 | 11.24 | — |
| MSI Linux · GeForce GTX 1060 | 8 / 8 | 173 | 2,228.39 | 15.29 | 411.05 |
| MSI Linux · GeForce GTX 1060 | 64 / 64 | 173 | 17,524.16 | 138.64 | 1,233.34 |

- **MSI Linux · GeForce GTX 1060** used Intel(R) Core(TM) i7-8750H CPU @ 2.20GHz, 31.18 GiB visible RAM, Linux `7.0.0-44-generic`, CPython 3.12.16, NumPy 2.5.4 and NVIDIA 580.196.07. The isolated physical core used logical CPUs 4 / 10. Unrelated work averaged 3.7% of one logical CPU over the run.
- Current release latency is shown for MSI Linux. Historical Linux Radeon, Linux GeForce GTX 1070 Ti and Windows measurements remain available in the linked record.

The profile used installed wheels and a Rust 1.100.1 release
build with the GPU feature enabled. The GPU encoder uses one group per
channel. The eight-channel, three-group case compares the CPU backends.
The result includes setup, encode and decode totals for every repetition,
dispersion, device and source identities, and peak worker memory.

[Current measurements and provenance](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/results/waveform_stream_backends.json).
[Historical Radeon, GeForce and Windows measurements](https://github.com/anulum/sc-neurocore/blob/e604a528bd3783858bb0ac1fd1a031d1def4a2da/benchmarks/results/waveform_stream_backends.json).
[Reproduction commands](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/README.md).


## Address-event packets and localhost UDP

Measured on 2026-12-12 UTC on an MSI GS73 Stealth 8RE with an Intel
Core i7-8750H, 31.18 GiB visible RAM and Linux `7.0.0-44-generic`.
Both installed implementations ran on logical CPU 3 with SMT sibling 9,
one numerical and one Rayon thread, the powersave governor
and automatic fan control. Other CPU activity averaged at most
1.0% of one core across the four runs. The native wheel was built
with Rust 1.100.1 in release mode. The runs used CPython 3.12.3 and NumPy 2.5.4.

The complete packet comparison uses six deterministic rasters and
Spiking Heidelberg Digits test recording 0. The recording has 731
one-millisecond rows and 700 channels. The dense inverted case exercises
AERI silences. The long-gap raster exercises escapes with both settings.
Address width is selected automatically. Each timing is the median of
nine alternating, resident calls after two warmups.
[SHD dataset and license](https://zenkelab.org/resources/spiking-heidelberg-datasets-shd/).

### Complete address-event packets

| Input | Escape bits | Format | Packet (B) | Python round trip (ms) | Rust round trip (ms) | Paired Python / Rust |
|---|---:|---|---:|---:|---:|---:|
| Sparse short | 8 | AERX | 23 | 0.038 | 0.005 | 8.01× |
| Sparse long | 8 | AERX | 12542 | 9.245 | 0.848 | 10.89× |
| Dense | 8 | AERX | 59141 | 35.473 | 0.783 | 45.53× |
| Correlated bursts | 8 | AERX | 9092 | 5.594 | 0.158 | 35.59× |
| Inverted dense | 8 | AERI | 39548 | 23.512 | 0.537 | 44.24× |
| Long timestamp gap | 8 | AERX | 794 | 1.142 | 0.413 | 2.73× |
| Sparse short | 16 | AERX | 23 | 0.039 | 0.005 | 8.89× |
| Sparse long | 16 | AERX | 12542 | 9.391 | 0.871 | 10.81× |
| Dense | 16 | AERX | 59141 | 34.950 | 0.767 | 45.12× |
| Correlated bursts | 16 | AERX | 9092 | 5.689 | 0.162 | 35.11× |
| Inverted dense | 16 | AERI | 39548 | 23.538 | 0.553 | 42.41× |
| Long timestamp gap | 16 | AERX | 26 | 0.913 | 0.409 | 2.24× |
| SHD recording 0 | 8 | AERX | 45109 | 22.107 | 1.090 | 20.22× |
| SHD recording 0 | 16 | AERX | 45109 | 21.712 | 1.069 | 20.74× |

### Localhost UDP

The raw UDP column measures one datagram of active addresses with
the existing sender and strict receiver. The adapter columns time
a small raster region from the first active row, including translation
from and back to the compressed packet. Region size is capped so the
test queues at most eight datagrams. The raw path sends up to one
datagram from the same region. Payload sizes include UDP application
headers and event fields. The artifact lists each region's shape and hash.

| Input | Escape bits | Raw events | Raw UDP (µs) | Adapter events | Adapter datagrams | Adapter payload (B) | Python adapter (µs) | Rust adapter (µs) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Sparse short | 8 | 2 | 21.28 | 2 | 1 | 24 | 98.69 | 60.56 |
| Sparse long | 8 | 16 | 28.91 | 16 | 1 | 136 | 190.61 | 120.64 |
| Dense | 8 | 186 | 105.87 | 420 | 3 | 3384 | 1345.00 | 583.69 |
| Correlated bursts | 8 | 82 | 60.85 | 82 | 1 | 664 | 366.69 | 190.89 |
| Inverted dense | 8 | 186 | 106.18 | 1178 | 7 | 9480 | 1892.37 | 1404.89 |
| Long timestamp gap | 8 | 1 | 21.37 | 1 | 1 | 16 | 150.46 | 115.43 |
| Sparse short | 16 | 2 | 22.26 | 2 | 1 | 24 | 103.40 | 64.56 |
| Sparse long | 16 | 16 | 29.27 | 16 | 1 | 136 | 191.85 | 122.90 |
| Dense | 16 | 186 | 106.05 | 420 | 3 | 3384 | 1315.74 | 577.04 |
| Correlated bursts | 16 | 82 | 61.49 | 82 | 1 | 664 | 363.97 | 190.01 |
| Inverted dense | 16 | 186 | 109.05 | 1178 | 7 | 9480 | 1942.13 | 1406.50 |
| Long timestamp gap | 16 | 1 | 20.68 | 1 | 1 | 16 | 146.91 | 112.42 |
| SHD recording 0 | 8 | 3 | 21.95 | 3 | 1 | 32 | 113.18 | 64.58 |
| SHD recording 0 | 16 | 3 | 21.75 | 3 | 1 | 32 | 112.27 | 63.10 |

The artifact retains the full encode and decode timings, fresh-process
latency and peak RSS, packet hashes and the measured process receipts.
The measurement covers software on localhost.
[Raw artifact](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/results/address_event_backends.json).
[Historical timings and Windows packet parity](https://github.com/anulum/sc-neurocore/blob/a568c6bd19f5f05a140b9b67d8d2bcc40ed9d242/benchmarks/results/address_event_backends.json).
[Benchmark instructions](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/README.md#address-event-packets-and-localhost-udp).

---

## 16. Spike Codec Library (2026-03-25)

Compression ratios for the spike codec library. All codecs lossless.
Measured on (2000 x 64) rasters at various firing rates.

### ISI Codec vs General-Purpose Compressors

Auto entropy selection (varint for sparse, Huffman for dense):

| Firing Rate | ISI (auto) | zlib-9 | lzma | ISI Advantage |
|-------------|-----------|--------|------|---------------|
| 0.1% | **401x** | 359x | 194x | +12% over zlib |
| 1% | **78x** | 65x | 48x | +20% over zlib |
| 5% | **24x** | 19x | 20x | +28% over zlib |
| 10% | **16x** | 12x | 13x | +30% over zlib |
| 30% | **8.8x** | 7.0x | 7.8x | +24% over zlib |

### Context Predictor on Structured Data

Periodic bursting (32ch, 5-spike bursts every 50 steps):

| Predictor | Ratio | Accuracy |
|-----------|-------|----------|
| ISI (no prediction) | 8.6x | — |
| EMA | 8.5x | 90.0% |
| **Context (Markov)** | **25.5x** | 97.8% |

### Realistic SpikeInterface Benchmarks

SpikeInterface ground-truth recordings with physiological ISI distributions:

| Scenario | Channels | Units | Firing Rate | Best Ratio |
|----------|----------|-------|-------------|-----------|
| Neuropixels-like | 96 | 10 | 1-5 Hz | 457x |
| BCI-scale | 256 | 50 | 0.5-3 Hz | 756x |
| High-density | 384 | 100 | 1-10 Hz | 317x |

All above Neuralink 200x target.

### Yosys Synthesis (gate counts)

Generic gate-level synthesis via Yosys 0.63, except the current AER row,
reobserved with Yosys 0.33 on 2026-10-07:

| Verilog Module | Cells | Function |
|---------------|------:|----------|
| `sc_bitstream_encoder.v` | 115 | Stochastic bitstream encoder with an LFSR |
| `sc_cordiv.v` | 2 | Stochastic division |
| `sc_dotproduct_to_current.v` | 448 | AND accumulation + popcount |
| `sc_aer_encoder.v` | 1,953 | Corrected AER pending-bit priority encoder (Yosys 0.33) |
| `sc_event_neuron.v` | 2,135 | Event-driven LIF |
| `sc_lif_neuron.v` | 3,134 | Q8.8 fixed-point LIF |

For the default 128-neuron AER encoder, the same-tool source comparison is
1,959 → 1,953 cells and 2,138 → 2,132 wire bits. The optimized netlist emits
128 addresses in 128 service cycles after one capture cycle and passes the
148-case trace; all 186 optimization-equivalence cells are proven. See the
[dated synthesis observations](../hardware/SYNTHESIS_RESULTS.md) and
[source-bound report](https://github.com/anulum/sc-neurocore/blob/main/hdl/reports/yosys_aer_encoder_2026-10-07.json).
Board frequency and energy are outside these generic synthesis observations.

1024-channel codec estimate: ~406K gates, ~0.02 mm^2 at 7nm.

### WaveformCodec: Raw Electrode Compression

The [whole-container WFC2 comparison](#whole-waveform-containers) reports
packet bytes, reconstruction error and Python and Rust processing times
for the complete mono challenge recording and the 64-channel EEG recording.

---

## Notes

- Python benchmarks run in `--full` mode (10x iterations vs quick).
- Rust benchmarks use Criterion defaults (100 samples, 3s warmup).
- v2 vs v3 comparison shows PyO3 FFI overhead for small payloads; Section 7
  reports true Rust throughput without FFI.
- Brian2 installed with numpy 2.4.2 (its requirement); benchmarks run after
  downgrading to numpy 1.26.4 for sc-neurocore compatibility.

## Timing-aware formal framework (2026-06-04)

Artefact: `benchmarks/results/local_python_2026-06-04_timing_formal_framework.json`.

This benchmark exercises the NEU-C.2 timing formal framework across the active polyglot proof surfaces. The run was executed under runtime core isolation with `host_context.cgroup_effective_cpuset=10-11` and `runtime_cpuset_shield_claimed=true`; the workstation load average during the run was `1.96, 2.40, 3.13`. These timings should not be compared against unloaded baselines unless the same isolated-core condition is reproduced.

| Surface | Operation | Result |
| --- | --- | --- |
| SystemVerilog | Dense-layer timing monitors proved through SymbiYosys/cvc5 | pass, `1.476097` s |
| Python | TimingProperty construction and proof orchestration | 16 properties |
| nuXmv | bounded transition-model emission | 16 models, `0.000016258` s, runtime unavailable locally |
| Kind 2 | Lustre bounded-node emission | 16 models, `0.000012825` s, runtime unavailable locally |

Evidence boundary: this is formal proof and model-emitter evidence, not hardware throughput evidence. `hardware_measurement_claimed=false` remains intentional.

## ADC-to-spike quantiser (2026-11-19)

Artefact: `benchmarks/results/local_python_2026-11-19_adc_to_spike_quantiser.json` (earlier baseline retained at `benchmarks/results/local_python_2026-06-04_adc_to_spike_quantiser.json`).

This benchmark exercises the NEU-C.5 ADC-to-spike sensor-ingress contract across the active Python and SystemVerilog surfaces after the signed clamp, arithmetic rounding shift, `abs_q(Q_MIN)` magnitude, and two-instance (`ADC_WIDTH=12` and down-scaled `ADC_WIDTH=6`, `bmc` and `cover` depth 18) formal harness updates. The run executed on a dual-socket `Intel Xeon E5-2640 @ 2.50 GHz` server (24 logical CPUs) pinned via `taskset` to cores `10-11` (`nice 19`) under concurrent load (`load_average = 78.67, 73.15, 70.05`; `benchmark_isolation_mode=non-isolated-shared-host`, `runtime_cpuset_shield_claimed=false`).

| Surface | Operation | Result |
| --- | --- | --- |
| Python | Bit-true ADC decimation and deterministic AER rate-code reference | `14049.745` ns/sample over `409600` samples (`50400` spikes) |
| SystemVerilog | SymbiYosys 0.70 / cvc5 1.1.2 formal proof (`bmc` + `cover`, 2 instances) | pass, `29.711` s |
| SystemVerilog | Yosys 0.70 generic synthesis estimate | `1662` cells, `9.053` s |

The cell counts of the two records are not comparable: the 2026-06-04 record's `7675` cells came from an earlier Yosys. Under the same Yosys 0.70 and `synth -top adc_to_spike_quantiser`, the RTL before the signed clamp, rounding and `abs_q(Q_MIN)` corrections synthesises to `1488` cells, so the corrections add `174` cells (11.7 %).

Evidence boundary: this is non-isolated shared-host contract, formal, and synthesis-estimate evidence. `hardware_measurement_claimed=false` remains intentional until board-level isolated hardware evidence is captured.

## DCLS Q8.8 RTL contract (2026-06-04)

Artefacts: `benchmarks/results/local_python_2026-06-04_dcls_q88.json` and
`benchmarks/results/local_rust_2026-06-04_dcls_q88.json`.

This benchmark exercises the NEU-C.6 DCLS Q8.8 scalar layer contract across
Python, PyTorch, Rust, and SystemVerilog.  The Python/SystemVerilog run used
runtime core isolation with `host_context.cgroup_effective_cpuset=10-11` and
`runtime_cpuset_shield_claimed=true`; load average during the run was
`3.43, 3.66, 3.20`.  The Rust run used the same isolated unit and recorded CPU
affinity `10-11`.

| Surface | Operation | Result |
| --- | --- | --- |
| Python | Bit-true DCLS Q8.8 tent-kernel reference | `6349.497` ns/sample over `409600` samples |
| PyTorch | Quantised deterministic parity reference | 5/5 cases passed, max accumulator diff `0` |
| Rust | Bit-true DCLS Q8.8 reference | `40.184` ns/sample median over `409600` samples x 7 repeats |
| SystemVerilog | SymbiYosys/cvc5 bounded formal check | pass, `1.533` s |
| SystemVerilog | Yosys generic synthesis estimate | `106003` cells, `105.897` s |

Evidence boundary: this is local contract, bounded-formal, and
synthesis-estimate evidence.  `hardware_measurement_claimed=false` remains
intentional.  The Vivado ZU3EG WNS/utilisation contract is gated behind
`MIF_VIVADO_CI=1` and is not claimed until the self-hosted Vivado runner
archives a passing timing summary.

## UltraScale+ target contract (2026-06-04)

This benchmark exercises the NEU-C.1 Zynq UltraScale+ target contract across the
Python Vivado-project generator and Rust SystemVerilog emitter/resource model.
Both runs used runtime core isolation: system/user/init slices were moved off
the benchmark cores, the benchmark ran in `benchmark.slice`, and the raw
artefacts record CPU affinity or cgroup cpuset evidence for CPUs 10-11.

| Surface | Contract | Result |
| --- | --- | --- |
| Python + Vivado Tcl | Manifest validation and deterministic ZU3EG/ZU9EG batch Tcl generation | `122678.065` ns/manifest median over 2 manifests x 2000 iterations x 7 repeats |
| Rust | Target-aware SystemVerilog emission and conservative resource reporting for a 64x32 dense graph | `130835.757` ns/emit median over 2000 iterations x 7 repeats |

The Rust report estimates `2048` DSPs for a one-DSP-per-MAC 64x32 dense graph.
That exceeds the ZU3EG budget of `360`, while the BRAM estimate `2` fits the
budget `216`. This over-budget DSP result is intentional fail-closed evidence:
SC-NeuroCore must not claim that this unfurled graph fits ZU3EG until a folded
or time-multiplexed dense implementation is added and validated.

The generated Tcl and Rust target metadata use the Zynq UltraScale+ `DSP48E2`
primitive baseline. The checked-in XDC files are clock/timing baselines only;
they intentionally avoid `PACKAGE_PIN` and `LOC` constraints until a
board-revision pin manifest is verified.

## UltraScale+ dense folding (2026-06-04)

This benchmark exercises the resource-safe fold plan added after the ZU3EG
target benchmark proved that an unfurled 64x32 dense layer would require 2,048
DSPs. The shared Python and Rust planners use row-group folding: five output
rows are processed per cycle with all 64 input lanes live, using 320 DSPs per
compute cycle and completing the 32 output rows in seven cycles.

| Surface | Contract | Result |
| --- | --- | --- |
| Python + SystemVerilog | Planner parity plus bounded 8x8 HDL elaboration for `sc_dense_folded_q88_core` | `2447.444` ns/plan median over 20000 iterations x 7 repeats; Yosys reports 240 generic cells |
| Rust | `SvTarget::dense_fold_plan(64, 32)` | `6.661` ns/plan median over 20000 iterations x 7 repeats |

Both runs used the runtime cpuset shield on CPUs 10-11. The Yosys evidence is a
bounded parameterised elaboration check, not a Vivado ZU3EG utilisation report.
The folded HDL core implements deterministic Q8.8-weight/Q16.16-MAC dense
execution and is covered by Icarus simulation; it must be selected deliberately
by deployment code and does not silently replace the existing stochastic dense
path.

## Installed codec catalogue

The matched release wheels ran on MSI Linux with Intel(R) Core(TM) i7-8750H CPU @ 2.20GHz,
31.18 GiB visible RAM, Linux
`7.0.0-44-generic`, CPython 3.12.3, NumPy
2.5.4, SciPy 1.18.1 and Rust 1.100.1 in release mode.
The benchmark used one numerical and Rayon thread, logical CPU 4 on
sibling pair 4 / 10, and automatic fan control. Unrelated work averaged
1.1% of one logical CPU across the run.

The raster codecs used a deterministic 1,027-row, three-channel LIF
simulation. Waveform and event codecs used all 98,689 samples of the
mono PCM16 challenge recording at 19,531 Hz. Each entry is the median
of seven alternating runs per backend after warmup. The timed round
trip includes construction, encoding, decoding and output checks.
The Rust column uses the engine through the same public Python entry
points. Both backends used mandatory dependencies.

| Codec | Variant | Workload | Python median (ms) | Rust median (ms) | Encoded bytes |
| --- | --- | --- | ---: | ---: | ---: |
| `isi` | `lossless` | auto | 0.285 | 0.086 | 121 |
| `isi` | `lossless` | varint | 0.242 | 0.059 | 193 |
| `isi` | `lossless` | huffman | 0.282 | 0.086 | 121 |
| `delta` | `lossless` | lossless | 0.566 | 0.120 | 257 |
| `isi` | `lossy` | auto | 0.315 | 0.087 | 120 |
| `isi` | `lossy` | varint | 0.261 | 0.060 | 192 |
| `isi` | `lossy` | huffman | 0.316 | 0.087 | 120 |
| `delta` | `lossy` | lossy | 0.503 | 0.114 | 166 |
| `predictive` | `ema` | lossless | 8.340 | 0.150 | 141 |
| `predictive` | `ema` | lossy | 2.334 | 0.192 | 156 |
| `predictive` | `lfsr` | lossless | 13.226 | 0.163 | 129 |
| `predictive` | `lfsr` | lossy | 4.278 | 0.278 | 144 |
| `predictive` | `context` | lossless | 5.800 | 0.259 | 126 |
| `predictive` | `context` | lossy | 1.722 | 0.220 | 160 |
| `predictive` | `world_model` | lossless | 52.136 | 41.428 | 136 |
| `predictive` | `world_model` | lossy | 13.811 | 10.645 | 179 |
| `streaming` | `lossless` | container | 1.700 | 0.103 | 561 |
| `streaming` | `lossless` | frames | 1.343 | 0.230 | 542 |
| `aer` | `lossless` | events | 0.414 | 0.063 | 563 |
| `aer` | `lossless` | silences | 0.411 | 0.064 | 563 |
| `waveform` | `spike` | spike | 17.997 | 0.939 | 45 |
| `waveform` | `waveform` | waveform | 18.158 | 1.111 | 63 |
| `waveform` | `full` | full | 76.383 | 2.010 | 3,613 |
| `waveform` | `lossless` | lossless | 2,449.437 | 9.843 | 53,481 |
| `waveform` | `lossless_rice` | lossless_rice | 78.607 | 17.434 | 56,453 |
| `lossless_stream` | `lossless` | partial tail | 3,719.868 | 32.668 | 152,141 |
| `spike_events` | `bin` | bin | 241.400 | 2.473 | 2,680 |
| `spike_events` | `sample` | sample | 237.230 | 2.560 | 2,686 |

All 28 cases preserved the historical packet bytes, and the installed
backends decoded each other's packets to the same arrays. Separate
installed runs qualified the base-only and matched wheels on the
recorded and simulated inputs. The synthetic workloads also ran with
the compression extra and an older engine wheel.

[Current raw samples and installation receipts](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/results/installed_codec_backends.json)
include wheel hashes, source digests and per-backend dispersion.
The previous MSI run used Cooler Boost. This run used automatic fan
control. Compare Python and Rust within the same run because cooling
can affect clock speeds.
[Previous MSI measurements](https://github.com/anulum/sc-neurocore/blob/a568c6bd19f5f05a140b9b67d8d2bcc40ed9d242/benchmarks/results/installed_codec_backends.json).
[Reproduction commands](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/README.md#installed-codec-catalogue).

## Recording codec command-line benchmarks

The installed command measured all 18 variants with both backends.
Raster variants used a deterministic 1,027-row, three-channel LIF
recording. Waveform and event variants used the same synthetic
48,000-row, four-channel PCM16 WAV at 24 kHz. Each row reports the
median of five alternating runs per backend. Every packet and decoded
array matched the corresponding historical output.

MSI Linux used Intel(R) Core(TM) i7-8750H CPU @ 2.20GHz, 31.18
GiB visible RAM, Linux `7.0.0-44-generic`, CPython
3.12.3, NumPy 2.5.4 and a Rust 1.100.1
release build. The process used logical CPU 4 on sibling pair 4 / 10
with one BLAS, OpenMP and Rayon thread and automatic fan control.
The sibling CPU was busy 1.0% of the time. The optional PyWavelets and Zstandard
packages were absent.

The timed sections cover the codec calls. File reads, hashing and output
publication are outside the measurement.

| Codec family | Variant | Python encode / decode (ms) | Rust encode / decode (ms) | Payload bytes |
| --- | --- | ---: | ---: | ---: |
| `aer` | `lossless` | 0.133 / 0.249 | 0.024 / 0.007 | 563 |
| `delta` | `lossless` | 0.283 / 0.345 | 0.059 / 0.036 | 277 |
| `delta` | `lossy` | 0.249 / 0.347 | 0.058 / 0.036 | 277 |
| `isi` | `lossless` | 0.132 / 0.141 | 0.036 / 0.014 | 121 |
| `isi` | `lossy` | 0.132 / 0.131 | 0.036 / 0.015 | 121 |
| `lossless_stream` | `lossless` | 3,114.704 / 2,959.041 | 14.356 / 12.508 | 167,436 |
| `predictive` | `ema` | 4.361 / 3.557 | 0.086 / 0.028 | 141 |
| `predictive` | `lfsr` | 6.881 / 6.148 | 0.101 / 0.033 | 129 |
| `predictive` | `context` | 2.882 / 2.754 | 0.138 / 0.080 | 126 |
| `predictive` | `world_model` | 26.220 / 25.408 | 21.024 / 19.191 | 136 |
| `spike_events` | `bin` | 405.954 / 4.015 | 2.478 / 0.129 | 347 |
| `spike_events` | `sample` | 408.171 / 4.149 | 2.511 / 0.151 | 347 |
| `streaming` | `lossless` | 0.569 / 2.282 | 0.037 / 0.011 | 678 |
| `waveform` | `full` | 63.029 / 7.315 | 3.365 / 0.831 | 9,588 |
| `waveform` | `waveform` | 36.711 / 1.109 | 2.086 / 0.502 | 792 |
| `waveform` | `spike` | 37.053 / 0.476 | 1.366 / 0.240 | 576 |
| `waveform` | `lossless` | 3,330.233 / 3,171.529 | 21.250 / 16.128 | 175,927 |
| `waveform` | `lossless_rice` | 274.421 / 19.851 | 32.436 / 5.556 | 186,179 |

The ten raster variants also ran with the equivalent legacy BCI RLE
input. Their packet and decoded digests matched the NumPy input.
The timed sections exclude legacy RLE reading.

Run `sc-neurocore codec benchmark` with `--backend compare`,
`--repetitions 5` and `--frame-rows 4096` for the selected family and
variant. For legacy inputs, supply `--legacy-rle` with the original row
and channel counts. See the
[recording codec commands](../guides/spike_codec_cli.md#measure-both-backends)
for setup.

[Current command-line results](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/results/codec_cli_backends.json) retain per-run
times, input and output digests, wheel and source hashes, hardware
settings and the effective Rust acceleration scope.
[Historical CLI and simulation measurements](https://github.com/anulum/sc-neurocore/blob/a568c6bd19f5f05a140b9b67d8d2bcc40ed9d242/benchmarks/results/codec_cli_backends.json).

To reproduce the full normal and legacy CLI matrix and the seeded
simulation, run the
[benchmark suite](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/README.md#recording-codec-command-line)
against the same installed wheel pair.

## Cold-process codec file workflows

The installed Python and Rust paths ran every normal file variant and all
ten equivalent legacy raster inputs. Each run starts a fresh
`sc-neurocore codec encode` process followed by a fresh
`sc-neurocore codec decode` process. Wall time includes process startup,
loading, encoding or decoding, and atomic file publication. The
filesystem cache follows its normal host state. The measured decoder
writes all available numeric fields to NPZ.

To reproduce the startup cost, use a fresh environment without compiled
Python bytecode in `site-packages`. Export `PYTHONDONTWRITEBYTECODE=1`
before invoking the benchmark so each child compiles the imported Python
modules in memory. Environments with precompiled modules may start faster.
The codec-only table above excludes command startup.

Each backend completed five round trips per case. The first backend
alternated on each repetition. Both produced identical framed packets and
exported arrays. A separate read checked the historical payload and
decoded-field identities. MSI Linux used the Intel(R) Core(TM) i7-8750H CPU @ 2.20GHz,
31.18 GiB of visible RAM
and CPython 3.12.3 with NumPy 2.5.4.
The installed Rust release wheel ran on the same logical CPU 4,
with one numerical and Rayon thread and automatic fan control. The
sibling logical CPU 10 averaged 0.8% activity over the run.

The stage columns show median milliseconds. Each total is the median
of the five paired sums ± the median absolute deviation in milliseconds.
Five samples describe run-to-run variation and cannot establish tail latency.
Peak RSS is the largest observed MiB
across the five encoder and five decoder processes for each backend.
Framed bytes include the recording header, all frame lengths and digest.

| Input | Codec / variant | Python encode / decode (ms) | Rust encode / decode (ms) | Python total (ms) | Rust total (ms) | Python / Rust peak RSS (MiB) | Framed bytes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NPY | `aer` / `lossless` | 1,457.13 / 1,465.79 | 1,453.50 / 1,449.40 | 2,933.54 ± 9.62 | 2,899.09 ± 5.35 | 107.8 / 107.9 | 726 |
| NPY | `delta` / `lossless` | 1,445.01 / 1,465.25 | 1,449.86 / 1,450.89 | 2,915.70 ± 16.52 | 2,898.21 ± 8.60 | 109.0 / 108.3 | 442 |
| NPY | `delta` / `lossy` | 1,461.77 / 1,454.62 | 1,454.11 / 1,455.01 | 2,908.10 ± 8.29 | 2,910.00 ± 24.14 | 108.8 / 108.5 | 439 |
| NPY | `isi` / `lossless` | 1,461.48 / 1,455.98 | 1,457.44 / 1,457.46 | 2,937.55 ± 14.41 | 2,909.78 ± 2.87 | 107.8 / 108.3 | 284 |
| NPY | `isi` / `lossy` | 1,448.80 / 1,452.55 | 1,464.65 / 1,455.12 | 2,901.35 ± 6.59 | 2,927.77 ± 2.51 | 107.8 / 108.4 | 281 |
| PCM16 WAV | `lossless_stream` / `lossless` | 4,588.70 / 4,408.09 | 1,457.63 / 1,479.01 | 8,996.78 ± 53.10 | 2,934.94 ± 14.23 | 114.9 / 108.7 | 167,657 |
| NPY | `predictive` / `ema` | 1,464.42 / 1,469.55 | 1,437.30 / 1,460.50 | 2,952.56 ± 24.09 | 2,901.28 ± 13.52 | 108.5 / 108.0 | 306 |
| NPY | `predictive` / `lfsr` | 1,460.38 / 1,455.29 | 1,457.00 / 1,450.08 | 2,933.45 ± 16.96 | 2,907.87 ± 11.71 | 107.8 / 108.3 | 295 |
| NPY | `predictive` / `context` | 1,465.39 / 1,454.43 | 1,466.12 / 1,448.70 | 2,913.60 ± 4.28 | 2,909.39 ± 5.43 | 107.9 / 107.7 | 295 |
| NPY | `predictive` / `world_model` | 1,479.08 / 1,487.03 | 1,480.52 / 1,473.33 | 2,963.63 ± 6.08 | 2,945.71 ± 10.93 | 108.1 / 109.4 | 309 |
| PCM16 WAV | `spike_events` / `bin` | 1,861.19 / 1,465.47 | 1,453.99 / 1,452.25 | 3,323.16 ± 8.46 | 2,909.70 ± 17.67 | 108.4 / 108.2 | 560 |
| PCM16 WAV | `spike_events` / `sample` | 1,872.61 / 1,449.18 | 1,460.35 / 1,451.32 | 3,319.08 ± 2.71 | 2,914.99 ± 8.16 | 107.9 / 108.5 | 563 |
| NPY | `streaming` / `lossless` | 1,450.39 / 1,453.28 | 1,466.14 / 1,454.83 | 2,903.67 ± 4.68 | 2,904.65 ± 10.26 | 107.9 / 107.9 | 847 |
| PCM16 WAV | `waveform` / `full` | 1,522.06 / 1,464.31 | 1,457.15 / 1,454.91 | 2,989.16 ± 3.47 | 2,911.05 ± 25.94 | 107.3 / 107.7 | 9,798 |
| PCM16 WAV | `waveform` / `waveform` | 1,490.82 / 1,464.49 | 1,468.58 / 1,460.40 | 2,947.02 ± 14.63 | 2,930.55 ± 23.16 | 107.7 / 108.1 | 1,006 |
| PCM16 WAV | `waveform` / `spike` | 1,510.27 / 1,464.74 | 1,460.54 / 1,444.97 | 2,959.41 ± 9.36 | 2,937.29 ± 4.72 | 107.3 / 108.0 | 787 |
| PCM16 WAV | `waveform` / `lossless` | 4,773.94 / 4,607.93 | 1,477.30 / 1,468.84 | 9,379.35 ± 9.33 | 2,953.50 ± 10.65 | 113.9 / 108.8 | 176,141 |
| PCM16 WAV | `waveform` / `lossless_rice` | 1,735.10 / 1,481.15 | 1,487.24 / 1,474.72 | 3,215.82 ± 40.68 | 2,964.02 ± 3.29 | 109.7 / 108.5 | 186,398 |
| Legacy RLE | `aer` / `lossless` | 1,457.62 / 1,452.35 | 1,462.75 / 1,461.85 | 2,913.83 ± 11.52 | 2,917.05 ± 10.41 | 107.4 / 107.3 | 726 |
| Legacy RLE | `delta` / `lossless` | 1,448.06 / 1,460.61 | 1,460.79 / 1,449.42 | 2,918.03 ± 17.77 | 2,922.63 ± 10.14 | 108.6 / 108.1 | 442 |
| Legacy RLE | `delta` / `lossy` | 1,453.50 / 1,462.04 | 1,455.81 / 1,465.23 | 2,905.02 ± 9.38 | 2,929.14 ± 37.33 | 108.2 / 108.2 | 439 |
| Legacy RLE | `isi` / `lossless` | 1,465.25 / 1,453.04 | 1,478.15 / 1,462.07 | 2,921.95 ± 27.84 | 2,940.22 ± 28.21 | 107.8 / 108.1 | 284 |
| Legacy RLE | `isi` / `lossy` | 1,458.64 / 1,455.81 | 1,456.87 / 1,474.52 | 2,917.12 ± 16.56 | 2,921.07 ± 10.91 | 107.8 / 108.2 | 281 |
| Legacy RLE | `predictive` / `ema` | 1,460.55 / 1,449.03 | 1,452.85 / 1,447.97 | 2,933.15 ± 20.61 | 2,893.35 ± 7.47 | 108.5 / 107.9 | 306 |
| Legacy RLE | `predictive` / `lfsr` | 1,463.51 / 1,450.87 | 1,446.41 / 1,451.17 | 2,931.55 ± 1.99 | 2,902.44 ± 6.03 | 108.4 / 108.4 | 295 |
| Legacy RLE | `predictive` / `context` | 1,441.66 / 1,459.02 | 1,467.61 / 1,455.39 | 2,907.69 ± 9.92 | 2,936.66 ± 24.04 | 107.5 / 108.4 | 295 |
| Legacy RLE | `predictive` / `world_model` | 1,488.54 / 1,485.24 | 1,488.78 / 1,476.16 | 2,974.03 ± 6.41 | 2,963.76 ± 13.04 | 108.5 / 109.6 | 309 |
| Legacy RLE | `streaming` / `lossless` | 1,451.91 / 1,453.42 | 1,457.12 / 1,446.18 | 2,922.26 ± 23.49 | 2,904.76 ± 3.79 | 108.0 / 107.8 | 847 |

[Raw samples and provenance](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/results/codec_file_workflows.json)
include wall time and RSS for every command, per-case round-trip
throughput, output hashes and the installed wheel identities. The
file size ratio divides the input file size by the complete framed size.
Throughput divides input bytes or source rows by median round-trip seconds.
Run the command below the linked heading to collect fresh samples. For
each backend, add encode and decode wall times within each repetition
before computing the median total and its absolute deviations.
[Reproduction commands](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/README.md#cold-process-codec-file-workflows).

### Effect of precompiled Python modules

Both backends use the Python command-line entry point. A second run
repeated all 28 inputs after precompiling the same environment. Each
encode and decode still launched a fresh process. Every framed file
and decoded export matched the first run. The sibling CPU was busy
0.7% of the time during the second run.

Each column gives the median of the 28 per-case median round trips.
Each input counts once. The last column counts cases with a lower
median after precompilation. The CPU started at
56 °C in the first run and 94 °C in the second, immediately after
precompilation. Both runs ended at 70 °C. The runs were sequential, so
temperature and filesystem caching could also affect the difference.

| Backend | No precompiled modules (ms) | Precompiled modules (ms) | Cases faster after precompilation |
| --- | ---: | ---: | ---: |
| Python | 2,933.30 | 1,567.90 | 28 / 28 |
| Rust | 2,916.02 | 1,559.49 | 28 / 28 |

For the second run, precompile the dedicated benchmark environment
and repeat the [file workflow commands](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/README.md#cold-process-codec-file-workflows)
with a new output path. Keep `PYTHONDONTWRITEBYTECODE=1` for both runs.

```sh
site_dir=$(python -I -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
python -I -m compileall -q -j 4 "$site_dir"
```

The [file workflow record](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/results/codec_file_workflows.json)
retains the first set of samples in `cases` and the second in
`precompiled_control.cases`, including timings and memory use for
each process.

## Simulation spike recording

On the same MSI, the seeded public simulation produced 10,097 events
in an 8,193-row, 32-channel raster with a quiet tail. Each backend
exported the lossless stream in 101-row frames, verified the descriptor
and decoded to NPY. The five alternating runs per backend include file
writes, hashing and descriptor verification. Packet and decoded array
digests match the retained reference.

| Operation | Python median (ms) | Rust median (ms) |
| --- | ---: | ---: |
| Export and publish | 22.414 | 15.938 |
| Verify descriptor and file | 0.380 | 0.366 |
| Decode and write NPY | 30.168 | 7.606 |
| Complete workflow | 52.826 | 23.977 |

Run the same seeded workload with both wheels installed.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
taskset -c 4 python benchmarks/bench_simulation_spike_recording.py --output simulation-timing.json
```

Choose an available logical CPU and a work volume with room for the
temporary files. The benchmark reports its actual affinity.


## Lossless waveform file baselines

The two inputs are the mono challenge WAV with 98,689 PCM16 samples at
19,531 Hz and the four-channel synthetic WAV with 48,000 rows at 24 kHz.
The runner supplies the same file to every encoder. The four-channel WAV
uses an extensible PCM header with the original interleaved sample order.
Header preparation and decoded-sample verification are outside the timings.

Each encode and decode starts a new process and includes file I/O. The
WFC2 commands write a framed recording with 4,096 rows per frame and
decode to NPY. The external tools restore WAV files. Every method restores
the exact PCM16 values, shape and rate. The compression ratio divides
uncompressed PCM bytes by the entire compressed file size.

MSI Linux used Intel(R) Core(TM) i7-8750H CPU @ 2.20GHz,
31.18 GiB visible RAM, CPython 3.12.16 and the
matching Rust release wheel built with Rust 1.100.1. All codecs used the
same logical CPU 4 of the 4 / 10 physical sibling pair. Cooler Boost was
enabled. Other activity averaged 2.8% of one logical CPU.
Each row is the median of five measured samples after one warmup.

| Input | Method | Settings | File bytes | PCM ratio | Encode / decode (ms) | Encode / decode (PCM MiB/s) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Mono challenge | Framed WFC2 | lossless / python | 57,095 | 3.457× | 1,605.997 / 1,530.646 | 0.12 / 0.12 |
| Mono challenge | Framed WFC2 | lossless / rust | 57,095 | 3.457× | 495.523 / 486.501 | 0.38 / 0.39 |
| Mono challenge | Framed WFC2 | lossless_rice / python | 64,608 | 3.055× | 571.142 / 491.404 | 0.33 / 0.38 |
| Mono challenge | Framed WFC2 | lossless_rice / rust | 64,608 | 3.055× | 500.441 / 486.426 | 0.38 / 0.39 |
| Mono challenge | FLAC | -8, no padding or seek table | 129,075 | 1.529× | 4.163 / 2.398 | 45.21 / 78.49 |
| Mono challenge | WavPack | -hh -x6, lossless | 129,074 | 1.529× | 126.630 / 3.086 | 1.49 / 61.00 |
| Mono challenge | Zstandard | -19, single thread | 79,479 | 2.483× | 71.570 / 2.244 | 2.63 / 83.88 |
| Mono challenge | zlib | level 9, zlib frame | 87,668 | 2.251× | 58.930 / 24.267 | 3.19 / 7.76 |
| Mono challenge | xz | -9e, one thread | 71,028 | 2.779× | 64.312 / 5.076 | 2.93 / 37.08 |
| Four-channel synthetic | Framed WFC2 | lossless / python | 176,141 | 2.180× | 3,514.481 / 3,314.131 | 0.10 / 0.11 |
| Four-channel synthetic | Framed WFC2 | lossless / rust | 176,141 | 2.180× | 518.026 / 500.422 | 0.71 / 0.73 |
| Four-channel synthetic | Framed WFC2 | lossless_rice / python | 186,398 | 2.060× | 765.943 / 519.209 | 0.48 / 0.71 |
| Four-channel synthetic | Framed WFC2 | lossless_rice / rust | 186,398 | 2.060× | 514.143 / 482.726 | 0.71 / 0.76 |
| Four-channel synthetic | FLAC | -8, no padding or seek table | 169,239 | 2.269× | 7.150 / 3.999 | 51.22 / 91.57 |
| Four-channel synthetic | WavPack | -hh -x6, lossless | 170,796 | 2.248× | 536.243 / 9.090 | 0.68 / 40.29 |
| Four-channel synthetic | Zstandard | -19, single thread | 352,147 | 1.090× | 40.950 / 2.511 | 8.94 / 145.85 |
| Four-channel synthetic | zlib | level 9, zlib frame | 352,911 | 1.088× | 33.502 / 23.918 | 10.93 / 15.31 |
| Four-channel synthetic | xz | -9e, one thread | 243,820 | 1.575× | 122.692 / 18.486 | 2.98 / 19.81 |

[Raw runs and provenance](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/results/waveform_lossless_files.json)
include presets, executable and wheel hashes, individual timings and output
digests. [Reproduction commands](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/README.md#lossless-waveform-file-baselines).

## Recorded spike-event streams

Both installed backends read the same ADC samples and produced the same packet
bytes. Each decoded the other's packets to the same events, offsets and integer
band-power values. The mono rows use the entire 98,689-sample challenge file at
19,531 Hz with 20-sample bins. The EEG rows use all 9,760 time rows from 64
simultaneous electrodes at 160 Hz with four-sample bins and 3–35 Hz filters.
Both profiles emit one band-power value per five bins.

MSI ran Linux `7.0.0-44-generic` with an Intel(R) Core(TM) i7-8750H CPU @ 2.20GHz and
31.18 GiB visible RAM, CPython 3.12.3, NumPy 2.5.4
and Rust 1.100.1 in release mode. One logical CPU on physical sibling pair
4 / 10 ran the benchmark, with one Rayon and one numerical-library thread.
The firmware regulated fan speed automatically.
Unrelated activity on the pair averaged 1.4% of one core.
Totals are medians of seven alternating pairs and include setup, detection,
encoding and decoding. Packet p95 measures the encode-to-decode processing
time. Acquisition, buffering and network time are outside the measurement.

| Input | Timing | Rows/packet | Groups | Python total (ms) | Rust total (ms) | Python p95 (ms) | Rust p95 (ms) | Events/s | kbit/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| mono challenge | bin | 782 | 1 | 231.83 | 2.52 | 1.959 | 0.022 | 2.57 | 3.44 |
| mono challenge | sample | 1271 | 1 | 230.64 | 2.26 | 3.206 | 0.032 | 2.57 | 2.80 |
| 64-channel EEG | bin | 7 | 1 | 1,856.93 | 21.58 | 1.723 | 0.019 | 12.11 | 4.41 |
| 64-channel EEG | sample | 11 | 8 | 1,912.24 | 47.05 | 2.536 | 0.057 | 12.11 | 11.00 |

Event rate is the total across channels. Bitrate includes group lengths and
range-coder flushes. The [current record](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/results/spike_event_stream_backends.json)
stores the exact inputs, settings, packet digests, installed wheel hashes
and timing samples. The [previous MSI record](https://github.com/anulum/sc-neurocore/blob/a568c6bd19f5f05a140b9b67d8d2bcc40ed9d242/benchmarks/results/spike_event_stream_backends.json)
preserves the historical measurement.
[Reproduction steps](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/README.md#recorded-spike-event-and-band-power-streams).

## FPGA calibration and compiler benchmarks (2026-11-28)

The compiler reports use measured domains for the ECP5 LFE5U-25F, Zynq-7000
XC7Z020 and Zynq UltraScale+ XCZU3EG. The installed compiler was audited
against 1,247 ECP5 and 878 Zynq outcomes, including expected refusals. The
resource and internal path observations come from toolchain runs out of
context at 100 MHz.

The equation benchmark measures 12 compilation workloads with the installed
native package. It records 11 samples per workload after two warmups. The
compound benchmark measures 144 public Rust compiler workloads with the
default-feature release example. The direct SystemVerilog and CIRCT comparison
covers 10,730 simulation observations. Raw repetitions, output digests and
source digests are in `benchmarks/results/local_python_2026-11-20_fpga_equation_ir.json`
and `benchmarks/results/local_rust_2026-11-20_fpga_compound_ir.json`.
These sample durations describe compiler software on the measured host.
