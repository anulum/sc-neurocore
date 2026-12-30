<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2026 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2026 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->
<!-- Contact: www.anulum.li | protoscience@anulum.li -->
<!-- SC-NeuroCore — Benchmark results and measurement conditions -->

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

On 2026-12-12 the mixed-dense, block-floating, precision-trap and
precision-envelope runs used CPUs `8-9` on a shared Xeon E5-2640 server.
The filenames retain the original campaign date. Use the raw JSON timestamps
and CPU context when comparing measurements. These timings can vary with
host load. The output codes and overflow counts establish numerical parity.

The 2026-07-14 live-control AXI4-Lite/PCIe-MMIO rerun was executed with
process affinity pinned to CPUs `8-9`, and the raw artefact records that the
process affinity matched the requested benchmark cpuset.  The workstation did
not expose kernel-reserved isolated cores to this user session, so these numbers
remain local regression evidence rather than production throughput claims.
It was measured again on 2026-12-22, with checks that end the simulations with an
error; see [its section](#live-control-axi4-lite-pcie-mmio-register-window-2026-07-14).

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

The reports are of 23 November 2026. The completion read, the byte-lane rule and the
cleared frame store came into the wrapper after them; the run has not been repeated since.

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

```bash
python benchmarks/sc_network_benchmark.py --json report.json --markdown
```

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
estimates. These pipelines use different weight generation and normalisation;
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

This benchmark covers the event-control contract: AER fanout packets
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

**Correction of 2026-12-22.** The two simulations of the July capture could not
fail: their benches ended a failed check with `$finish(n)`, for which the
simulator returns success. They end with `$fatal` now, and the circuits of the
current generator pass. The figures above are those of July. The raw artefact
holds the new capture: update sequences with a median of `19.606 us` (AXI4-Lite)
and `19.993 us` (PCIe-MMIO), regeneration with `172.740 us` and `227.199 us`.
Both captures used the affinity `8-9`. The host was three times as busy in
December (one-minute load `30.66` before and `33.24` after the run) and ran
CPython 3.14.11 instead of 3.12.3, so the two sets do not show whether the code
became slower.

No Rust, Julia, Go, or Mojo counterpart exists for this HDL bus-adapter surface
as of 2026-07-14. Cross-language comparison therefore means Python control
contract generation versus SystemVerilog RTL simulation for AXI4-Lite and
PCIe-MMIO.

### Mixed Q8.8/Q16.16 Dense Contract (2026-12-12)

This benchmark covers the deterministic dense mixed-precision contract: stored
Q8.8 weights, Q16.16 inputs and outputs, signed arithmetic product scaling, and
explicit saturation/overflow handling.  The Python path is the deployment
reference and manifest writer; the Rust path is the low-latency integer mirror.
The Python path is run with `QFormatMixed(scale_per_tensor=False)` for this
benchmark so the Python, Rust, and HDL surfaces share the same raw Q8.8/Q16.16
arithmetic contract instead of Python-only per-tensor rescaling.

| Path | Workload | Median | Raw evidence |
|------|----------|-------:|--------------|
| Python `CompiledMixedDense.forward_accumulator_codes` | 64×32 dense, 2,000 calls × 7 repeats | 112.466 µs/call | `benchmarks/results/local_python_2026-06-04_mixed_dense.json` |
| Python `CompiledMixedDense.forward_with_overflow` | Same deterministic matrix/vector | 114.899 µs/call | `benchmarks/results/local_python_2026-06-04_mixed_dense.json` |
| NumPy float64 dot baseline | Same deterministic matrix/vector | 5.104 µs/call | `benchmarks/results/local_python_2026-06-04_mixed_dense.json` |
| Rust `mixed_dense_q88_q1616` | 64×32 dense, 20,000 calls × 7 repeats | 7.513 µs/call | `benchmarks/results/local_rust_2026-06-04_mixed_dense.json` |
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

### Block-Floating Dense Contract (2026-12-12)

This benchmark covers dense `BFP16E3X32` weights with Q16.16 inputs and
saturated Q16.16 outputs.  The shared exponent path preserves larger dynamic
range per block than canonical Q8.8 weights, at the cost of dynamic shifts in
the HDL datapath.

| Path | Workload | Median | Raw evidence |
|------|----------|-------:|--------------|
| Python `CompiledBlockFloatingDense.forward_accumulator_codes` | 64×32 dense, 2,000 calls × 7 repeats | 112.521 µs/call | `benchmarks/results/local_python_2026-06-04_block_floating_dense.json` |
| Python `CompiledBlockFloatingDense.forward_with_overflow` | Same deterministic matrix/vector | 114.030 µs/call | `benchmarks/results/local_python_2026-06-04_block_floating_dense.json` |
| NumPy float64 dot baseline | Same deterministic matrix/vector | 5.131 µs/call | `benchmarks/results/local_python_2026-06-04_block_floating_dense.json` |
| Rust `block_floating_dense_q16` | 64×32 dense, 20,000 calls × 7 repeats | 43.081 µs/call | `benchmarks/results/local_rust_2026-06-04_block_floating_dense.json` |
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

### Precision Trap Reports (2026-12-12)

This benchmark covers the saturation telemetry path for mixed Q8.8/Q16.16 and
block-floating dense outputs.  The workload intentionally saturates all 32
output channels so the trap report has to preserve an exact overflow count
rather than only a collapsed Boolean.

| Path | Workload | Median | Raw evidence |
|------|----------|-------:|--------------|
| Python mixed `precision_trap_report` | 64×32 dense, 2,000 calls × 7 repeats | 160.831 µs/call | `benchmarks/results/local_python_2026-06-04_precision_traps.json` |
| Python BFP `precision_trap_report` | 64×32 dense, 2,000 calls × 7 repeats | 161.611 µs/call | `benchmarks/results/local_python_2026-06-04_precision_traps.json` |
| Rust mixed `PrecisionTrapReport` | 64×32 dense, 20,000 calls × 7 repeats | 5.745 µs/call | `benchmarks/results/local_rust_2026-06-04_precision_traps.json` |
| Rust BFP `PrecisionTrapReport` | 64×32 dense, 20,000 calls × 7 repeats | 30.621 µs/call | `benchmarks/results/local_rust_2026-06-04_precision_traps.json` |
| HDL `sc_precision_overflow_trap` Yosys stat | Default `TRAP_WIDTH=1` | 3 cells, 8 wire bits | `hdl/reports/yosys_precision_overflow_trap_2026-06-04.json` |

The committed Python and Rust trap workloads both report
`mixed_overflow_count=32` and `bfp_overflow_count=32`, matching the number of
output channels.  The HDL trap primitive synthesises to one `$adff`, one
`$mux`, and one `$or` cell at the default width.
The 2026-12-12 rerun also records matched sub-LSB underflow probes:
`mixed_underflow_count=32` and `bfp_underflow_count=32` in both Python and
Rust, while the saturating overflow workloads retain `underflow_count=0`.

### Precision Envelope Reports (2026-12-12)

This benchmark covers the conservative predeployment envelope path for mixed
Q8.8/Q16.16 and block-floating dense outputs.  The Python and Rust workloads
use matched fixed-point codes and report the same maximum absolute bounds:
`132850` for the mixed dense workload and `78032768` for the block-floating
workload.

| Path | Workload | Median | Raw evidence |
|------|----------|-------:|--------------|
| Python mixed `precision_envelope_report` | 64×32 dense, 2,000 calls × 7 repeats | 297.029 µs/call | `benchmarks/results/local_python_2026-06-04_precision_envelopes.json` |
| Python BFP `precision_envelope_report` | 64×32 dense, 2,000 calls × 7 repeats | 295.845 µs/call | `benchmarks/results/local_python_2026-06-04_precision_envelopes.json` |
| Rust mixed `PrecisionEnvelopeReport` | 64×32 dense, 20,000 calls × 7 repeats | 5.891 µs/call | `benchmarks/results/local_rust_2026-06-04_precision_envelopes.json` |
| Rust BFP `PrecisionEnvelopeReport` | 64×32 dense, 20,000 calls × 7 repeats | 30.643 µs/call | `benchmarks/results/local_rust_2026-06-04_precision_envelopes.json` |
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
| `bernoulli_packed_fast` (ChaCha8) | 1.72 µs | optimised threshold loop |
| `bernoulli_packed_simd` (ChaCha8) | 779 ns | SIMD comparison |
| `bernoulli_packed_simd` (Xoshiro) | **398 ns** | fastest: SIMD + fast PRNG |
| `encode_and_popcount` (Xoshiro) | **285 ns** | fused encode+AND+popcount |

*Note, 28 December 2026.* The `bernoulli_packed_fast`, `bernoulli_packed_simd` and
`encode_and_popcount` rows were measured with a threshold of 8 bits, which cut every
probability down to a multiple of 1/256. The engine now settles the rest of the
probability as well. For 1,024 bits this took 1.1 to 1.7 times as long on a loaded
i5-11600K, for 256 bits up to three times; a probability of 0.5 has no rest to settle.
The rows above have not been measured again.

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

`benchmarks/snn_comparison.py` runs one random network of excitatory and inhibitory neurons in Brian2 and in 21
variants of SC-NeuroCore neurons, synapses and layers.
[Tutorial 06](../tutorials/06_brunel_network_translation.md) shows how the parameters are translated.

### What the record of March 2026 holds

`benchmarks/results/snn_translator_20v.json` was made on 7 March 2026 with 1000 neurons (800 excitatory, 200
inhibitory), a connection probability of 0.1 and 1000 ms of the network. **It does not show what the programs give
today**, for two reasons:

- Its network is not Brunel's: each excitatory spike moved the potential by 5 mV and 200 spikes per second came from
  outside. Since 10 March 2026 the programs use 0.1 mV and the input of Brunel's asynchronous regime.
- Four variants computed something else than the network. V3 and V11 rested for two steps after each spike, which the
  neurons in Brian2 do not. V4 multiplied the jumps of each spike by a random number between 0 and 1. V14 dropped
  about half of the spikes. Their rates in the table therefore say nothing about bitstreams or short numbers.

V15 (JAX) was not installed for the record. It computed with a leak of 1 ms per step instead of 0.1 ms.

| # | Variant | Rate (Hz) | Ratio to Brian2 | Wall (s) |
|---|---------|----------:|----------------:|---------:|
| — | Brian2 2.10.1 | 748.8 | 1.00 | 1.60 |
| V1 | StochasticLIF | 1726.0 | 2.31 | 49.33 |
| V3 | Fixed point Q8.8 | 1722.2 | 2.30 | 20.79 |
| V4 | Bitstream synapses + LIF | 1572.0 | 2.10 | 42.46 |
| V5 | Izhikevich | 13.2 | 0.02 | 14.27 |
| V6 | Homeostatic LIF | 1727.1 | 2.31 | 39.36 |
| V7 | Noisy LIF | 1714.4 | 2.29 | 44.62 |
| V8 | LIF with 5 steps of rest | 114.3 | 0.15 | 26.56 |
| V9 | LIF, jump after the step | 1671.6 | 2.23 | 36.16 |
| V10 | LIF with exact leak | 1713.4 | 2.29 | 32.78 |
| V11 | Fixed point Q16.12 | 464.6 | 0.62 | 18.19 |
| V12 | LIF with STDP | 1689.6 | 2.26 | 758.20 |
| V14 | Sobol bitstream synapses | 780.4 | 1.04 | 220.46 |
| V18 | Numba | 1685.5 | 2.25 | 5.20 |
| V19 | PyTorch, GeForce GTX 1060 6GB | 1726.0 | 2.31 | 5.70 |
| V20 | NumPy | 1726.0 | 2.31 | 10.27 |

V2, V13, V16 and V17 are missing here because they are no translations of the network: V13 connects 50 neurons all
to all without inhibition, the others give probabilities and no spikes. The record has their values.
The value of V16 in it, 0.9997, comes from a recurrent layer that ignored its spectral radius and its feedback gain,
so its state stood at the upper limit. Both take effect now, and V16 has not been measured again.

The times compare V1, V18, V19, V20 and Brian2 with each other, which none of the corrections touches. A second
record, `snn_translator.json` of 8 March 2026, holds V1 to V4 and a rate of 1057.9 Hz for Brian2. Neither record says
why the two rates of Brian2 differ.

### Brunel's network at two sizes

`benchmarks/results/brian2_benchmark.json` (9 March 2026, Intel i5-11600K, three runs) has the network with 0.1 mV and
Brunel's input:

| Neurons | Program | Rate (Hz) | Wall (s) | Memory (MB) |
|--------:|---------|----------:|---------:|------------:|
| 1,000 | Brian2 2.10.1 | 99.5 | 3.92 | 3.6 |
| 1,000 | V18 Numba | 100.0 | 0.72 | 8.7 |
| 1,000 | V20 NumPy | 99.8 | 1.76 | 8.7 |
| 10,000 | Brian2 2.10.1 | 41.7 | 9.65 | 61.8 |
| 10,000 | V18 Numba | 40.6 | 15.30 | 858.5 |
| 10,000 | V20 NumPy | 40.5 | 46.59 | 858.4 |

V18 and V20 keep a weight for every pair of neurons, Brian2 only the connections. That is why Brian2 needs less memory
and is faster at 10,000 neurons. V21 stores only the connections too; no record of it is committed.
[Comparison with Brian2](comparison.md) has the numbers of another machine.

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

Run the Xilinx 7-series mapping from the repository root. The full run
requires Python with NumPy, Yosys and sv2v on PATH. CI installs the locked
runtime dependencies and uses the verified HDL toolchain. The Tcl entry
point runs the same Python command for a single module.

```bash
python -m pip install --require-hashes --only-binary=:all: -r requirements/runtime.txt
python tools/yosys_synth.py --json benchmarks/results/yosys_synth.json --markdown
python tools/yosys_synth.py --module sc_async_fifo --markdown
MODULE=sc_async_fifo yosys -c tools/yosys_synth.tcl
```

CI distributes the inventory over eight independent jobs. It assigns the
most expensive designs first, using the CPU time of earlier synthesis runs.
The collector checks the target, tool versions and configuration of each
design. It rejects duplicate, missing or unexpected modules and restores
the inventory order.

The combined artifact `yosys-synth-results` contains `yosys_synth.json`
and its ownership file `yosys_synth.json.license`. CI keeps individual
shard reports for one day for diagnosis. To reproduce the split locally,
use a fresh directory and keep the combined file outside that directory.

```bash
mkdir synthesis-parts
for i in 1 2 3 4 5 6 7 8; do
    python tools/yosys_synth.py --shard "$i/8" --json "synthesis-parts/$i.json"
done
python tools/yosys_synth.py --merge synthesis-parts --json yosys_synth.json --markdown
```

The inventory covers 43 top-level designs in the root HDL directory,
`adc_to_spike_quantiser` and six event-driven SHD modules. Each command
reads only the files required by the selected top. The three clock-domain
crossing circuits share one source file. The event core uses the memory
and clock bindings in `hdl/shd_event/xilinx_7series.f`. The two clock
pass-throughs can use only I/O buffers and report zero LUTs and registers.
The runner checks the top name and cell total in the final Yosys table.

Two full runs on 30 December 2026 produced identical reports for all 50
designs. In `benchmarks/results/yosys_synth.json`, 49 resource counts
match the previous inventory. The AXI interface of the SHD event core
now ignores writes with no active byte lanes and clears the frame buffer
when it accepts a start. Changing just `sc_shd_event_axi.v` with Yosys
0.70+post (`0c11ea09`) and sv2v 0.0.13 reproduced the increase from
15,062 to 15,263 LUTs. Both versions used 13,991 flip-flops, 23 block
RAMs and six DSPs. These are synthesis estimates before routing.

Four designs use parameters from hardware tests and benchmarks. The
counts describe the sizes below. They cannot be extrapolated to the
64-input, 32-output defaults. All dense designs keep their arithmetic
widths, including the accumulators and overflow checks.

| Design | Measured configuration |
|---|---|
| `sc_aer_router` | 4 sources, 16 targets, fanout 8, 8-bit data and timestamps, 2-bit priority, queue depth 4, deadline 1,000 cycles |
| `sc_block_floating_dense` | 5 inputs, 2 outputs, 3 weights per block, including a partial final block |
| `sc_mixed_precision_dense` | 5 inputs, 2 outputs |
| `sc_dense_folded_q88_core` | 8 inputs, 8 neurons, 5 lanes, including a partial final group |

The graph aggregator `sc_graph_forward` uses ABC9 to merge equivalent
nodes before LUT mapping. The delay layer `sc_dcls_layer_core` maps
directly for area. With the Yosys build used in CI, both designs retain
the final ABC9 equivalence check. The other designs use the default
Xilinx mapping. A row with a non-default setting has a `configuration`
field in the JSON report. The Markdown output lists the same settings
below the resource table.

For `sc_shd_int_core`, the runner uses the thresholds, membrane widths,
weights and delays of `hdl/fixtures/shd_int_network.json`. A successful
row records the SHA-256 digest of the network bytes used to build the
ROMs. The collector compares it with the local fixture and rejects a
mismatch. The runner removes the five ROM files, converted RTL and
mapping workspace after each run.

The legacy `sc_dense_int8_sparse`, `sc_shd_top` and `sc_shd_axi_wrapper`
lack a synthesis path for loading the trained weights or delays. Reporting
their optimised uninitialised logic would misrepresent a working network.
Simulation benches, formal and equivalence harnesses, the iCE40 variant
and alternative ASIC and generic memory bindings lie outside this target.

The reference time for a module is 120 seconds unless its measured cost
requires a higher budget in `tools/yosys_synth.py`. Each CI worker has a
60-minute deadline including setup. For synthesis, the runner scales
the per-module limit by load per available processor, up to four hours.
A timeout produces `TIMEOUT`, an unsuccessful mapping produces `ERROR`,
and a missing sv2v converter produces `SKIP`. The JSON row records
`ok: false` and the reason in `error`. CI requires every selected
module to succeed and retains the current report on a failed run.
For local use, `--allow-skips` permits a missing converter only if at
least one module succeeds. A timeout, failed conversion or synthesis
error still returns 1.

The reported LUTs, flip-flops, RAM blocks and DSPs are mapped resources.
Device fit, routing, clock frequency and behaviour on a board require
separate checks.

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

Peak allocation scales as `O(N_neurons * N_inputs * L / 8)` bytes for the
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

# SNN comparison — 21 variants (Brian2 beside them: pip install brian2)
python benchmarks/snn_comparison.py --all --sim-ms 1000 --json results.json --markdown

# Advanced modules
python benchmarks/benchmark_advanced_modules.py

# Xilinx 7-series synthesis with Yosys, sv2v and NumPy
python tools/yosys_synth.py --json benchmarks/results/yosys_synth.json --markdown

# Local runs may skip designs requiring a missing sv2v converter.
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
Verilog RTL); snnTorch is GPU-optimised but not synthesisable.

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

### Linux ISI measurements

Each comparison measures both installed backends processing the same rasters
and producing identical packets. These measurements started on 2026-12-20
UTC. The source and wheel hashes, paired samples and hardware profile are in
`benchmarks/results/isi_codec_backends.json`. Raw reports use schema version 3
and record the sample-grid conversion under `rasterisation`.
The [installed-wheel catalogue comparison](#installed-codec-catalogue)
also measures whole-catalogue round trips on Linux.

The paired runs used an HP ProLiant ML350p Gen8 with two Intel Xeon
E5-2640 processors, 251.9 GiB of visible RAM and Ubuntu 24.04.5 LTS.
Linux 6.8.0-149-generic ran with the schedutil governor. The installed wheels
used CPython 3.14.10, NumPy 2.5.4 and Rust 1.100.1. Each worker
used one logical CPU for both backends and one thread per numerical
library. The workers used CPUs 0 through 5 with SMT siblings 12 through 17.

The server ran other workloads alongside these comparisons. One-minute
load averages at the start and end of individual runs ranged from
12.58 to 21.50. Other activity on a measured physical core reached
an estimated 1.00 logical CPUs. Compare paired timings within
a row. These shared runs cannot establish a change in release performance.

Each warm timing is the median of sums of resident per-recording calls.
The SHD runs use seven repetitions and the synthetic runs use 63.
The speedup is the median of paired Python/Rust round-trip ratios.
The JSON contains paired quartiles and five independent fresh-interpreter
samples per backend for a representative recording.

| Input | Entropy | Timing precision | Hardware | Python encode / decode / round trip (ms) | Rust encode / decode / round trip (ms) | Paired round-trip speedup |
|---|---|---:|---|---:|---:|---:|
| SHD | auto | 1 | ML350 Linux | 39646.514 / 39379.271 / 78932.504 | 2364.234 / 382.344 / 2426.270 | 32.52× |
| SHD | auto | 5 | ML350 Linux | 31611.943 / 35741.705 / 67336.085 | 2240.161 / 272.076 / 2266.498 | 29.72× |
| SHD | huffman | 1 | ML350 Linux | 33739.027 / 68122.516 / 101565.603 | 4617.578 / 5568.529 / 9836.229 | 10.33× |
| SHD | huffman | 5 | ML350 Linux | 22025.004 / 42524.142 / 64555.301 | 3871.393 / 3069.602 / 6705.485 | 9.64× |
| SHD | varint | 1 | ML350 Linux | 35633.250 / 35896.440 / 71551.890 | 2182.527 / 368.046 / 2261.268 | 31.61× |
| SHD | varint | 5 | ML350 Linux | 29276.213 / 33447.647 / 62881.137 | 2125.269 / 266.827 / 2161.323 | 29.06× |
| Synthetic | auto | 1 | ML350 Linux | 28.856 / 70.818 / 99.760 | 4.985 / 6.023 / 10.965 | 8.98× |
| Synthetic | auto | 5 | ML350 Linux | 18.015 / 29.802 / 47.762 | 3.769 / 1.934 / 5.497 | 8.69× |
| Synthetic | huffman | 1 | ML350 Linux | 29.601 / 85.343 / 114.050 | 5.893 / 8.364 / 13.909 | 8.25× |
| Synthetic | huffman | 5 | ML350 Linux | 17.404 / 42.061 / 59.604 | 4.363 / 3.676 / 7.903 | 7.50× |
| Synthetic | varint | 1 | ML350 Linux | 38.451 / 41.959 / 80.553 | 1.931 / 0.433 / 2.211 | 36.42× |
| Synthetic | varint | 5 | ML350 Linux | 24.524 / 26.717 / 51.444 | 1.889 / 0.262 / 2.066 | 24.73× |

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

To reproduce individual rows, install both wheels and set `cpu` to one
available logical CPU. The report lists the CPU pair for each run.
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

### Windows ISI measurements under concurrent load

Six workers started together on an Intel Core i7-8750H with 31.84 GiB
visible RAM, Windows 11 Home build 26300, CPython 3.14.10, NumPy 2.5.4
and h5py 3.16.0. Each worker ran the four synthetic rasters and then
all 2,264 SHD recordings with the same installed Python and Rust wheels.
The launcher assigned one logical processor per worker. Numerical
libraries and Rayon each used one thread. Workers could share physical
resources and finished at different times. Compare backends within a row.
The Linux run used a different load profile. System load was 2%
before the workers started and 3% after they exited. These samples do
not measure peak utilisation during the run.

Times are medians of the summed resident calls across the entire input.
Round trips were timed separately. Speedups use the median of paired
round-trip ratios. Each worker alternated the backend order and used
two warmups, 63 synthetic repetitions and seven SHD repetitions.
The [Windows results](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/results/isi_codec_windows.json)
include the paired sums, quartiles and five fresh-process samples per
backend on each representative input. Windows peak RSS was unavailable.

| Input | Entropy | Precision | Logical CPU | Python encode / decode / round trip (ms) | Rust encode / decode / round trip (ms) | Paired speedup |
|---|---|---:|---:|---:|---:|---:|
| SHD | auto | 1 | 0 | 20033.362 / 20970.709 / 40957.230 | 1365.977 / 219.692 / 1497.096 | 27.43× |
| SHD | auto | 5 | 2 | 17134.311 / 19858.507 / 37093.455 | 1381.019 / 175.709 / 1446.536 | 25.60× |
| SHD | huffman | 1 | 4 | 16867.477 / 37362.988 / 54157.650 | 2509.638 / 2860.950 / 5278.024 | 10.28× |
| SHD | huffman | 5 | 6 | 13904.105 / 27769.822 / 41637.433 | 2471.756 / 1866.701 / 4252.475 | 9.76× |
| SHD | varint | 1 | 8 | 19900.821 / 20497.841 / 40325.462 | 1340.886 / 213.676 / 1455.854 | 27.60× |
| SHD | varint | 5 | 10 | 17150.132 / 19495.738 / 36793.666 | 1353.971 / 173.108 / 1430.593 | 25.78× |
| Synthetic | auto | 1 | 0 | 14.605 / 35.866 / 50.570 | 2.456 / 2.686 / 5.118 | 9.81× |
| Synthetic | auto | 5 | 2 | 8.470 / 14.184 / 22.649 | 1.700 / 0.852 / 2.454 | 9.28× |
| Synthetic | huffman | 1 | 4 | 15.234 / 43.924 / 59.389 | 2.794 / 3.680 / 6.449 | 9.34× |
| Synthetic | huffman | 5 | 6 | 8.404 / 19.933 / 28.114 | 2.000 / 1.596 / 3.529 | 8.02× |
| Synthetic | varint | 1 | 8 | 16.910 / 19.943 / 36.579 | 0.927 / 0.223 / 1.058 | 34.85× |
| Synthetic | varint | 5 | 10 | 10.897 / 12.957 / 23.964 | 0.950 / 0.129 / 1.015 | 23.77× |

All 13,584 recorded and 24 synthetic cases matched across both backends
for packet bytes and cross-decoding. Direct grouping of the original SHD
events reproduced every output hash at both precisions. Automatic coding
matched varint for all SHD recordings. For each synthetic precision,
two packets matched Huffman and two matched varint.

---

## Predictive codec Python and Rust timing

The paired runs used an HP ProLiant ML350p Gen8 with two Intel Xeon
E5-2640 processors, 251.9 GiB of visible RAM and Ubuntu 24.04.5 LTS.
Linux 6.8.0-149-generic ran with the schedutil governor. The installed wheels
used CPython 3.14.10, NumPy 2.5.4 and Rust 1.100.1. Each worker
used one logical CPU for both backends and one thread per numerical
library. The workers used CPUs 6 through 11 with SMT siblings 18 through 23.

The server ran other workloads alongside these comparisons. One-minute
load averages at the start and end of individual runs ranged from
15.88 to 24.48. Other activity on a measured physical core reached
an estimated 1.03 logical CPUs. Compare paired timings within
a row. These shared runs cannot establish a change in release performance.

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
| EMA | Synthetic | 344.490 / 324.393 / 669.259 | 9.905 / 7.832 / 17.772 | 37.72× |
| EMA | SHD recording 0 | 54.227 / 48.007 / 102.557 | 4.410 / 1.646 / 6.012 | 17.11× |
| LFSR | Synthetic | 3307.027 / 3111.612 / 6547.507 | 12.350 / 8.581 / 21.037 | 312.35× |
| LFSR | SHD recording 0 | 2408.244 / 2390.291 / 4796.335 | 6.366 / 2.143 / 8.509 | 563.13× |
| Context | Synthetic | 2069.137 / 2112.731 / 4239.298 | 52.975 / 51.453 / 107.668 | 40.70× |
| Context | SHD recording 0 | 1683.903 / 1677.679 / 3111.529 | 48.400 / 48.747 / 96.037 | 32.40× |
| World Model | Synthetic | 3406.925 / 3581.018 / 6992.916 | 1723.438 / 1655.304 / 3380.075 | 2.07× |
| World Model | SHD recording 0 | 28885.874 / 30013.093 / 79241.881 | 6785.155 / 6791.210 / 13617.149 | 5.82× |

### Quantised timing at precision 2

| Predictor | Input | Python encode / decode / round trip (ms) | Rust encode / decode / round trip (ms) | Paired round-trip speedup |
|---|---|---:|---:|---:|
| EMA | Synthetic | 185.104 / 176.994 / 361.669 | 9.047 / 5.062 / 13.617 | 26.66× |
| EMA | SHD recording 0 | 34.172 / 53.695 / 87.992 | 5.010 / 3.955 / 8.902 | 9.83× |
| LFSR | Synthetic | 1673.119 / 1681.954 / 3313.680 | 10.109 / 5.461 / 15.579 | 212.70× |
| LFSR | SHD recording 0 | 1198.176 / 1206.683 / 2060.730 | 5.836 / 4.140 / 9.940 | 232.64× |
| Context | Synthetic | 1072.029 / 1140.073 / 2224.187 | 31.915 / 29.560 / 61.375 | 36.37× |
| Context | SHD recording 0 | 865.123 / 890.547 / 1742.372 | 26.662 / 25.753 / 52.438 | 33.31× |
| World Model | Synthetic | 1784.591 / 1755.518 / 3464.132 | 901.441 / 862.043 / 1761.755 | 1.97× |
| World Model | SHD recording 0 | 8008.271 / 16766.581 / 23509.139 | 3684.544 / 3624.020 / 7295.382 | 3.21× |

The benchmark record includes raw encode, decode and round-trip samples,
packet sizes, hashes and five fresh-interpreter samples per backend.
On Linux, the cold process peak resident memory comes from its `VmHWM`.
Each worker cgroup peak covers the complete paired run including its child
processes. The earlier Windows timings are retained against their original
inputs. [Windows reference](https://github.com/anulum/sc-neurocore/blob/0f67e577b5f2252390aef27bbe1cf7aee9ff30c8/benchmarks/results/predictive_codec_backends.json).

Install both wheels and pin both backends to the same available logical CPU.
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
      --repetitions 5 --cold-repetitions 5 --host-profile shared \
      --output "synthetic-$predictor-precision-$precision.json"
    taskset -c "$cpu" python benchmarks/bench_predictive_codec.py compare \
      --shd shd_test.h5 --recording 0 --predictor "$predictor" \
      --precision "$precision" --warmups 1 --repetitions 5 \
      --cold-repetitions 5 --host-profile shared \
      --output "shd-$predictor-precision-$precision.json"
  done
done
```

## Inter-channel delta codec in Python and Rust

The paired runs used an HP ProLiant ML350p Gen8 with two Intel Xeon
E5-2640 processors, 251.9 GiB of visible RAM and Ubuntu 24.04.5 LTS.
Linux 6.8.0-149-generic ran with the schedutil governor. The installed wheels
used CPython 3.14.10, NumPy 2.5.4 and Rust 1.100.1. Each worker
used one logical CPU for both backends and one thread per numerical
library. The workers used CPUs 6 through 11 with SMT siblings 18 through 23.

The server ran other workloads alongside these comparisons. One-minute
load averages at the start and end of individual runs ranged from
12.58 to 24.52. Other activity on a measured physical core reached
an estimated 1.02 logical CPUs. Compare paired timings within
a row. These shared runs cannot establish a change in release performance.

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
| Sparse short | 1 | 34 | 18 | 0.702 | 0.025 | 0.204 | 0.020 | 26.69× |
| Sparse long | 1 | 5807 | 5735 | 36.976 | 5.764 | 17.048 | 1.139 | 6.41× |
| Dense | 1 | 7668 | 7596 | 70.526 | 8.542 | 64.972 | 7.920 | 8.24× |
| Correlated bursts | 1 | 2690 | 2618 | 22.509 | 2.513 | 17.121 | 1.927 | 8.92× |
| Sparse short | 8 | 54 | 18 | 0.570 | 0.040 | 0.208 | 0.022 | 14.24× |
| Sparse long | 8 | 9674 | 5735 | 39.865 | 4.516 | 17.471 | 1.189 | 8.84× |
| Dense | 8 | 8479 | 7596 | 80.712 | 10.160 | 64.659 | 7.886 | 7.85× |
| Correlated bursts | 8 | 1755 | 2618 | 8.353 | 0.663 | 18.011 | 1.960 | 12.54× |
| Sparse short | 256 | 54 | 18 | 0.569 | 0.040 | 0.205 | 0.022 | 14.28× |
| Sparse long | 256 | 10644 | 5735 | 33.694 | 3.852 | 17.247 | 1.119 | 8.73× |
| Dense | 256 | 8480 | 7596 | 79.251 | 10.488 | 63.682 | 7.959 | 7.67× |
| Correlated bursts | 256 | 1338 | 2618 | 5.894 | 0.571 | 17.441 | 1.929 | 10.33× |
| SHD test recording 0 | 1 | 12978 | 12270 | 99.306 | 5.626 | 47.470 | 1.284 | 17.71× |
| SHD test recording 0 | 8 | 12353 | 12270 | 114.105 | 12.468 | 48.445 | 1.276 | 9.13× |
| SHD test recording 0 | 256 | 18065 | 12270 | 147.003 | 17.797 | 46.872 | 1.265 | 8.23× |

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
| Sparse short | 1 | 33 | 17 | 0.743 | 0.030 | 0.213 | 0.023 | 24.47× | 0 / 0 |
| Sparse long | 1 | 4282 | 4210 | 29.219 | 4.062 | 13.680 | 1.019 | 7.19× | 0 / 0 |
| Dense | 1 | 1938 | 1866 | 27.405 | 3.412 | 22.312 | 3.008 | 8.05× | 0 / 0 |
| Correlated bursts | 1 | 1489 | 1417 | 16.556 | 1.741 | 11.495 | 1.343 | 9.52× | 0 / 0 |
| Sparse short | 8 | 26 | 17 | 0.385 | 0.029 | 0.203 | 0.020 | 13.33× | 0 / 0 |
| Sparse long | 8 | 8304 | 4210 | 33.896 | 3.687 | 14.001 | 1.112 | 9.21× | 137 / 0 |
| Dense | 8 | 1874 | 1866 | 26.093 | 3.563 | 23.155 | 3.062 | 7.32× | 7778 / 0 |
| Correlated bursts | 8 | 1619 | 1417 | 7.501 | 0.543 | 11.443 | 1.347 | 13.74× | 123 / 0 |
| Sparse short | 256 | 26 | 17 | 0.371 | 0.028 | 0.206 | 0.020 | 13.23× | 0 / 0 |
| Sparse long | 256 | 9148 | 4210 | 29.906 | 3.148 | 14.008 | 1.058 | 9.42× | 176 / 0 |
| Dense | 256 | 1867 | 1866 | 24.295 | 3.492 | 22.701 | 3.037 | 6.94× | 8642 / 0 |
| Correlated bursts | 256 | 1199 | 1417 | 5.324 | 0.496 | 11.679 | 1.377 | 10.57× | 145 / 0 |
| SHD test recording 0 | 1 | 12360 | 11652 | 90.667 | 4.268 | 43.471 | 1.290 | 21.29× | 0 / 0 |
| SHD test recording 0 | 8 | 15202 | 11652 | 68.285 | 3.755 | 42.866 | 1.280 | 18.14× | 2304 / 0 |
| SHD test recording 0 | 256 | 8091 | 11652 | 84.047 | 10.734 | 41.243 | 1.279 | 7.83× | 4868 / 0 |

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

The paired runs used an HP ProLiant ML350p Gen8 with two Intel Xeon
E5-2640 processors, 251.9 GiB of visible RAM and Ubuntu 24.04.5 LTS.
Linux 6.8.0-149-generic ran with the schedutil governor. The installed wheels
used CPython 3.14.10, NumPy 2.5.4 and Rust 1.100.1. Each worker
used one logical CPU for both backends and one thread per numerical
library. The workers used CPUs 6 through 8 with SMT siblings 18 through 20.

The server ran other workloads alongside these comparisons. One-minute
load averages at the start and end of individual runs ranged from
18.36 to 23.70. Other activity on a measured physical core reached
an estimated 1.01 logical CPUs. Compare paired timings within
a row. These shared runs cannot establish a change in release performance.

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
| Sparse short | 8 | 38 | 22 | 0.747 / 0.059 | 161.35 / 45.58 | 0.37 / 1.20 |
| Sparse long | 8 | 16365 | 16349 | 167.991 / 3.059 | 217.30 / 61.31 | 2.84 / 8.49 |
| Dense | 8 | 9303 | 9287 | 22.672 / 0.912 | 227.23 / 64.85 | 2.68 / 7.78 |
| Correlated bursts | 8 | 4008 | 3992 | 21.230 / 0.495 | 226.45 / 61.20 | 2.80 / 8.35 |
| Sparse short | 20 | 32 | 14 | 0.680 / 0.058 | 220.20 / 47.55 | 0.53 / 2.08 |
| Sparse long | 20 | 16552 | 16528 | 115.972 / 2.281 | 270.77 / 72.65 | 4.87 / 15.42 |
| Dense | 20 | 10576 | 10462 | 16.533 / 0.804 | 274.17 / 78.58 | 4.36 / 12.88 |
| Correlated bursts | 20 | 6862 | 6846 | 15.209 / 0.415 | 267.09 / 61.07 | 4.63 / 16.30 |
| Sparse short | 64 | 37 | 13 | 0.344 / 0.049 | 168.27 / 38.44 | 1.39 / 4.43 |
| Sparse long | 64 | 28056 | 28040 | 26.145 / 1.815 | 232.09 / 85.30 | 13.93 / 26.41 |
| Dense | 64 | 8400 | 8384 | 3.579 / 0.687 | 220.26 / 101.56 | 13.27 / 22.33 |
| Correlated bursts | 64 | 8040 | 8024 | 3.702 / 0.346 | 241.34 / 80.22 | 12.99 / 24.74 |
| SHD test recording 0 | 8 | 18540 | 18524 | 20.016 / 3.073 | 224.89 / 104.17 | 24.95 / 58.31 |
| SHD test recording 0 | 20 | 22287 | 22262 | 13.888 / 2.333 | 278.32 / 111.90 | 43.10 / 98.01 |
| SHD test recording 0 | 64 | 23968 | 23880 | 2.836 / 1.266 | 196.27 / 139.74 | 176.90 / 236.00 |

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

## Linux codec measurement conditions

On 20 December 2026 an Intel Core i5-11600K workstation ran Linux
7.0.0-44-generic with CPython 3.14.11, NumPy 2.5.4 and SciPy 1.18.1.
The Python and Rust columns use the same installed entry points with
the selected backend. Each numerical library and Rayon used one thread.
The installed API, command, event and container runs used logical CPU 4.
The file workflows used CPU 2 and the GPU streaming test used CPU 5.
These runs overlapped on a busy 12-thread host with the powersave governor.
The one-minute load average was 55.22 before the CLI run and 47.26
after it. Each record includes load and process samples at the run
boundaries. Scheduling delays contribute to elapsed times. Use these
results for comparisons within a row. They cannot establish a speed
change between releases or predict latency on an idle host.

The address-event and UDP measurements below remain from 19 December.

[Reproduction commands](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/README.md#recording-codec-command-line)
cover installation, input files and the individual benchmark scripts.

## Whole waveform containers

### Full mode with feedback across electrodes

Python and Rust produced identical packets within each configuration
and decoded one another's output. Each row covers three distinct inputs.
The first two byte counts are complete WFC2 packets for a mono WAV
(98,689 samples) and a 64-channel EEG (9,760 time steps). Errors are
in EEG converter counts. The last two columns use the four-channel WAV
fixture, with 48,000 rows divided into frames of up to 4,096 rows.
The saved recording includes 210 bytes of header and frame lengths.

| System and sections | Mono bytes | EEG bytes | EEG RMS error | EEG peak error | WAV payload bytes | WAV file bytes |
|---|---:|---:|---:|---:|---:|---:|
| Linux, zlib | 3,613 | 17,197 | 26.494 | 372.111 | 9,589 | 9,799 |
| Windows, built-in Zstandard | 3,264 | 15,652 | 26.494 | 372.111 | 9,887 | 10,097 |
| Linux, Zstandard and db4 | 3,264 | 15,691 | 26.501 | 372.202 | 9,886 | 10,096 |
| Windows, Zstandard and db4 | 3,264 | 15,691 | 26.501 | 372.202 | 9,886 | 10,096 |

All 167 EEG detections matched the threshold detector at their original
time steps and electrodes. No event passed the threshold on the mono
input. The two lossless modes preserved every integer sample on both
recordings. The [packet record](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/results/waveform_container_quality.json)
includes all five modes and per-channel errors. The
[installed workflow record](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/results/waveform_recording_workflows.json)
covers the API, console, saved frames and decoded arrays.

The average can hide an error on one electrode. With db4 the RMS error
of individual channels ranged from 15.304 to 33.189 counts. In all four
configurations channel 21 had the highest RMS error, while the largest
single error occurred on channel 24 (indices start at zero). Inspect
`channel_rmse_adc_units` and `channel_max_abs_error_adc_units`
before choosing a precision for a recording.

Compared with the earlier Windows measurements below, the unfiltered
EEG RMS error fell from 36.006 to 26.494 counts while packet size grew
from 14,934 to 15,652 bytes. With db4, RMS error fell from 36.336 to
26.501 counts, but peak error rose from 360.762 to 372.202 counts.
The mono packets matched the earlier packets in each environment.
The comparisons also span changes in NumPy and the optional Zstandard
package. Use the results for these inputs and dependency sets.

The Linux runs used two Xeon E5-2640 processors with CPython 3.14.11.
Windows 11 used a Core i7-8750H with CPython 3.14.10. Both used NumPy
2.5.5 and Rust 1.100.1. The db4 runs added PyWavelets 1.10.0 and
`zstandard` 0.26.0. The other runs used zlib on Linux and the standard
library Zstandard implementation on Windows. Both machines were shared.
[Repeat the measurements](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/README.md#whole-waveform-containers)
on the target hardware before sizing a real-time system.

### Earlier Linux workstation measurements

The processing times in this section and the following Linux and
Windows tables predate feedback across electrodes. Their `full` rows
describe the earlier encoder.

Each median covers construction, encoding and decoding over five paired
runs on the [Linux workstation](#linux-codec-measurement-conditions).
Base uses zlib. Extras adds Zstandard 0.25.0 and PyWavelets 1.10.0.
Python and Rust agreed on every packet and decoded each other's output.
All ten extras packets also matched Windows. The Windows base writer
uses Zstandard, which changed the bytes for mono full, EEG waveform
and EEG full. Reconstruction quality agreed in all three cases.
[Linux samples and source digests](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/results/waveform_container_backends.json).

| Profile, input and mode | Python ms | Rust ms |
|---|---:|---:|
| Base, challenge recording, spike | 87.50171 | 2.62051 |
| Base, challenge recording, waveform | 38.33417 | 1.89979 |
| Base, challenge recording, full | 279.94331 | 2.92897 |
| Base, challenge recording, lossless | 5478.13548 | 20.65423 |
| Base, challenge recording, lossless_rice | 857.70392 | 23.09921 |
| Base, simultaneous EEG, spike | 423.58967 | 10.21598 |
| Base, simultaneous EEG, waveform | 550.75456 | 21.33675 |
| Base, simultaneous EEG, full | 386.21959 | 57.96348 |
| Base, simultaneous EEG, lossless | 44814.41309 | 146.68673 |
| Base, simultaneous EEG, lossless_rice | 2522.86929 | 349.46647 |
| Extras, challenge recording, spike | 42.72542 | 1.25149 |
| Extras, challenge recording, waveform | 57.59157 | 2.89518 |
| Extras, challenge recording, full | 654.95841 | 6.60548 |
| Extras, challenge recording, lossless | 7481.09111 | 34.28465 |
| Extras, challenge recording, lossless_rice | 2031.73876 | 21.39375 |
| Extras, simultaneous EEG, spike | 631.80832 | 23.45259 |
| Extras, simultaneous EEG, waveform | 737.24879 | 12.45180 |
| Extras, simultaneous EEG, full | 705.58302 | 86.42542 |
| Extras, simultaneous EEG, lossless | 40716.56730 | 178.10963 |
| Extras, simultaneous EEG, lossless_rice | 1267.64927 | 198.21631 |

### Earlier MSI Linux measurements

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
4 / 10, with one Rayon and one numerical thread. Cooler Boost was enabled. Unrelated CPU
activity averaged 0.9% in the plain
environment and 1.2% in the
compression environment. The environments use the same installed wheels.
The base profile uses zlib. The compression profile installs zstandard
0.25.0 and PyWavelets
1.10.0 and applies symmetric
db4 to the full-mode background.

| Profile | Recording | Mode | Python (ms) | Rust (ms) | Packet bytes | Reconstruction RMSE (ADC units) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| zlib | Mono challenge | `spike` | 18.01 | 0.98 | 45 | — |
| zlib | Mono challenge | `waveform` | 18.13 | 1.14 | 63 | 2,107.79 |
| zlib | Mono challenge | `full` | 75.09 | 2.10 | 3,613 | 333.18 |
| zlib | Mono challenge | `lossless` | 2,471.00 | 10.26 | 53,481 | 0.00 |
| zlib | Mono challenge | `lossless_rice` | 75.31 | 16.99 | 56,453 | 0.00 |
| zlib | 64-channel EEG | `spike` | 130.48 | 5.84 | 347 | — |
| zlib | 64-channel EEG | `waveform` | 134.46 | 7.15 | 3,805 | 54.18 |
| zlib | 64-channel EEG | `full` | 171.65 | 42.01 | 16,630 | 36.01 |
| zlib | 64-channel EEG | `lossless` | 17,423.75 | 64.65 | 476,169 | 0.00 |
| zlib | 64-channel EEG | `lossless_rice` | 396.47 | 114.79 | 489,725 | 0.00 |
| zstd + db4 | Mono challenge | `spike` | 18.10 | 1.02 | 45 | — |
| zstd + db4 | Mono challenge | `waveform` | 18.46 | 1.06 | 63 | 2,107.79 |
| zstd + db4 | Mono challenge | `full` | 76.28 | 2.80 | 3,264 | 333.18 |
| zstd + db4 | Mono challenge | `lossless` | 2,457.63 | 10.29 | 53,481 | 0.00 |
| zstd + db4 | Mono challenge | `lossless_rice` | 76.66 | 16.79 | 56,453 | 0.00 |
| zstd + db4 | 64-channel EEG | `spike` | 133.21 | 5.84 | 347 | — |
| zstd + db4 | 64-channel EEG | `waveform` | 135.23 | 7.76 | 3,711 | 54.18 |
| zstd + db4 | 64-channel EEG | `full` | 160.45 | 26.78 | 14,812 | 36.34 |
| zstd + db4 | 64-channel EEG | `lossless` | 17,315.09 | 64.86 | 476,169 | 0.00 |
| zstd + db4 | 64-channel EEG | `lossless_rice` | 409.70 | 112.18 | 489,725 | 0.00 |

Both lossless modes restored every sample. The detected raster in each
lossy mode matched the same threshold and refractory detector. The
waveform and full modes report deviation from the acquired signal in
ADC units.

[Linux measurements and provenance](https://github.com/anulum/sc-neurocore/blob/910917f380100154c5593a915e8c2bfab428f807/benchmarks/results/waveform_container_backends.json).
[Previous MSI results](https://github.com/anulum/sc-neurocore/blob/bbc2ef9a2ef525f04d95bf0e945fc949f5438821/benchmarks/results/waveform_container_backends.json).
[Reproduction commands](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/README.md).
[PhysioNet recording and licence](https://physionet.org/content/eegmmidb/1.0.0/).

### Windows waveform measurements

On Windows 11 Home (build 26300), CPython 3.14.10 with zlib-ng 2.2.4
uses built-in Zstandard level 19 in the base profile. The extras profile
uses zstandard 0.25.0 and PyWavelets 1.10.0. Both used NumPy 2.5.4 and
the same two wheels on an Intel Core i7-8750H with 31.84 GiB visible RAM.
Each cell gives the median total time for construction, encoding and
decoding over five paired trials, alternating which backend ran first.
The launcher selected logical CPU 8 with one numerical and one Rayon
thread. Both profiles ran separately from the CLI. Host load fell from 8% to
5% across the base run and from 5% to 2% across the extras run. Use these timings as
observations on this machine. The Linux measurements above used a
different operating system, runtime and CPU load.

| Profile | Recording | Mode | Python (ms) | Rust (ms) | Packet bytes | RMSE (ADC units) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Base | Mono | `spike` | 22.21 | 1.56 | 45 | — |
| Base | Mono | `waveform` | 21.63 | 1.69 | 63 | 2,107.79 |
| Base | Mono | `full` | 94.96 | 3.43 | 3,264 | 333.18 |
| Base | Mono | `lossless` | 2,185.29 | 11.15 | 53,481 | 0.00 |
| Base | Mono | `lossless_rice` | 147.49 | 21.80 | 56,453 | 0.00 |
| Base | 64-channel EEG | `spike` | 183.83 | 7.55 | 347 | — |
| Base | 64-channel EEG | `waveform` | 186.37 | 9.77 | 3,711 | 54.18 |
| Base | 64-channel EEG | `full` | 217.90 | 27.13 | 14,934 | 36.01 |
| Base | 64-channel EEG | `lossless` | 15,412.55 | 73.32 | 476,169 | 0.00 |
| Base | 64-channel EEG | `lossless_rice` | 836.75 | 116.61 | 489,725 | 0.00 |
| Extras | Mono | `spike` | 21.21 | 1.30 | 45 | — |
| Extras | Mono | `waveform` | 21.43 | 1.39 | 63 | 2,107.79 |
| Extras | Mono | `full` | 91.43 | 3.12 | 3,264 | 333.18 |
| Extras | Mono | `lossless` | 2,075.04 | 10.91 | 53,481 | 0.00 |
| Extras | Mono | `lossless_rice` | 130.10 | 20.77 | 56,453 | 0.00 |
| Extras | 64-channel EEG | `spike` | 175.98 | 7.23 | 347 | — |
| Extras | 64-channel EEG | `waveform` | 168.24 | 8.66 | 3,711 | 54.18 |
| Extras | 64-channel EEG | `full` | 188.47 | 28.25 | 14,812 | 36.34 |
| Extras | 64-channel EEG | `lossless` | 14,314.40 | 67.16 | 476,169 | 0.00 |
| Extras | 64-channel EEG | `lossless_rice` | 768.48 | 112.53 | 489,725 | 0.00 |

Python and Rust produced identical packets within each profile and
decoded each other's output. The base EEG full packet used 14,934 bytes
with Zstandard compared with 16,630 bytes in the historical zlib run.
Both reconstructed the signal with the same RMSE. Lossless modes
reproduced every sample.

[Windows timings and source hashes](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/results/waveform_container_windows.json).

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
| Linux workstation · GeForce GTX 1070 Ti | 1 / 1 | 17 | 681.55 | 8.68 | 2,842.50 |
| Linux workstation · GeForce GTX 1070 Ti | 8 / 3 | 173 | 4,574.36 | 29.82 | — |
| Linux workstation · GeForce GTX 1070 Ti | 8 / 8 | 173 | 4,683.83 | 36.96 | 1,160.37 |
| Linux workstation · GeForce GTX 1070 Ti | 64 / 64 | 173 | 47,742.81 | 607.85 | 2,327.06 |

The [workstation](#linux-codec-measurement-conditions) used an NVIDIA
GeForce GTX 1070 Ti with 8 GiB of device memory and driver 580.196.07.
The CPU worker shared a physical core with logical CPU 11. The host
load average was 59.13 when the test began. Rust on the CPU took less
time than the GPU path in all three eligible cases. This comparison
includes setup and transfer costs.

The profile used installed wheels and a Rust 1.100.1 release
build with the GPU feature enabled. The GPU encoder uses one group per
channel. The eight-channel, three-group case compares the CPU backends.
The result includes setup, encode and decode totals for every repetition,
dispersion, device and source identities, and peak worker memory.

[Linux measurements and provenance](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/results/waveform_stream_backends.json).
[Previous MSI Linux measurements](https://github.com/anulum/sc-neurocore/blob/7e6894932fa04713a93e6c9f7c3b7a25020a27ce/benchmarks/results/waveform_stream_backends.json).
[Historical Radeon, GeForce and Windows measurements](https://github.com/anulum/sc-neurocore/blob/e604a528bd3783858bb0ac1fd1a031d1def4a2da/benchmarks/results/waveform_stream_backends.json).
[Reproduction commands](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/README.md).

## Address-event packets and localhost UDP

The [Linux workstation](#linux-codec-measurement-conditions) ran two warmups
and nine paired trials per raster. The first two times cover complete
in-memory packet round trips. UDP uses a bounded raster window on localhost.
Raw UDP sends active addresses. The adapters also convert both endpoints.
Five fresh processes per backend independently checked the packet and raster.
[Linux samples and source digests](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/results/address_event_backends.json).

| Raster | Escape bits | Python ms | Rust ms | Raw UDP ms | Python adapter ms | Rust adapter ms |
|---|---:|---:|---:|---:|---:|---:|
| sparse short | 8 | 0.02741 | 0.00344 | 0.01898 | 0.08688 | 0.05244 |
| sparse long | 8 | 10.53656 | 0.74162 | 0.03775 | 0.27285 | 0.16570 |
| dense | 8 | 54.30586 | 0.84938 | 0.14113 | 1.87152 | 0.71047 |
| correlated bursts | 8 | 6.30409 | 0.11990 | 0.07164 | 0.46100 | 0.22448 |
| inverted dense | 8 | 24.18224 | 0.47435 | 0.09879 | 1.61981 | 1.23219 |
| long timestamp gap | 8 | 0.88671 | 0.26916 | 0.01701 | 0.13837 | 0.10362 |
| sparse short | 16 | 0.04999 | 0.00611 | 0.02548 | 0.12560 | 0.07784 |
| sparse long | 16 | 7.99599 | 0.64869 | 0.03326 | 0.24300 | 0.15426 |
| dense | 16 | 33.86802 | 0.63252 | 0.13582 | 1.54119 | 0.57394 |
| correlated bursts | 16 | 7.71422 | 0.16316 | 0.07580 | 0.47025 | 0.17634 |
| inverted dense | 16 | 24.13825 | 0.47513 | 0.23625 | 3.26247 | 2.22214 |
| long timestamp gap | 16 | 1.13424 | 0.43991 | 0.02393 | 0.20104 | 0.15513 |
| SHD test 0 | 8 | 33.95313 | 1.15990 | 0.02374 | 0.12255 | 0.06785 |
| SHD test 0 | 16 | 37.10589 | 1.23061 | 0.02760 | 0.14100 | 0.08394 |

### Earlier MSI Linux measurements

Measured on 2026-12-12 UTC on an MSI GS73 Stealth 8RE with an Intel
Core i7-8750H, 31.18 GiB visible RAM and Linux `7.0.0-44-generic`.
Both installed implementations ran on logical CPU 3 with SMT sibling 9,
one numerical and one Rayon thread, the powersave governor
and Cooler Boost. Other CPU activity averaged at most
1.3% of one core across the four runs. The native wheel was built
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
| Sparse short | 8 | AERX | 23 | 0.039 | 0.005 | 9.26× |
| Sparse long | 8 | AERX | 12542 | 9.284 | 0.845 | 10.91× |
| Dense | 8 | AERX | 59141 | 35.597 | 0.773 | 45.99× |
| Correlated bursts | 8 | AERX | 9092 | 5.589 | 0.161 | 34.55× |
| Inverted dense | 8 | AERI | 39548 | 23.769 | 0.561 | 42.48× |
| Long timestamp gap | 8 | AERX | 794 | 1.131 | 0.408 | 2.67× |
| Sparse short | 16 | AERX | 23 | 0.040 | 0.005 | 8.12× |
| Sparse long | 16 | AERX | 12542 | 9.242 | 0.835 | 10.93× |
| Dense | 16 | AERX | 59141 | 36.965 | 0.793 | 45.47× |
| Correlated bursts | 16 | AERX | 9092 | 5.480 | 0.158 | 34.37× |
| Inverted dense | 16 | AERI | 39548 | 23.667 | 0.557 | 43.22× |
| Long timestamp gap | 16 | AERX | 26 | 0.946 | 0.417 | 2.27× |
| SHD recording 0 | 8 | AERX | 45109 | 22.212 | 1.062 | 20.93× |
| SHD recording 0 | 16 | AERX | 45109 | 21.811 | 1.057 | 20.68× |

### Localhost UDP

The raw UDP column measures one datagram of active addresses with
the existing sender and strict receiver. The adapter columns time
a small raster region from the first active row, including translation
from and back to the compressed packet. Region size is capped so the
test queues at most eight datagrams. The raw path sends up to one
datagram from the same region. Payload sizes include UDP application
headers and event fields. The artefact lists each region's shape and hash.

| Input | Escape bits | Raw events | Raw UDP (µs) | Adapter events | Adapter datagrams | Adapter payload (B) | Python adapter (µs) | Rust adapter (µs) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Sparse short | 8 | 2 | 21.40 | 2 | 1 | 24 | 102.10 | 61.53 |
| Sparse long | 8 | 16 | 27.81 | 16 | 1 | 136 | 183.10 | 117.41 |
| Dense | 8 | 186 | 107.51 | 420 | 3 | 3384 | 1341.78 | 590.81 |
| Correlated bursts | 8 | 82 | 58.85 | 82 | 1 | 664 | 359.73 | 184.91 |
| Inverted dense | 8 | 186 | 105.83 | 1178 | 7 | 9480 | 2035.00 | 1525.50 |
| Long timestamp gap | 8 | 1 | 20.74 | 1 | 1 | 16 | 145.34 | 110.97 |
| Sparse short | 16 | 2 | 21.39 | 2 | 1 | 24 | 101.83 | 62.44 |
| Sparse long | 16 | 16 | 28.30 | 16 | 1 | 136 | 185.36 | 119.28 |
| Dense | 16 | 186 | 109.75 | 420 | 3 | 3384 | 1373.35 | 607.06 |
| Correlated bursts | 16 | 82 | 58.45 | 82 | 1 | 664 | 355.50 | 184.61 |
| Inverted dense | 16 | 186 | 112.99 | 1178 | 7 | 9480 | 2444.83 | 1797.49 |
| Long timestamp gap | 16 | 1 | 21.38 | 1 | 1 | 16 | 150.38 | 114.75 |
| SHD recording 0 | 8 | 3 | 22.93 | 3 | 1 | 32 | 117.83 | 66.68 |
| SHD recording 0 | 16 | 3 | 22.14 | 3 | 1 | 32 | 113.09 | 64.79 |

The artefact retains the full encode and decode timings, fresh-process
latency and peak RSS, packet hashes and the measured process receipts.
The measurement covers software on localhost.
[Raw artefact](https://github.com/anulum/sc-neurocore/blob/910917f380100154c5593a915e8c2bfab428f807/benchmarks/results/address_event_backends.json).
[Historical timings and Windows packet parity](https://github.com/anulum/sc-neurocore/blob/bbc2ef9a2ef525f04d95bf0e945fc949f5438821/benchmarks/results/address_event_backends.json).
[Benchmark instructions](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/README.md#address-event-packets-and-localhost-udp).

---

## 16. Spike Codec Library

These examples start with binary rasters. Each row is a time step and
each column is a channel or a sorted unit. Compression preserves every
cell, including silence. Packets include their headers and any padding.
The decoder receives the original shape separately. The ratio is
`rows × columns / (8 × packet bytes)`.

[Packet sizes, input and packet hashes, versions and machine](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/results/spike_raster_examples.json)
cover five runs on two Intel Xeon E5-2640 processors under Linux x86_64,
CPython 3.14.11 and NumPy 2.5.5. The Python and Rust routes produced
identical bytes in all 85 pairs per run. Each read the other encoder's
packet. The timings of individual calls on this shared host serve only
as local diagnostics. See the [reproduction instructions](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/README.md#binary-raster-packet-sizes).

### ISI Codec vs General-Purpose Compressors

The generator draws eight successive 2,000 × 64 rasters from
`RandomState(42)`. The probability applies to each cell. The spike
count gives the observed occupancy out of 128,000. All ratios use
16,000 input bytes. Each of the last four columns gives the output
bytes of a complete stream. Packed input uses row order and the
most significant bit first. The int8 input stores one byte per cell.

| Probability | Spikes | ISI auto bytes | ISI ratio | zlib-9 packed | zlib-9 int8 | XZ-6 packed | XZ-6 int8 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.1% | 134 | 319 | 50.16× | 338 | 357 | 460 | 660 |
| 0.5% | 615 | 990 | 16.16× | 1,036 | 1,081 | 1,164 | 1,772 |
| 1.0% | 1,247 | 1,641 | 9.75× | 1,802 | 1,971 | 1,860 | 2,696 |
| 3.0% | 3,835 | 3,998 | 4.00× | 4,162 | 4,757 | 4,124 | 4,976 |
| 5.0% | 6,328 | 5,249 | 3.05× | 5,878 | 6,740 | 5,852 | 6,524 |
| 10.0% | 12,596 | 8,012 | 2.00× | 8,968 | 10,419 | 8,396 | 9,600 |
| 20.0% | 25,511 | 12,006 | 1.33× | 12,362 | 15,321 | 12,300 | 14,016 |
| 30.0% | 38,399 | 14,545 | 1.10× | 14,322 | 18,138 | 14,656 | 16,408 |

ISI wrote the fewest bytes in the first seven cases. At 30%, zlib
on packed input wrote 223 fewer bytes than ISI. This ordering depends
on how the same events are presented to the byte compressor.

### Context Predictor on Structured Data

A second generator starts at seed 42. After the 10,000 × 256 sparse
case it draws a start offset from 0 through 49 for each of 64 channels.
Each channel fires for five samples every 50 steps, ending at the last
available sample. The smaller raster takes the first 32 columns of the
2,000-row grid. It contains 6,387 spikes. The full grid contains 12,770.

Accuracy counts correctly predicted cells, including predicted silence.
All prediction errors go into the packet, so the decoded grids agree
exactly with the input. The context predictor uses an eight-bit history.
The world model evaluates probabilities in NumPy on both routes.

| Predictor or baseline | 32 ch bytes | 32 ch ratio | 32 ch accuracy | 64 ch bytes | 64 ch ratio | 64 ch accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ISI auto | 924 | 8.66× | — | 1,814 | 8.82× | — |
| EMA | 944 | 8.47× | 90.020% | 1,834 | 8.72× | 90.023% |
| LFSR | 932 | 8.58× | 90.020% | 1,822 | 8.78× | 90.023% |
| Context | 314 | 25.48× | 97.798% | 575 | 27.83× | 97.798% |
| World model | 426 | 18.78× | 99.231% | 461 | 34.71× | 99.631% |

With 32 channels, context wrote the smallest packet even though
the world model predicted more cells correctly. With 64 channels,
the world model wrote the smallest packet. Choose by the whole
packet size when storage is the priority.

### Generated SpikeInterface rasters

SpikeInterface 0.106.2 generated one segment per case at 30,000 samples
per second with a 4 ms refractory period. Each column retains one
unit's spike times on that clock, including units that never fire.
The rates below are generator settings. ISI with variable-length
integers and automatic ISI tied for the smallest packet in each case.

| Seed | Duration | Sorted units | Rates | Spikes | Input bits | Packet bytes | Ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 2 s | 10 | 1–5 Hz | 68 | 600,000 | 164 | 457.32× |
| 43 | 2 s | 50 | 0.5–3 Hz | 175 | 3,000,000 | 452 | 829.65× |
| 44 | 1 s | 100 | 1–10 Hz | 588 | 3,000,000 | 1,293 | 290.02× |

A finer clock increases the number of silent cells for the same
events. These ratios describe the generated time grids. For lossless
compression of electrode voltages, see the [whole waveform containers](#whole-waveform-containers).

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
1,959 → 1,953 cells and 2,138 → 2,132 wire bits. The optimised netlist emits
128 addresses in 128 service cycles after one capture cycle and passes the
148-case trace; all 186 optimisation-equivalence cells are proven. See the
[dated synthesis observations](../hardware/SYNTHESIS_RESULTS.md) and
[source-bound report](https://github.com/anulum/sc-neurocore/blob/main/hdl/reports/yosys_aer_encoder_2026-10-07.json).
Board frequency and energy are outside these generic synthesis observations.

1024-channel codec estimate: ~406K gates, ~0.02 mm^2 at 7nm.

### WaveformCodec: Raw Electrode Compression

The [whole-container WFC2 comparison](#whole-waveform-containers) reports
packet bytes, reconstruction error and historical processing times
for the complete mono challenge recording and the 64-channel EEG recording.
The [synthetic electrode comparison](../guides/bci_codec.md#electrode-packet-size-and-reconstruction-error)
uses 1,024 channels at two packet lengths. It compares payload rates and
sample errors for three background precisions in Python and Rust.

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

## Synthesis on a shared host (2026-12-30)

All four designs completed synthesis from a shell without a terminal.
The parent process had `COLUMNS=80` and a long temporary path. Each
Yosys process ran in a separate scratch directory with `COLUMNS=4096`.
A narrow line can wrap ABC's script path and leave the mapper waiting
for input. The width setting belongs to the child process.

### What changed between mappers

We synthesised the same RTL with Yosys 0.33 (`2584903a060`) and
0.70+post (`0c11ea09`). For each version the final text report agreed
with the total from `stat -json`. The full design count includes every
instance of a repeated submodule.

| Top module | Generic cells with 0.33 | Generic cells with 0.70+post |
| --- | ---: | ---: |
| `neuro_safe_monitor` | 347 | 295 |
| `sc_aer_priority_queue` | 6,364 | 4,672 |
| `adc_to_spike_quantiser` | 7,679 | 1,662 |
| `sc_dcls_layer_core` | 106,003 | 15,230 |

These counts depend on the mapper. They cannot predict the number of
LUTs on a device, the routed clock frequency or power consumption.
For a design change, rerun both inputs with the same toolchain.

### Reference runs

Python 3.14.11 had affinity to all 24 logical CPUs. The three reference
drivers each ran 100 passes of 4,096 inputs. The table gives the median
of the per-pass times divided by the number of inputs. Each file in
`benchmarks/results/` records source digests and host load. The Python
drivers report synthesis and proof times separately from reference times.

| Reference and output file | Median per input | Checks |
| --- | ---: | --- |
| Queue, `local_python_2026-12-30_aer_priority_queue.json` | 17.944 µs | No priority or FIFO violations in the separate ordering run |
| Quantiser, `local_python_2026-12-30_adc_to_spike_quantiser.json` | 11.153 µs | 50,400 spikes over 409,600 samples |
| DCLS Q8.8, `local_python_2026-12-30_dcls_q88.json` | 19.003 µs | 2,808,700 active taps, zero overflows |
| DCLS Q8.8, `local_rust_2026-12-30_dcls_q88.json` | 152.828 ns | 2,808,700 active taps, zero overflows |

The queue measurement includes draining a 64-slot queue. All 100 passes
set the sticky event-drop flag. The deadline probe also fired 100 times.
Each count tells how many passes saw the condition. An independent queue
with room for the whole input checks priority and FIFO order.

SymbiYosys 0.70 and cvc5 1.1.2 completed the quantiser's bounded and
cover tasks to depth 18 and the DCLS bounded check to depth 16.
Python and PyTorch 2.16.0+cpu agreed in all five deterministic DCLS
cases. Rust ran on CPUs 10 and 11 and reports the median over seven
runs of 100 passes. The command in the DCLS guide gave 183.063 ns per
input on a second run with the same binary. Both runs matched Python's
active tap and overflow counts and its zero XOR checksum. The Rust record
includes both timing distributions. The variation on a shared host
precludes a production speed comparison.

The generator means in `bench_hdl_gen.json` were 287.169 µs for the
three-layer Verilog design, 1.868 ms for a 16 × 16 SPICE crossbar and
21.172 ms for a 64 × 64 crossbar. A separate Yosys process synthesised
the monitor in 0.560 s.

To reproduce the runs, follow the [generator example](../api/hdl_gen.md#7-verified-benchmarks),
[queue](../hardware/aer_priority_queue.md#reproducing-the-queue-measurement),
[quantiser](../hardware/adc_to_spike_quantiser.md#reproduce-the-benchmark)
and [DCLS](../compiler/dcls_rtl.md#validation) instructions.

## ADC-to-spike quantiser (2026-11-19)

Artefact: `benchmarks/results/local_python_2026-11-19_adc_to_spike_quantiser.json` (earlier baseline retained at `benchmarks/results/local_python_2026-06-04_adc_to_spike_quantiser.json`).

This benchmark exercises the ADC-to-spike sensor-ingress contract across the active Python and SystemVerilog surfaces after the signed clamp, arithmetic rounding shift, `abs_q(Q_MIN)` magnitude, and two-instance (`ADC_WIDTH=12` and down-scaled `ADC_WIDTH=6`, `bmc` and `cover` depth 18) formal harness updates. The run executed on a dual-socket `Intel Xeon E5-2640 @ 2.50 GHz` server (24 logical CPUs) pinned via `taskset` to cores `10-11` (`nice 19`) under concurrent load (`load_average = 78.67, 73.15, 70.05`; `benchmark_isolation_mode=non-isolated-shared-host`, `runtime_cpuset_shield_claimed=false`).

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

This benchmark exercises the DCLS Q8.8 scalar layer contract across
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

These timings predate the [full-mode encoder with electrode feedback](#whole-waveform-containers).
Use the current packet and file sizes above for that encoder.

The installed API ran seven paired round trips per workload on the
[Linux workstation](#linux-codec-measurement-conditions). The Rust path
includes Python entry-point overhead. The record lists native scope by case.
[Linux samples and source digests](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/results/installed_codec_backends.json).

| Codec, variant and workload | Python ms | Rust ms |
|---|---:|---:|
| isi/lossless/auto | 0.43457 | 0.14484 |
| isi/lossless/varint | 0.36775 | 0.08539 |
| isi/lossless/huffman | 0.43436 | 0.13561 |
| delta/lossless/lossless | 0.94489 | 0.23368 |
| isi/lossy/auto | 0.48124 | 0.15178 |
| isi/lossy/varint | 0.40118 | 0.08145 |
| isi/lossy/huffman | 0.43759 | 0.13465 |
| delta/lossy/lossy | 0.76273 | 0.14329 |
| predictive/ema/lossless | 16.55062 | 0.38743 |
| predictive/ema/lossy | 3.99526 | 0.45182 |
| predictive/lfsr/lossless | 19.00878 | 0.30275 |
| predictive/lfsr/lossy | 5.11322 | 0.41858 |
| predictive/context/lossless | 9.21026 | 0.52902 |
| predictive/context/lossy | 4.00292 | 0.47850 |
| predictive/world_model/lossless | 147.41436 | 126.29505 |
| predictive/world_model/lossy | 26.21155 | 24.67521 |
| streaming/lossless/container | 2.36999 | 0.16035 |
| streaming/lossless/frames | 1.96443 | 0.42749 |
| aer/lossless/events | 0.81986 | 0.10463 |
| aer/lossless/silences | 0.81397 | 0.11889 |
| waveform/spike/spike | 73.98976 | 1.30197 |
| waveform/waveform/waveform | 29.35589 | 1.47272 |
| waveform/full/full | 321.37442 | 3.11521 |
| waveform/lossless/lossless | 5227.84949 | 28.64301 |
| waveform/lossless_rice/lossless_rice | 1231.18279 | 36.30484 |
| lossless_stream/lossless/partial tail | 9650.71866 | 101.65262 |
| spike_events/bin/bin | 291.12966 | 4.31320 |
| spike_events/sample/sample | 439.69306 | 3.86535 |

### Earlier MSI Linux measurements

The matched release wheels ran on MSI Linux with Intel(R) Core(TM) i7-8750H CPU @ 2.20GHz,
31.18 GiB visible RAM, Linux
`7.0.0-44-generic`, CPython 3.12.3, NumPy
2.5.4, SciPy 1.18.1 and Rust 1.100.1 in release mode.
The benchmark used one numerical and Rayon thread, logical CPU 4 on
sibling pair 4 / 10, and Cooler Boost. Unrelated work averaged
0.8% of one logical CPU across the run.

The raster codecs used a deterministic 1,027-row, three-channel LIF
simulation. Waveform and event codecs used all 98,689 samples of the
mono PCM16 challenge recording at 19,531 Hz. Each entry is the median
of seven alternating runs per backend after warmup. The timed round
trip includes construction, encoding, decoding and output checks.
The Rust column uses the engine through the same public Python entry
points. Both backends used mandatory dependencies.

| Codec | Variant | Workload | Python median (ms) | Rust median (ms) | Encoded bytes |
| --- | --- | --- | ---: | ---: | ---: |
| `isi` | `lossless` | auto | 0.278 | 0.083 | 121 |
| `isi` | `lossless` | varint | 0.237 | 0.058 | 193 |
| `isi` | `lossless` | huffman | 0.276 | 0.082 | 121 |
| `delta` | `lossless` | lossless | 0.550 | 0.119 | 257 |
| `isi` | `lossy` | auto | 0.315 | 0.085 | 120 |
| `isi` | `lossy` | varint | 0.261 | 0.059 | 192 |
| `isi` | `lossy` | huffman | 0.315 | 0.085 | 120 |
| `delta` | `lossy` | lossy | 0.501 | 0.113 | 166 |
| `predictive` | `ema` | lossless | 7.869 | 0.145 | 141 |
| `predictive` | `ema` | lossy | 2.301 | 0.182 | 156 |
| `predictive` | `lfsr` | lossless | 14.240 | 0.170 | 129 |
| `predictive` | `lfsr` | lossy | 3.728 | 0.199 | 144 |
| `predictive` | `context` | lossless | 5.680 | 0.253 | 126 |
| `predictive` | `context` | lossy | 1.669 | 0.215 | 160 |
| `predictive` | `world_model` | lossless | 52.505 | 40.136 | 136 |
| `predictive` | `world_model` | lossy | 13.380 | 10.301 | 179 |
| `streaming` | `lossless` | container | 1.611 | 0.073 | 561 |
| `streaming` | `lossless` | frames | 1.264 | 0.232 | 542 |
| `aer` | `lossless` | events | 0.420 | 0.063 | 563 |
| `aer` | `lossless` | silences | 0.415 | 0.062 | 563 |
| `waveform` | `spike` | spike | 18.009 | 1.048 | 45 |
| `waveform` | `waveform` | waveform | 18.544 | 1.116 | 63 |
| `waveform` | `full` | full | 79.212 | 2.085 | 3,613 |
| `waveform` | `lossless` | lossless | 2,409.856 | 10.314 | 53,481 |
| `waveform` | `lossless_rice` | lossless_rice | 75.781 | 17.614 | 56,453 |
| `lossless_stream` | `lossless` | partial tail | 3,707.448 | 33.070 | 152,141 |
| `spike_events` | `bin` | bin | 240.951 | 2.413 | 2,680 |
| `spike_events` | `sample` | sample | 239.942 | 2.571 | 2,686 |

All 28 cases preserved the historical packet bytes, and the installed
backends decoded each other's packets to the same arrays. Separate
installed runs qualified the base-only and matched wheels on the
recorded and simulated inputs. The synthetic workloads also ran with
the compression extra and an older engine wheel.

[Linux raw samples and installation receipts](https://github.com/anulum/sc-neurocore/blob/910917f380100154c5593a915e8c2bfab428f807/benchmarks/results/installed_codec_backends.json)
include wheel hashes, source digests and per-backend dispersion.
Cooler Boost was enabled in both MSI runs. Compare Python and Rust
within each run, since CPU clock speeds can vary between runs.
[Previous MSI measurements](https://github.com/anulum/sc-neurocore/blob/bbc2ef9a2ef525f04d95bf0e945fc949f5438821/benchmarks/results/installed_codec_backends.json).
[Reproduction commands](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/README.md#installed-codec-catalogue).

## Windows codec workflows

These timings predate the [full-mode encoder with electrode feedback](#whole-waveform-containers).
Use the current packet and file sizes above for that encoder.

Tests ran on an Intel Core i7-8750H at 2.20 GHz (6 cores, 12 logical
processors, 31.1 GiB visible memory) under Windows 11 Home build 26300.
CPython 3.14.10 and the matching Rust extension used logical CPU 4.
Each numerical library and Rayon used one thread. The environment
contained neither the optional Zstandard package nor PyWavelets.
The API, waveform and CLI runs were sequential. Waveform measurements
used logical CPU 8. The active Windows power plan was Razer Cortex.
Other applications remained active. Host load was 7% before the API
run and 5% after it. Both CLI samples showed 5% load.
All times below are medians. Compare backends within each workload.

### Installed round trips

The installed API ran each backend seven times on each workload.
The [installation record](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/results/installed_codec_windows.json)
identifies the challenge WAV by SHA-256 and lists the actual native scope.
A ratio above one means the Rust path took less time.

| Installed workload | Python ms | Rust ms | Python / Rust |
|---|---:|---:|---:|
| isi/lossless/auto | 0.3433 | 0.1004 | 3.42 |
| isi/lossless/varint | 0.2875 | 0.0683 | 4.21 |
| isi/lossless/huffman | 0.3249 | 0.0961 | 3.38 |
| delta/lossless/lossless | 0.6406 | 0.1396 | 4.59 |
| isi/lossy/auto | 0.3792 | 0.1048 | 3.62 |
| isi/lossy/varint | 0.3183 | 0.0699 | 4.55 |
| isi/lossy/huffman | 0.4055 | 0.1005 | 4.03 |
| delta/lossy/lossy | 0.5717 | 0.1315 | 4.35 |
| predictive/ema/lossless | 10.3946 | 0.2025 | 51.33 |
| predictive/ema/lossy | 2.8282 | 0.2383 | 11.87 |
| predictive/lfsr/lossless | 15.1282 | 0.2274 | 66.53 |
| predictive/lfsr/lossy | 4.1226 | 0.2460 | 16.76 |
| predictive/context/lossless | 6.3379 | 0.3033 | 20.90 |
| predictive/context/lossy | 1.9304 | 0.2480 | 7.78 |
| predictive/world_model/lossless | 58.5692 | 47.4789 | 1.23 |
| predictive/world_model/lossy | 15.1791 | 11.9765 | 1.27 |
| streaming/lossless/container | 1.7339 | 0.0977 | 17.75 |
| streaming/lossless/frames | 1.3526 | 0.2801 | 4.83 |
| aer/lossless/events | 0.5359 | 0.0744 | 7.20 |
| aer/lossless/silences | 0.4701 | 0.0704 | 6.68 |
| waveform/spike/spike | 21.2475 | 1.0388 | 20.45 |
| waveform/waveform/waveform | 21.3451 | 1.3132 | 16.25 |
| waveform/full/full | 95.5070 | 3.0007 | 31.83 |
| waveform/lossless/lossless | 2103.3379 | 11.0815 | 189.81 |
| waveform/lossless_rice/lossless_rice | 139.0575 | 21.1898 | 6.56 |
| lossless_stream/lossless/partial tail | 3371.4080 | 37.4538 | 90.02 |
| spike_events/bin/bin | 183.7060 | 2.6228 | 70.04 |
| spike_events/sample/sample | 194.4038 | 2.7921 | 69.63 |

### Command and file timings

The first two columns give the median sum of encode and decode times
inside the [benchmark command](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/results/codec_cli_windows.json).
The last two include two fresh processes, framed file creation, verified
decoding and NPZ export with normal filesystem caching. Each backend ran
five times per input. The [file record](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/results/codec_file_workflows_windows.json)
contains elapsed times. Peak RSS was unavailable on Windows.
Host load was 0% at the first file workflow sample and 14% at the last.
The median of the 28 Python to Rust file time ratios was 1.008. Rust
took less time in 20 cases. The median API ratio was 7.493. The two
tests cover different operations and inputs.

| Input and codec | Python codec ms | Rust codec ms | Python file ms | Rust file ms |
|---|---:|---:|---:|---:|
| aer/lossless | 0.46460 | 0.04450 | 982.32510 | 991.30450 |
| delta/lossless | 0.69680 | 0.10900 | 980.40260 | 973.84340 |
| delta/lossy | 0.68890 | 0.10620 | 976.09730 | 975.63200 |
| isi/lossless | 0.30680 | 0.06060 | 975.46420 | 980.71580 |
| isi/lossy | 0.31200 | 0.05990 | 978.29910 | 985.15030 |
| lossless_stream/lossless | 5045.39280 | 27.61540 | 6069.99910 | 1017.02930 |
| predictive/ema | 9.64050 | 0.15520 | 989.82290 | 980.90660 |
| predictive/lfsr | 14.20300 | 0.15520 | 1002.16190 | 972.77090 |
| predictive/context | 6.07240 | 0.24070 | 985.53260 | 989.44340 |
| predictive/world_model | 55.07270 | 43.88730 | 1061.79360 | 1046.74690 |
| spike_events/bin | 302.33590 | 2.75760 | 1294.47360 | 983.96720 |
| spike_events/sample | 301.08640 | 2.77390 | 1296.66150 | 996.89190 |
| streaming/lossless | 3.07710 | 0.05910 | 972.95620 | 971.20620 |
| waveform/full | 84.61650 | 7.64120 | 1116.45610 | 989.60190 |
| waveform/waveform | 42.70450 | 4.01900 | 1079.70250 | 987.24690 |
| waveform/spike | 41.55880 | 1.71840 | 1080.12150 | 983.96220 |
| waveform/lossless | 5681.34450 | 41.87990 | 6695.62550 | 1036.31310 |
| waveform/lossless_rice | 299.36840 | 36.62420 | 1382.09270 | 1029.55450 |
| RLE aer/lossless | 0.46480 | 0.06090 | 980.34170 | 978.13180 |
| RLE delta/lossless | 0.68800 | 0.11630 | 975.21300 | 972.14240 |
| RLE delta/lossy | 0.70520 | 0.12000 | 973.42640 | 975.73350 |
| RLE isi/lossless | 0.31370 | 0.06500 | 978.44790 | 976.40640 |
| RLE isi/lossy | 0.31750 | 0.06220 | 975.11510 | 978.13070 |
| RLE predictive/ema | 9.34560 | 0.12550 | 975.64000 | 977.80530 |
| RLE predictive/lfsr | 14.17830 | 0.15560 | 994.75140 | 982.88440 |
| RLE predictive/context | 6.11640 | 0.23040 | 980.88300 | 969.42470 |
| RLE predictive/world_model | 55.79680 | 43.33830 | 1059.92400 | 1049.51120 |
| RLE streaming/lossless | 3.00910 | 0.05380 | 975.98270 | 976.09760 |

The seeded simulation uses the same five repetitions per backend.

| Simulation | Python ms | Rust ms | Python / Rust |
|---|---:|---:|---:|
| Export, verify and decode | 68.1654 | 38.1779 | 1.79 |

The earlier full and waveform writers used the standard library
Zstandard implementation on this interpreter. Their payloads
measured 9,894 and 792 bytes respectively. Both backends matched the
reference for that compression format.

All 28 NPZ exports had the same size on Windows and Linux. The digests
matched for the array names, data types, shapes and values. Those
digests exclude ZIP metadata, which can vary between systems.

Of the 28 framed recordings, 27 matched byte for byte. The full
waveform recording measured 10,104 bytes on Windows and 9,798 on Linux.

## Recording codec command-line benchmarks

These timings predate the [full-mode encoder with electrode feedback](#whole-waveform-containers).
Use the current packet and file sizes above for that encoder.

The [Linux workstation](#linux-codec-measurement-conditions) ran five paired
trials per input. Each median sums encoding and decoding within a trial
and excludes interpreter startup. The last row measures the seeded simulation
workflow including file operations.
[Linux samples and source digests](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/results/codec_cli_backends.json).

| Codec and variant | Python ms | Rust ms |
|---|---:|---:|
| aer/lossless | 2.99106 | 0.07878 |
| delta/lossless | 0.97727 | 0.26394 |
| delta/lossy | 1.15678 | 0.19604 |
| isi/lossless | 0.67902 | 0.14854 |
| isi/lossy | 0.58455 | 0.13627 |
| lossless_stream/lossless | 20782.20432 | 77.45735 |
| predictive/ema | 64.41472 | 3.58425 |
| predictive/lfsr | 42.41636 | 0.30633 |
| predictive/context | 14.69879 | 0.42254 |
| predictive/world_model | 112.85262 | 74.04781 |
| spike_events/bin | 545.20538 | 7.76437 |
| spike_events/sample | 620.05783 | 3.54853 |
| streaming/lossless | 5.63000 | 0.13994 |
| waveform/full | 177.86485 | 9.04520 |
| waveform/waveform | 82.89757 | 4.44149 |
| waveform/spike | 121.75646 | 2.17311 |
| waveform/lossless | 18239.30981 | 137.42768 |
| waveform/lossless_rice | 980.39600 | 114.38453 |
| RLE aer/lossless | 21.24536 | 0.13373 |
| RLE delta/lossless | 3.05790 | 0.27478 |
| RLE delta/lossy | 1.14707 | 0.28640 |
| RLE isi/lossless | 0.76902 | 0.17194 |
| RLE isi/lossy | 0.57603 | 0.13586 |
| RLE predictive/ema | 73.92433 | 0.28484 |
| RLE predictive/lfsr | 41.98255 | 0.39325 |
| RLE predictive/context | 14.47333 | 0.43824 |
| RLE predictive/world_model | 242.07993 | 78.88395 |
| RLE streaming/lossless | 4.08208 | 0.09536 |
| Simulation export, verify and decode | 223.73796 | 135.10716 |

### Earlier MSI Linux measurements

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
with one BLAS, OpenMP and Rayon thread and Cooler Boost enabled.
The sibling CPU was busy 0.9% of the time. The optional PyWavelets and Zstandard
packages were absent.

The timed sections cover the codec calls. File reads, hashing and output
publication are outside the measurement.

| Codec family | Variant | Python encode / decode (ms) | Rust encode / decode (ms) | Payload bytes |
| --- | --- | ---: | ---: | ---: |
| `aer` | `lossless` | 0.147 / 0.258 | 0.052 / 0.008 | 563 |
| `delta` | `lossless` | 0.256 / 0.376 | 0.055 / 0.034 | 277 |
| `delta` | `lossy` | 0.245 / 0.339 | 0.055 / 0.036 | 277 |
| `isi` | `lossless` | 0.131 / 0.134 | 0.036 / 0.014 | 121 |
| `isi` | `lossy` | 0.126 / 0.139 | 0.037 / 0.015 | 121 |
| `lossless_stream` | `lossless` | 3,166.547 / 2,986.540 | 15.183 / 12.892 | 167,436 |
| `predictive` | `ema` | 4.401 / 3.626 | 0.087 / 0.029 | 141 |
| `predictive` | `lfsr` | 6.914 / 6.141 | 0.094 / 0.032 | 129 |
| `predictive` | `context` | 2.838 / 2.710 | 0.143 / 0.081 | 126 |
| `predictive` | `world_model` | 26.608 / 24.299 | 20.583 / 19.069 | 136 |
| `spike_events` | `bin` | 416.280 / 4.092 | 2.595 / 0.121 | 347 |
| `spike_events` | `sample` | 412.052 / 4.139 | 2.595 / 0.144 | 347 |
| `streaming` | `lossless` | 0.572 / 2.254 | 0.036 / 0.011 | 678 |
| `waveform` | `full` | 64.704 / 7.488 | 3.520 / 0.753 | 9,588 |
| `waveform` | `waveform` | 39.957 / 1.107 | 2.286 / 0.422 | 792 |
| `waveform` | `spike` | 36.371 / 0.473 | 1.454 / 0.237 | 576 |
| `waveform` | `lossless` | 3,321.082 / 3,158.034 | 21.448 / 15.991 | 175,927 |
| `waveform` | `lossless_rice` | 266.480 / 19.194 | 32.272 / 5.464 | 186,179 |

The ten raster variants also ran with the equivalent legacy BCI RLE
input. Their packet and decoded digests matched the NumPy input.
The timed sections exclude legacy RLE reading.

Run `sc-neurocore codec benchmark` with `--backend compare`,
`--repetitions 5` and `--frame-rows 4096` for the selected family and
variant. For legacy inputs, supply `--legacy-rle` with the original row
and channel counts. See the
[recording codec commands](../guides/spike_codec_cli.md#measure-both-backends)
for setup.

[Linux command-line results](https://github.com/anulum/sc-neurocore/blob/910917f380100154c5593a915e8c2bfab428f807/benchmarks/results/codec_cli_backends.json) retain per-run
times, input and output digests, wheel and source hashes, hardware
settings and the effective Rust acceleration scope.
[Historical CLI and simulation measurements](https://github.com/anulum/sc-neurocore/blob/d034b97ffd442f0ec5299d29b46eface34660c35/benchmarks/results/codec_cli_backends.json).

To reproduce the full normal and legacy CLI matrix and the seeded
simulation, run the
[benchmark suite](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/README.md#recording-codec-command-line)
against the same installed wheel pair.

### Verify nine requests in one process

For short recordings, starting a new process for every file takes most
of the elapsed time. [Batch verification](../guides/spike_codec_cli.md#verify-several-recordings-in-one-process)
checks the same bytes in order and starts the interpreter once.
All nine indexed receipts matched individual verification, including
a repeated path. These ratios apply to this command workload. They
do not measure an improvement in decoder throughput.

| Backend | Nine processes (ms) | One process (ms) | Wall time ratio | Child CPU seconds, nine / one |
| --- | ---: | ---: | ---: | ---: |
| Python | 3,370.98 | 377.58 | 8.93× | 3.345 / 0.376 |
| Rust | 3,516.24 | 390.44 | 9.01× | 3.503 / 0.389 |

Medians cover seven pairs after one warmup pair. The batch ran first
in the first measured pair. Order alternated thereafter. Wall time
includes launching the installed commands and parsing their JSON.
The parent measured child user and system CPU time separately from
wall time. The MSI used an Intel Core i7-8750H, logical CPU 4, Linux
7.0.0-44-generic, the powersave governor, CPython 3.12.16 and NumPy
2.5.4. OpenBLAS, OpenMP and Rayon each used one thread. Python ran
without the engine wheel. Rust used the release engine.

| Backend | Processes | Elapsed milliseconds in measurement order |
| --- | --- | --- |
| Python | nine | 3350.679, 3370.981, 3344.058, 3353.358, 3383.076, 3389.948, 3381.669 |
| Python | one | 380.245, 369.233, 370.187, 377.579, 388.094, 374.816, 381.383 |
| Rust | nine | 3478.927, 3522.034, 3516.240, 3532.605, 3520.424, 3507.193, 3507.525 |
| Rust | one | 384.676, 394.517, 381.346, 390.445, 393.276, 385.158, 392.487 |

To reproduce the input, for each integer `i` from 0 through 7, save
`(np.random.default_rng(i).random((129 + i, 4)) < (0, .01, .4, 1)[i % 4]).astype(np.int8)`
to NPY. Encode with 64 rows per frame using `aer` for even indices
and `isi` for odd indices. Pass paths 0 through 7 and then path 0
again to `codec verify-many`. Compare with nine calls to `codec verify`
in that order. Set the same explicit backend for every command.
Reuse the files across runs and exclude encoding from both times.

### Frame lifetime during verification

Both readers drop their references to the previous packet and decoded
arrays before reading another frame. The comparison uses the same MSI,
CPU affinity, thread settings and CPython 3.12.16 as the nine-request
test. Both versions used the installed CLI dispatcher in a warm process
and verified the same AER bytes. The first number in each pair is the
[previous reader](https://github.com/anulum/sc-neurocore/tree/b0d365ddee520e66def8a7ff6dff4ac2f474ed26).
The second includes the updated export path. Verification skips output,
so these runs check for regressions unrelated to array writes. See the
[original reader comparison](https://github.com/anulum/sc-neurocore/blob/b0d365ddee520e66def8a7ff6dff4ac2f474ed26/docs/benchmarks/BENCHMARKS.md#frame-lifetime-during-verification)
for the effect of releasing decoded frames.

| Raster | Backend | Peak traced allocations, before / after (KiB) | Wall time, before / after (ms) |
| --- | --- | ---: | ---: |
| Silent | Python | 1,273.4 / 1,274.1 | 7.03 ± 0.13 / 7.19 ± 0.16 |
| Silent | Rust | 254.3 / 255.2 | 7.48 ± 0.53 / 7.08 ± 0.09 |
| Every 32nd value | Python | 1,357.3 / 1,358.1 | 132.63 ± 2.56 / 129.50 ± 2.00 |
| Every 32nd value | Rust | 335.9 / 338.1 | 8.77 ± 0.08 / 8.50 ± 0.15 |

For each recording, start with a zeroed 49,159 × 64 int8 raster. For
the second input set every 32nd value to one in row-major order,
starting at index zero. Encode with `aer` and 16,384 rows per frame.
This yields three full frames and a seven-row tail. Warm the installed
`sc_neurocore.cli.main` once per input, then invoke it with
`codec verify FILE --backend BACKEND` and parse the JSON receipt.
Alternate version order, starting with the previous version.

Wall time gives the median and median absolute deviation of seven
untraced runs. Measure allocations separately by starting Python's
`tracemalloc` after warmup and taking the median of three peaks.
These numbers include argument parsing. They exclude untracked native
allocations, so use them to compare versions within a backend.
Neither the allocator peak nor the decoded frame size bounds process RSS.

### Decoded array export

The NPZ writer sends the first array straight to the archive. Further
arrays wait in temporary files until their turn. The single-array NPY
case serves as a control. Both writers use the array buffer directly
when data already have the required type and C layout.

Each pair compares the [previous export](https://github.com/anulum/sc-neurocore/tree/b0d365ddee520e66def8a7ff6dff4ac2f474ed26)
with the streaming export. All decoded NPY members matched byte for
byte across versions and backends. Each archive also passed a CRC check.

| Output | Backend | Bytes read, before / after | Bytes written, before / after | Wall time, before / after (ms) |
| --- | --- | ---: | ---: | ---: |
| Raster NPY | Python | 463 / 463 | 8,389,184 / 8,389,184 | 22.58 ± 0.31 / 18.21 ± 0.09 |
| Raster NPY | Rust | 463 / 463 | 8,389,184 / 8,389,184 | 22.19 ± 0.10 / 18.03 ± 0.12 |
| Raster NPZ | Python | 8,389,659 / 466 | 16,778,526 / 8,389,342 | 29.57 ± 0.30 / 20.83 ± 0.10 |
| Raster NPZ | Rust | 8,389,659 / 466 | 16,778,526 / 8,389,342 | 28.22 ± 0.12 / 19.97 ± 0.27 |
| Waveform NPZ | Python | 970,178 / 202,045 | 1,920,812 / 1,152,684 | 22.61 ± 0.13 / 21.93 ± 0.10 |
| Waveform NPZ | Rust | 970,178 / 202,045 | 1,920,812 / 1,152,684 | 16.01 ± 0.20 / 14.79 ± 0.25 |

Run the installed `sc_neurocore.cli.main` with `codec decode FILE OUTPUT
--backend BACKEND` on the same MSI and Python environment as the
nine-request test. For the raster, encode a zeroed 131,079 × 64 int8
array with `aer` and 16,384 rows per frame. For the two-field archive,
encode [the PCM16 fixture](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/fixtures/codec_cli_pcm16.wav)
with `waveform`, variant `full`, and 4,096 rows per frame. Use the Python
encoder once and reuse its packet files for both decoders.

Warm up once per case and remove the output before timing each export.
Time the command and JSON parsing, then check the output separately.
Alternate version order over seven pairs, starting with the previous
version. Times give the median and median absolute deviation. Byte
counts are median changes in the Linux process counters `rchar` and
`wchar` from `/proc/self/io`. They include temporary file traffic and
small bookkeeping reads. Filesystem caching affects physical disk I/O,
which these counters cannot measure.

## Cold-process codec file workflows

These timings predate the [full-mode encoder with electrode feedback](#whole-waveform-containers).
Use the current packet and file sizes above for that encoder.

On the [Linux workstation](#linux-codec-measurement-conditions), each pair
starts separate encoder and decoder processes and includes file publication
and NPZ export. The table reports medians of five pairs per backend.
The Linux and Windows file runs used the same CLI reference. The two
Python wheels had identical package files. Only metadata line endings
and the corresponding wheel records differed. The native extension
was built separately for each platform.

Rust took less time in 15 of the 28 Linux file workflows. The median
of the 28 ratios of Python to Rust median times was 1.043, compared
with 8.604 for the installed API. The API and file tests use different
workloads. All 28 decoded exports matched Windows byte for byte.
The full waveform case produced different frame sizes with zlib on
Linux and Zstandard on Windows.
[Linux samples and source digests](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/results/codec_file_workflows.json).

| Codec and variant | Python ms | Rust ms |
|---|---:|---:|
| aer/lossless | 4438.31226 | 5384.60625 |
| delta/lossless | 3878.47160 | 3751.97598 |
| delta/lossy | 5976.58199 | 5538.48099 |
| isi/lossless | 11494.45332 | 8615.63715 |
| isi/lossy | 8529.27498 | 8622.23399 |
| lossless_stream/lossless | 33193.85279 | 4595.46622 |
| predictive/ema | 7792.44227 | 6524.77167 |
| predictive/lfsr | 4350.10620 | 6061.21451 |
| predictive/context | 5891.60103 | 5602.37206 |
| predictive/world_model | 4009.82416 | 2983.70321 |
| spike_events/bin | 5038.66176 | 7358.44118 |
| spike_events/sample | 5673.12718 | 7643.65347 |
| streaming/lossless | 3981.28689 | 3607.89221 |
| waveform/full | 5309.90206 | 4771.06348 |
| waveform/waveform | 3861.44842 | 4935.54989 |
| waveform/spike | 4147.22662 | 5482.88610 |
| waveform/lossless | 24072.81141 | 5940.92336 |
| waveform/lossless_rice | 5052.92705 | 4216.88198 |
| RLE aer/lossless | 3984.57683 | 2547.44991 |
| RLE delta/lossless | 3595.21169 | 3418.04988 |
| RLE delta/lossy | 2492.16755 | 3025.02637 |
| RLE isi/lossless | 4844.70625 | 2903.91189 |
| RLE isi/lossy | 2770.83651 | 2839.96554 |
| RLE predictive/ema | 2621.96371 | 3365.90547 |
| RLE predictive/lfsr | 2066.27132 | 2328.32719 |
| RLE predictive/context | 3105.00276 | 3114.76358 |
| RLE predictive/world_model | 2658.52910 | 2184.85005 |
| RLE streaming/lossless | 2912.38321 | 3138.12911 |

### Earlier MSI Linux measurements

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
with one numerical and Rayon thread and Cooler Boost. The
sibling logical CPU 10 averaged 1.4% activity over the run.

The stage columns show median milliseconds. Each total is the median
of the five paired sums ± the median absolute deviation in milliseconds.
Five samples describe run-to-run variation and cannot establish tail latency.
Peak RSS is the largest observed MiB
across the five encoder and five decoder processes for each backend.
Framed bytes include the recording header, all frame lengths and digest.

| Input | Codec / variant | Python encode / decode (ms) | Rust encode / decode (ms) | Python total (ms) | Rust total (ms) | Python / Rust peak RSS (MiB) | Framed bytes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NPY | `aer` / `lossless` | 657.77 / 661.91 | 666.86 / 665.77 | 1,320.14 ± 4.13 | 1,328.26 ± 2.06 | 73.6 / 73.6 | 726 |
| NPY | `delta` / `lossless` | 672.82 / 661.18 | 659.63 / 655.63 | 1,343.54 ± 11.46 | 1,318.74 ± 8.32 | 74.9 / 74.1 | 442 |
| NPY | `delta` / `lossy` | 663.13 / 665.35 | 666.71 / 667.93 | 1,330.91 ± 2.88 | 1,332.96 ± 1.69 | 74.8 / 74.1 | 439 |
| NPY | `isi` / `lossless` | 666.01 / 665.60 | 664.47 / 669.86 | 1,326.90 ± 4.70 | 1,330.50 ± 7.21 | 73.6 / 74.0 | 284 |
| NPY | `isi` / `lossy` | 661.67 / 666.88 | 657.20 / 658.75 | 1,331.18 ± 8.61 | 1,316.35 ± 7.63 | 73.6 / 74.0 | 281 |
| PCM16 WAV | `lossless_stream` / `lossless` | 3,770.24 / 3,615.33 | 678.25 / 674.65 | 7,385.57 ± 20.65 | 1,352.90 ± 14.05 | 81.3 / 74.2 | 167,657 |
| NPY | `predictive` / `ema` | 662.76 / 657.50 | 666.13 / 672.70 | 1,320.25 ± 2.26 | 1,335.49 ± 4.37 | 74.2 / 74.1 | 306 |
| NPY | `predictive` / `lfsr` | 670.91 / 672.17 | 659.15 / 654.75 | 1,339.18 ± 13.80 | 1,313.62 ± 1.05 | 74.3 / 74.2 | 295 |
| NPY | `predictive` / `context` | 663.95 / 665.54 | 669.18 / 665.47 | 1,329.80 ± 3.89 | 1,334.65 ± 10.38 | 73.6 / 74.1 | 295 |
| NPY | `predictive` / `world_model` | 689.74 / 687.03 | 689.32 / 696.84 | 1,381.77 ± 5.15 | 1,390.68 ± 5.75 | 76.7 / 77.2 | 309 |
| PCM16 WAV | `spike_events` / `bin` | 1,084.09 / 668.88 | 670.49 / 667.67 | 1,755.09 ± 2.50 | 1,338.38 ± 9.09 | 74.2 / 74.3 | 560 |
| PCM16 WAV | `spike_events` / `sample` | 1,075.99 / 660.40 | 668.15 / 669.17 | 1,736.96 ± 3.84 | 1,339.12 ± 9.41 | 74.1 / 74.3 | 563 |
| NPY | `streaming` / `lossless` | 662.95 / 660.13 | 655.09 / 661.92 | 1,324.96 ± 10.61 | 1,318.65 ± 1.64 | 73.8 / 73.6 | 847 |
| PCM16 WAV | `waveform` / `full` | 772.23 / 677.42 | 675.72 / 663.73 | 1,451.38 ± 4.77 | 1,341.52 ± 16.20 | 81.1 / 73.8 | 9,798 |
| PCM16 WAV | `waveform` / `waveform` | 743.51 / 661.31 | 668.68 / 670.83 | 1,405.08 ± 1.15 | 1,339.51 ± 11.39 | 81.1 / 73.8 | 1,006 |
| PCM16 WAV | `waveform` / `spike` | 740.63 / 665.74 | 665.82 / 665.06 | 1,404.11 ± 7.63 | 1,335.20 ± 1.79 | 81.0 / 73.8 | 787 |
| PCM16 WAV | `waveform` / `lossless` | 4,044.58 / 3,816.52 | 688.85 / 690.31 | 7,861.10 ± 18.22 | 1,378.86 ± 9.57 | 84.2 / 74.1 | 176,141 |
| PCM16 WAV | `waveform` / `lossless_rice` | 969.28 / 680.64 | 691.79 / 661.78 | 1,649.93 ± 2.07 | 1,353.81 ± 2.73 | 83.9 / 74.0 | 186,398 |
| Legacy RLE | `aer` / `lossless` | 662.94 / 656.19 | 667.38 / 658.67 | 1,328.15 ± 10.02 | 1,329.87 ± 5.25 | 73.6 / 73.6 | 726 |
| Legacy RLE | `delta` / `lossless` | 661.79 / 658.71 | 658.71 / 668.12 | 1,320.71 ± 4.39 | 1,335.17 ± 2.47 | 74.7 / 74.1 | 442 |
| Legacy RLE | `delta` / `lossy` | 674.25 / 663.83 | 661.28 / 657.57 | 1,338.08 ± 7.72 | 1,316.49 ± 1.26 | 74.8 / 74.1 | 439 |
| Legacy RLE | `isi` / `lossless` | 662.26 / 659.47 | 668.81 / 670.16 | 1,323.28 ± 5.15 | 1,340.82 ± 9.05 | 73.5 / 74.1 | 284 |
| Legacy RLE | `isi` / `lossy` | 664.28 / 666.60 | 655.75 / 659.74 | 1,323.42 ± 5.61 | 1,319.84 ± 4.34 | 73.5 / 74.1 | 281 |
| Legacy RLE | `predictive` / `ema` | 673.31 / 663.52 | 673.71 / 659.46 | 1,342.95 ± 18.31 | 1,331.34 ± 2.13 | 74.3 / 74.2 | 306 |
| Legacy RLE | `predictive` / `lfsr` | 670.57 / 668.54 | 659.93 / 669.86 | 1,336.89 ± 10.20 | 1,330.37 ± 4.97 | 74.2 / 74.3 | 295 |
| Legacy RLE | `predictive` / `context` | 671.57 / 658.68 | 665.45 / 664.85 | 1,344.57 ± 11.77 | 1,332.60 ± 4.75 | 73.7 / 74.1 | 295 |
| Legacy RLE | `predictive` / `world_model` | 695.08 / 696.64 | 693.61 / 686.14 | 1,395.07 ± 5.90 | 1,379.76 ± 3.53 | 76.7 / 77.2 | 309 |
| Legacy RLE | `streaming` / `lossless` | 664.01 / 670.51 | 663.97 / 664.76 | 1,336.84 ± 4.12 | 1,323.72 ± 4.41 | 73.8 / 73.7 | 847 |

[Raw samples and provenance](https://github.com/anulum/sc-neurocore/blob/910917f380100154c5593a915e8c2bfab428f807/benchmarks/results/codec_file_workflows.json)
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
1.0% of the time during the second run.

Each column gives the median of the 28 per-case median round trips.
Each input counts once. The last column counts cases with a lower
median after precompilation. The CPU started at
41 °C in the first run and 79 °C in the second, immediately after
precompilation. The first run ended at 59 °C and the second at 58 °C.
The runs were sequential, so
temperature and filesystem caching could also affect the difference.

| Backend | No precompiled modules (ms) | Precompiled modules (ms) | Cases faster after precompilation |
| --- | ---: | ---: | ---: |
| Python | 1,338.63 | 844.41 | 28 / 28 |
| Rust | 1,333.81 | 838.01 | 28 / 28 |

For the second run, precompile the dedicated benchmark environment
and repeat the [file workflow commands](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/README.md#cold-process-codec-file-workflows)
with a new output path. Keep `PYTHONDONTWRITEBYTECODE=1` for both runs.

```sh
site_dir=$(python -I -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
python -I -m compileall -q -j 4 "$site_dir"
```

The [file workflow record](https://github.com/anulum/sc-neurocore/blob/910917f380100154c5593a915e8c2bfab428f807/benchmarks/results/codec_file_workflows.json)
retains the first set of samples in `cases` and the second in
`precompiled_control.cases`, including timings and memory use for
each process.

## Simulation spike recording

In the earlier MSI Linux run, the seeded public simulation produced 10,097 events
in an 8,193-row, 32-channel raster with a quiet tail. Each backend
exported the lossless stream in 101-row frames, verified the descriptor
and decoded to NPY. The five alternating runs per backend include file
writes, hashing and descriptor verification. Packet and decoded array
digests match the retained reference.

| Operation | Python median (ms) | Rust median (ms) |
| --- | ---: | ---: |
| Export and publish | 22.307 | 16.259 |
| Verify descriptor and file | 0.372 | 0.375 |
| Decode and write NPY | 30.442 | 7.631 |
| Complete workflow | 53.128 | 24.394 |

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

### CPU comparison with range-code termination checks

On 20 December 2026 both readers checked the final residual of every
group. All eight packet digests matched the earlier recordings. Times
below are medians of seven runs per implementation, alternating order.
They include setup, encoding and decoding. Event runs include detection.
The ratio divides the Python median by the Rust median for the same input.
It measures the two implementations on this host. It cannot isolate the
cost of adding the termination check.

| Recording and layout | Packet bytes | Python ms | Rust ms | Ratio |
| --- | ---: | ---: | ---: | ---: |
| mono challenge bin | 2,173 | 187.757 | 2.894 | 64.87× |
| mono challenge sample | 1,770 | 155.812 | 2.229 | 69.91× |
| 64-channel EEG bin | 33,643 | 1,310.704 | 28.975 | 45.24× |
| 64-channel EEG sample | 83,869 | 1,273.617 | 50.427 | 25.26× |
| EEG lossless 1 ch / 1 group | 12,510 | 255.695 | 4.384 | 58.32× |
| EEG lossless 8 ch / 3 groups | 61,652 | 1,430.388 | 11.395 | 125.53× |
| EEG lossless 8 ch / 8 groups | 64,297 | 1,515.202 | 19.632 | 77.18× |
| EEG lossless 64 ch / 64 groups | 509,952 | 14,467.096 | 152.905 | 94.61× |

The Linux 7.0.0 workstation used an Intel Core i5-11600K, 31 GiB usable
RAM, CPython 3.14.11, NumPy 2.5.5 and Rust 1.100.1 in release mode.
Both processes ran on logical CPU 4 with one Rayon thread and one thread
per math library. The host was shared. The one-minute load average was
9.2 at the recording boundary. The mono input contained 98,689 samples
at 19,531 Hz. The EEG input was S001R01.edf with 9,760 rows at 160 Hz.
Lossless runs used the first indicated channels of that file. Event
packets carry detections and band power, so their byte counts describe
different information from the lossless rows.

To reproduce on a Linux host with CPU 4 available, install the matching
Python and native wheels and set `WAV` and `EDF` to the two recording paths.

```sh
export RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 4 python benchmarks/bench_spike_event_stream.py \
  --wav "$WAV" --edf "$EDF" --repetitions 7 --output events.json
taskset -c 4 python benchmarks/bench_waveform_stream_backends.py "$EDF" \
  --repetitions 7 --output waves.json
```

### Installed event measurements under load

These medians cover seven alternating pairs per recording and layout
on the [Linux workstation](#linux-codec-measurement-conditions).
The packet digests match the earlier MSI Linux run for all four inputs.
[Linux samples and source digests](https://github.com/anulum/sc-neurocore/blob/main/benchmarks/results/spike_event_stream_backends.json).

| Input and timing | Python ms | Rust ms |
|---|---:|---:|
| mono challenge, bin | 379.88146 | 4.04452 |
| mono challenge, sample | 403.18184 | 3.45901 |
| 64-channel EEG, bin | 3276.03443 | 48.16827 |
| 64-channel EEG, sample | 4566.52928 | 140.76045 |

### Earlier MSI Linux measurements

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
Cooler Boost was enabled.
Unrelated activity on the pair averaged 1.3% of one core.
Totals are medians of seven alternating pairs and include setup, detection,
encoding and decoding. Packet p95 measures the encode-to-decode processing
time. Acquisition, buffering and network time are outside the measurement.

| Input | Timing | Rows/packet | Groups | Python total (ms) | Rust total (ms) | Python p95 (ms) | Rust p95 (ms) | Events/s | kbit/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| mono challenge | bin | 782 | 1 | 230.56 | 2.49 | 1.957 | 0.021 | 2.57 | 3.44 |
| mono challenge | sample | 1271 | 1 | 228.62 | 2.35 | 3.358 | 0.034 | 2.57 | 2.80 |
| 64-channel EEG | bin | 7 | 1 | 1,885.84 | 21.55 | 1.773 | 0.019 | 12.11 | 4.41 |
| 64-channel EEG | sample | 11 | 8 | 1,942.67 | 48.71 | 2.601 | 0.062 | 12.11 | 11.00 |

Event rate is the total across channels. Bitrate includes group lengths and
range-coder flushes. The [earlier record](https://github.com/anulum/sc-neurocore/blob/910917f380100154c5593a915e8c2bfab428f807/benchmarks/results/spike_event_stream_backends.json)
stores the exact inputs, settings, packet digests, installed wheel hashes
and timing samples. The [previous MSI record](https://github.com/anulum/sc-neurocore/blob/bbc2ef9a2ef525f04d95bf0e945fc949f5438821/benchmarks/results/spike_event_stream_backends.json)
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
compound benchmark ran on 2026-12-28 for 144 public Rust compiler workloads
with the default features in a release build. The direct SystemVerilog and CIRCT comparison
covers 10,730 simulation observations. Raw repetitions, output digests and
source digests are in `benchmarks/results/local_python_2026-11-20_fpga_equation_ir.json`
and `benchmarks/results/local_rust_2026-11-20_fpga_compound_ir.json`.
These sample durations describe compiler software on the measured host.
