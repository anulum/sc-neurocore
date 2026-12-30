<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2026 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2026 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->
<!-- Contact: www.anulum.li | protoscience@anulum.li -->
<!-- SC-NeuroCore — Formal verification inventory and qualification -->

# Benchmark Comparison

Measured performance of SC-NeuroCore, each figure with the committed record it
comes from, the host and the date. A figure without a record is not stated.
Same-host timings are observations from that machine, not portable speed
claims.

## Brunel balanced network (vs Brian2)

`benchmarks/results/upcloud_p4_rerun_20260310/brian2_headtohead.json`
(2026-03-10, one UpCloud host, Brian2 2.10.1, Numba 0.64.0) runs the Brunel
(2000) asynchronous-irregular regime (g = 5, η = 2, connection probability
0.1, 1 s simulated, dt = 0.1 ms) three times per size:

| Network size | SC-NeuroCore (Numba JIT) | Brian2 | Ratio | Mean rate SC / Brian2 |
|---|---:|---:|---:|---:|
| 1,000 neurons | 0.345 s | 1.382 s | 4.0× faster | 100.0 / 100.4 Hz |
| 10,000 neurons | 4.364 s | 5.914 s | 1.35× faster | 40.6 / 43.6 Hz |

At 10,000 neurons the mean rate is 7 % below Brian2's, outside the 5 % rate
tolerance of the dynamics-parity lane. For the Rust engine, the README gives
the corrected comparison: older 39–202× rows measured an unconnected layer,
and the parity lane records 2.4×, 1.3× and 0.75× (slower) at 1,000, 5,000 and
10,000 neurons from one recording. The `brunel-parity.yml` workflow reruns
that lane weekly.

## SNN training (MNIST)

| Architecture | Method | Accuracy |
|-------------|--------|----------|
| FC 784→128→128→10 | Surrogate gradient (10 epochs) | 95.5% |
| FC 784→128→128→10 | + learnable τ (Fang 2021) | 97.7% |
| Conv→LIF→Pool→Conv→LIF→Pool→FC | Learnable β + threshold | **99.49%**, committed 2026-03-26 run (`benchmarks/results/mnist_conv_accuracy_reproducibility.json`) |

The value of SC-NeuroCore is not training accuracy; it is the
`to_sc_weights()` export path to synthesisable FPGA hardware.

## Rust SIMD engine

Criterion medians from `cargo bench --manifest-path engine/Cargo.toml` on an
UpCloud AMD EPYC 9575F (AVX-512), 2026-04-05, as listed in
[the benchmark report](BENCHMARKS.md), section 7:

| Operation | Variant | Median | Throughput |
|---|---|---:|---:|
| Bitstream packing, 1M bits | `pack` (scalar) | 897 µs | 1.17 Gbit/s |
| Bitstream packing, 1M bits | `pack_fast` (u64 chunks) | 286 µs | 3.67 Gbit/s |
| Bitstream packing, 1M bits | `pack_dispatch` (AVX-512) | 8.85 µs | 113 Gbit/s |
| LIF neuron, 10K steps | — | 47.9 µs | 209 Mstep/s |
| LIF neuron, 100K steps | — | 219 µs | 456 Mstep/s |

Runtime SIMD detection selects the available path; an ARM NEON path is built
on aarch64 targets (`engine/src/simd/neon.rs`).

## FPGA synthesis (Yosys)

`benchmarks/results/yosys_synth.json` records 50 designs mapped to Xilinx
7-series with Yosys 0.70+post, sv2v 0.0.13 and `synth_xilinx -flatten`.
The table shows selected designs. The [synthesis settings](BENCHMARKS.md#12-fpga-resource-utilization)
give the full parameters for each non-default configuration.

| Module | Configuration | LUTs | FFs | DSP |
|---|---|---:|---:|---:|
| `sc_dense_layer_top` | Default | 512 | 259 | 10 |
| `sc_neurocore_top` | Default | 1,459 | 1,239 | 37 |
| `sc_aer_router` | 4 sources, 16 targets, priority queue | 359 | 156 | 0 |
| `sc_block_floating_dense` | 5 inputs, 2 outputs, block size 3 | 7,221 | 192 | 20 |
| `sc_dense_folded_q88_core` | 8 inputs, 8 neurons, 5 lanes | 3,583 | 75 | 52 |
| `sc_mixed_precision_dense` | 5 inputs, 2 outputs | 1,730 | 162 | 20 |
| `sc_sync_2ff` | Default | 0 | 2 | 0 |
| `sc_gray_counter` | Default | 2 | 7 | 0 |
| `sc_async_fifo` | Default | 15 | 38 | 0 |
| `sc_rstdp_synapse` | Default | 219 | 89 | 5 |

These counts describe the mapped netlists for the sizes shown. Clock
frequency and device fit require placement and routing. An Artix-7 100T
has 63,400 LUTs.

## Fault tolerance

Stochastic bitstreams degrade gradually under random bit errors, because each
bit carries a small share of the value. This is a property of stochastic
encoding (Alaghi & Hayes 2013), not specific to SC-NeuroCore; this page states
no measured accuracy figures for it.

## SC-NeuroCore inventory

| Category | SC-NeuroCore |
|----------|---|
| Python models | **183 lazy-loaded classes / 176 source modules** |
| Rust/compiled models | **208 Rust PyO3 wrappers / 180-model NetworkRunner** |
| Neuromorphic-hardware neuron models | Loihi (CUBA, Loihi 2), TrueNorth, SpiNNaker (LIF, SpiNNaker 2), Akida, BrainScaleS AdEx, DYNAP-SE DPI |
| Formal verification | **95 SymbiYosys proof jobs and 663 formal statements (456 assert, 127 assume, 80 cover)** |
| Train-to-FPGA export | **Yes** |

## IQIF signed-integer polyglot batch loop

The committed `benchmarks/results/local_python_2026-07-14_iqif.json` records
the exact Wu et al. (2021) piecewise-linear integer recurrence through every
maintained backend. One 1,000-step warm-up precedes seven 200,000-step samples
per backend. The run was pinned to logical CPU 3, but the host had no isolated
CPU set; these are same-host regression timings, not portable speed claims.

| Backend | Median call | Median ns/step | Events | State mismatches | Final `v` |
|---|---:|---:|---:|---:|---:|
| Python | 89.279728 ms | 446.398640 | 13,333 | 0 | 165 |
| Rust | 3.893965 ms | 19.469825 | 13,333 | 0 | 165 |
| Julia | 6.325987 ms | 31.629935 | 13,333 | 0 | 165 |
| Go | 7.424190 ms | 37.120950 | 13,333 | 0 | 165 |
| Mojo | 3.906080 ms | 19.530400 | 13,333 | 0 | 165 |

All five trajectories have little-endian int64 SHA-256
`b5c84ffb7167e23d9ba3a1e4290aa93326649bd65087781e491a237ab347a4f4`.
The measured and dispatcher order is Rust, Mojo, Julia, Go, then Python. The
artefact binds the source and exact loaded Rust/Go/Mojo binaries, runtime
versions, affinity, governor, load averages, and raw timing samples. It is
neither a hardware measurement nor a production or cross-host performance
claim.

## McCulloch-Pitts logical batch loop

The committed
`benchmarks/results/local_python_2026-07-14_mcculloch_pitts.json` records the
source-faithful active-excitatory-count threshold and absolute-inhibition rule
through all five public dispatchers. Each call validates 200,000 varying rows
before execution, so the numbers include the shared Python-side public input
contract rather than timing an isolated inner comparator. One 1,000-row warm-up
precedes seven samples per backend.

| Backend | Median call | Median ns/row | Events | Trace mismatches |
|---|---:|---:|---:|---:|
| Rust | 234.741 ms | 1,173.704 | 102,273 | 0 |
| Go | 306.158 ms | 1,530.789 | 102,273 | 0 |
| Python | 328.712 ms | 1,643.559 | 102,273 | 0 |
| Mojo | 625.298 ms | 3,126.492 | 102,273 | 0 |
| Julia | 821.117 ms | 4,105.586 | 102,273 | 0 |

Every lane has binary-event SHA-256
`52a05b62f801b9a9856ccac9f6d79f2821d564239b85fd06d454d1d44e28aee4`.
The measured native order used by `auto` is Rust, Go, Mojo, then Julia, with
Python retained as the always-available floor. The run was pinned to logical
CPU 4 under the `powersave` governor, but load averages were high and the CPU
was not isolated. These timings are same-host regression evidence only, not a
hardware result, portable throughput claim, or cross-framework comparison.

## Sigmoid-rate exact-relaxation batch loop

The committed `benchmarks/results/local_python_2026-07-14_sigmoid_rate.json`
records the configurable scalar exact-relaxation equation through Python, the
Rust engine, Julia, Go, and Mojo. One 1,000-step warm-up precedes five
200,000-step samples per backend.

| Backend | Median call | Median ns/step | Trace mismatches | Maximum error |
|---|---:|---:|---:|---:|
| Python | 73.788 ms | 368.938 | 0 | 0 |
| Rust | 46.985 ms | 234.926 | 0 | 0 |
| Julia | 17.493 ms | 87.467 | 0 | 0 |
| Go | 97.270 ms | 486.350 | 0 | 0 |
| Mojo | 14.610 ms | 73.048 | 0 | `3.08e-14` |

Python, Rust, Julia, and Go share trace SHA-256
`5241be414683ce92ba9886c13c0a9f5ef84886d5d48ddda05fc892b72274e07d`.
Mojo remains within the declared `5e-12` absolute tolerance but has a distinct
binary trace hash. The host was pinned to logical CPU 4 without exclusive
isolation and reported high load averages. These figures are local diagnostic
regression evidence, not production, hardware, cross-host, or cross-framework
performance claims.

## Threshold-linear algebraic rate batch

The committed
`benchmarks/results/local_python_2026-07-14_threshold_linear_rate.json`
records the configurable `gain * max(0, current - theta)` transfer through all
five public dispatchers. Five 200,000-value samples follow a 1,000-value warm-
up. Every runtime produces the same little-endian float64 trace SHA-256,
`cdb90f105692311ba359cfbf0574faa23586215e1a253ddcad29276b9bf69402`.

| Backend | Median call | Median ns/evaluation | Trace mismatches |
|---|---:|---:|---:|
| Python | 1.621 ms | 8.107 | 0 |
| Mojo | 3.388 ms | 16.938 | 0 |
| Rust | 3.892 ms | 19.458 | 0 |
| Go | 9.824 ms | 49.122 | 0 |
| Julia | 12.425 ms | 62.123 | 0 |

The Python path uses a vectorised constant fill and was the shortest raw call.
The compiled dispatcher keeps Python as its always-available floor and orders
the measured native lanes Mojo, Rust, Go, then Julia. The run was pinned to one
logical CPU but not exclusively isolated, and its recorded load average was
high. These timings are local regression evidence, not production, cross-host,
hardware, or universal-ranking claims.

## Wilson-Cowan coupled E/I RK4 batch

The committed `benchmarks/results/bench_wilson_cowan.json` records the complete
normalised excitatory/inhibitory trajectory through all five public
dispatchers. Five 100,000-step samples follow a 1,000-step warm-up. The run was
pinned to logical CPU 5 of an i5-11600K workstation, without exclusive CPU
isolation and with a recorded one-minute load average of 26.53. The artefact
names the measured JuliaCall runtime (1.13.5), the Go release that built the
shared library (1.27.5) and the compilers on PATH: Julia 1.13.5, Go 1.27.5 and
Mojo 1.2.0.

| Backend | Median call | Median ns/step | Maximum E/I difference | Trace mismatches |
|---|---:|---:|---:|---:|
| Rust | 15.883 ms | 158.826 | `0` | 0 |
| Julia | 32.219 ms | 322.195 | `1.699e-14` | 0 |
| Mojo | 49.824 ms | 498.237 | `4.815e-9` | 0 |
| Go | 58.012 ms | 580.115 | `8.871e-14` | 0 |
| Python | 1,161.026 ms | 11,610.262 | `0` | 0 |

Python and Rust are byte-identical, with trace SHA-256
`0033492a00af00c389e88bee83b5a48cad74137f311a4bfb36e9882c42b6c50e`. Julia, Go,
and Mojo stay within their declared `1e-9` and `1e-8` envelopes over the
complete trajectory. The ascending native median order for this recorded run is
Rust, Julia, Mojo, and Go, followed by the always-available Python floor. The
artefact binds the exact sources and the loaded Rust, Go and Mojo binaries, and
its standalone Rust safety module passed 7 tests. These timings are local
diagnostic regression evidence, not production, hardware, cross-host, or
universal-ranking claims.

## Jansen–Rit six-state Euler batch

The committed `benchmarks/results/bench_jansen_rit.json` records all six
post-update states, the `y1-y2` EEG proxy, and six final-state receipts through
the five public runtimes. Five 50,000-step samples follow a 1,000-step warm-up.
The run was pinned to logical CPU 5 of an i5-11600K workstation, without
exclusive CPU isolation and with a recorded one-minute load average of 27.21.
The artefact names the measured JuliaCall runtime (1.13.5), the Go release that
built the shared library (1.27.5) and the compilers on PATH: Julia 1.13.5, Go
1.27.5 and Mojo 1.2.0.

| Backend | Median call | Median ns/step | Maximum trace difference | Trace mismatches |
|---|---:|---:|---:|---:|
| Rust | 5.191 ms | 103.811 | `0` | 0 |
| Mojo | 6.618 ms | 132.362 | `2.660e-10` | 0 |
| Julia | 7.517 ms | 150.333 | `1.421e-14` | 0 |
| Go | 12.565 ms | 251.297 | `6.189e-12` | 0 |
| Python | 519.758 ms | 10,395.154 | `0` | 0 |

Python and Rust are byte-identical, with trace SHA-256
`3a68f6230ea59312a32bfba9c90783db231fbfce2c301d7dc1187e2c784bad15`. Julia, Go,
and Mojo stay within their declared `1e-11` and `1e-8` envelopes over the
complete trajectory. The ascending native median order for this recorded run is
Rust, Mojo, Julia, and Go, followed by the always-available Python floor. The
artefact binds the exact sources and the loaded Rust, Go and Mojo binaries, and
its standalone Rust safety module passed its only test. These timings are local
diagnostic regression evidence, not production, hardware, cross-host, or
universal-ranking claims.

## Wong-Wang two-population Euler/OU batch

The committed `benchmarks/results/bench_wong_wang.json` records all six
post-update state/rate traces and four final-state receipts through the five
public runtimes. Five 100,000-step samples follow a 1,000-step warm-up. The run
was pinned to logical CPU 5 of an i5-11600K workstation, without exclusive CPU
isolation and with a recorded one-minute load average of 25.65. The artefact
names the measured JuliaCall runtime (1.13.5), the Go release that built the
shared library (1.27.5) and the compilers on PATH: Julia 1.13.5, Go 1.27.5 and
Mojo 1.2.0.

| Backend | Median call | Median ns/step | Maximum trace difference | Trace mismatches |
|---|---:|---:|---:|---:|
| Mojo | 14.003 ms | 140.026 | `1.206e-11` | 0 |
| Rust | 17.706 ms | 177.056 | `0` | 0 |
| Julia | 17.775 ms | 177.745 | `2.842e-14` | 0 |
| Go | 20.087 ms | 200.871 | `7.105e-15` | 0 |
| Python | 1,057.033 ms | 10,570.331 | `0` | 0 |

Python and Rust are byte-identical, with trace SHA-256
`1961d77ec5b028c3fedcd3d731d688b1a1aa54691c6b2dda84bbf098aa9bd827`. Julia, Go,
and Mojo stay within their declared `1e-12` and `1e-9` envelopes over the
complete trajectory. The ascending native median order for this recorded run is
Mojo, Rust, Julia, and Go, followed by the always-available Python floor. The
artefact binds the exact sources and the loaded Rust, Go and Mojo binaries, and
its standalone Rust safety module passed 4 tests. These timings are local
diagnostic regression evidence, not production, hardware, cross-host, or
universal-ranking claims.

## Montbrió–Pazó–Roxin two-state Euler batch

The committed `benchmarks/results/bench_ermentrout_kopell_pop.json` records the
complete population firing-rate and mean-voltage trajectories plus both final
state receipts through all five public runtimes. Five 50,000-step samples
follow a 1,000-step warm-up. The run was pinned to logical CPU 5 of an
i5-11600K workstation, without exclusive CPU isolation and with a recorded
one-minute load average of 27.90. The artefact names the measured JuliaCall
runtime (1.13.5), the Go release that built the shared library (1.27.5) and the
compilers on PATH: Julia 1.13.5, Go 1.27.5 and Mojo 1.2.0.

| Backend | Median call | Median ns/step | Maximum trace difference | Trace mismatches |
|---|---:|---:|---:|---:|
| Rust | 3.219 ms | 64.379 | `0` | 0 |
| Mojo | 3.272 ms | 65.434 | `2.220e-16` | 0 |
| Go | 3.918 ms | 78.354 | `0` | 0 |
| Julia | 4.147 ms | 82.939 | `0` | 0 |
| Python | 238.828 ms | 4,776.558 | `0` | 0 |

Python, Rust, Julia, and Go are byte-identical, with trace SHA-256
`0e9c59cbe73cb9019d309fc484fa67c838ae503d0c9f9f7a6825bb6fa857cb7b`. Mojo stays
within its declared `1e-10` envelope over the complete trajectory. The
ascending native median order for this recorded run is Rust, Mojo, Go, and
Julia, followed by the always-available Python floor. The artefact binds the
exact sources and the loaded Rust, Go and Mojo binaries, and its standalone
Rust safety module passed 4 tests. These timings are local diagnostic
regression evidence, not production, hardware, cross-host, or universal-ranking
claims.

## Adaptive-threshold exact-relaxation batch

The committed `benchmarks/results/bench_adaptive_threshold_if.json` records the
complete post-update membrane-potential and adaptive-threshold traces, both
final states, and candidate-crossing spike events through all five public
runtimes. Five 200,000-step samples follow a 1,000-step warm-up. The run was
pinned to logical CPU 5 of an i5-11600K workstation, without exclusive CPU
isolation and with a recorded one-minute load average of 25.82. The artefact
names the measured JuliaCall runtime (1.13.5), the Go release that built the
shared library (1.27.5) and the compilers on PATH: Julia 1.13.5, Go 1.27.5 and
Mojo 1.2.0.

| Backend | Median call | Median ns/step | Maximum trace difference | Events |
|---|---:|---:|---:|---:|
| Mojo | 12.891 ms | 64.457 | `1.137e-13` | 277 |
| Rust | 18.755 ms | 93.777 | `0` | 277 |
| Go | 20.466 ms | 102.332 | `0` | 277 |
| Julia | 25.722 ms | 128.609 | `0` | 277 |
| Python | 661.933 ms | 3,309.667 | `0` | 277 |

Python, Rust, Julia, and Go are byte-identical, with trace SHA-256
`27320b814b2bf8bf03639fd4c6482a3a38f18d346082b8b1df9d3ace5333cddf`. Mojo stays
within its declared `1e-10` envelope over the complete trajectory and finds
every event in the same step. The ascending native median order for this
recorded run is Mojo, Rust, Go, and Julia, followed by the always-available
Python floor. The artefact binds the exact sources and the loaded Rust, Go and
Mojo binaries, and its standalone Rust safety module passed 8 tests. These
timings are local diagnostic regression evidence, not production, hardware,
cross-host, or universal-ranking claims.

## Alpha-synapse exact-flow batch

The committed `benchmarks/results/bench_alpha.json` records the complete
membrane, both alpha-rise, both synaptic-current, and spike traces, all five
final states, and candidate-crossing events through all five public runtimes.
Five 200,000-step samples follow a 1,000-step warm-up. The run was pinned to
logical CPU 5 of an i5-11600K workstation, without exclusive CPU isolation and
with a recorded one-minute load average of 27.98. The artefact names the
measured JuliaCall runtime (1.13.5), the Go release that built the shared
library (1.27.5) and the compilers on PATH: Julia 1.13.5, Go 1.27.5 and Mojo
1.2.0.

| Backend | Median call | Median ns/step | Maximum trace difference | Events |
|---|---:|---:|---:|---:|
| Mojo | 27.466 ms | 137.329 | `8.882e-15` | 4,829 |
| Rust | 44.014 ms | 220.068 | `0` | 4,829 |
| Julia | 61.810 ms | 309.051 | `0` | 4,829 |
| Go | 76.573 ms | 382.865 | `3.797e-14` | 4,829 |
| Python | 1,994.313 ms | 9,971.566 | `0` | 4,829 |

Python, Rust, and Julia are byte-identical, with trace SHA-256
`91f7e62e2276a1d3d1ac761421b342ba350f897dfb90ba5168453917d036d286`. Go and Mojo
stay within their declared `1e-12` and `1e-10` envelopes over the complete
trajectory and find every event in the same step. The ascending native median
order for this recorded run is Mojo, Rust, Julia, and Go, followed by the
always-available Python floor. The artefact binds the exact sources and the
loaded Rust, Go and Mojo binaries, and its standalone Rust safety module passed
8 tests. These timings are local diagnostic regression evidence, not
production, hardware, cross-host, or universal-ranking claims.

## Resonate-and-fire exact-flow batch

The committed `benchmarks/results/bench_resonate_and_fire.json` records the
complete post-update current-like and voltage-like traces, both final states,
and sampled upward voltage-threshold events through all five public runtimes.
Five 50,000-step samples follow a 1,000-step warm-up. The run was pinned to
logical CPU 5 of an i5-11600K workstation, without exclusive CPU isolation and
with a recorded one-minute load average of 28.49. The artefact names the
measured JuliaCall runtime (1.13.5), the Go release that built the shared
library (1.27.5) and the compilers on PATH: Julia 1.13.5, Go 1.27.5 and Mojo
1.2.0.

| Backend | Median call | Median ns/step | Maximum trace difference | Events |
|---|---:|---:|---:|---:|
| Mojo | 3.481 ms | 69.615 | `8.882e-16` | 295 |
| Julia | 5.164 ms | 103.272 | `0` | 295 |
| Go | 5.716 ms | 114.321 | `0` | 295 |
| Rust | 8.246 ms | 164.918 | `0` | 295 |
| Python | 234.648 ms | 4,692.970 | `0` | 295 |

Python, Rust, Julia, and Go are byte-identical, with trace SHA-256
`0fec5ca1ed5a3ab21f3f839799b6f8ef4be9a5140247b3f7b7daac1da0221e18`. Mojo stays
within its declared `1e-10` envelope over the complete trajectory and finds
every event in the same step. The ascending native median order for this
recorded run is Mojo, Julia, Go, and Rust, followed by the always-available
Python floor. The artefact binds the exact sources and the loaded Rust, Go and
Mojo binaries, and its standalone Rust safety module passed 7 tests. These
timings are local diagnostic regression evidence, not production, hardware,
cross-host, or universal-ranking claims.

## Aihara map polyglot batch loop

The committed `benchmarks/bench_aihara_map.py` measures 200,000 iterations at
Aihara's Figure 4 periodic point (`bias=0.6288`) so all runtimes can be checked
over a long workload without disguising chaotic decorrelation as a backend
failure. The 2026-07-29 run used logical CPU 4 on an Intel i5-11600K and
records the non-isolated workstation load in the JSON artefact.

| Backend | Median call | Speed-up vs Python | Maximum y difference | Events |
|---|---:|---:|---:|---:|
| Go | 19.570 ms | 21.34x | `2.220e-16` | 120,000 |
| Mojo | 28.979 ms | 14.41x | `5.262e-14` | 120,000 |
| Julia | 39.647 ms | 10.53x | `0` | 120,000 |
| Rust | 72.172 ms | 5.79x | `0` | 120,000 |
| Python | 417.540 ms | 1.00x | `0` | 120,000 |

These are local regression measurements, not a portable backend ranking. The
separate chaotic parity test uses a bounded equation horizon and explicitly
measured state envelope.

## Nagumo-Sato and SC adaptive-map polyglot loops

`benchmarks/bench_nagumo_sato_and_sc_adaptive_map.py` measures both preserved
model identities through Python, Rust, Julia, Go, and Mojo. The committed JSON
is source-hash-bound, uses 200,000 nonconstant steps and three repeats, and was
pinned to logical CPU 11 on the same i5-11600K host. The recorded one-minute
load average was 28.69, so these timings are diagnostic regression evidence,
not a portable ranking.

Nagumo-Sato source map:

| Backend | Median call | Speed-up vs Python | Maximum y difference | Events |
|---|---:|---:|---:|---:|
| Mojo | 11.724 ms | 52.63x | `2.220e-16` | 61,135 |
| Go | 20.625 ms | 29.92x | `0` | 61,135 |
| Rust | 58.913 ms | 10.47x | `0` | 61,135 |
| Julia | 100.971 ms | 6.11x | `0` | 61,135 |
| Python | 617.105 ms | 1.00x | `0` | 61,135 |

Retained SC adaptive-threshold map:

| Backend | Median call | Speed-up vs Python | Maximum state difference | Events |
|---|---:|---:|---:|---:|
| Julia | 26.796 ms | 36.40x | `4.441e-16` | 13,188 |
| Go | 34.679 ms | 28.13x | `5.551e-16` | 13,188 |
| Mojo | 37.192 ms | 26.23x | `1.981e-13` | 13,188 |
| Rust | 55.042 ms | 17.72x | `0` | 13,188 |
| Python | 975.373 ms | 1.00x | `0` | 13,188 |

Every event vector is exact. The artefact is
`benchmarks/results/bench_nagumo_sato_and_sc_adaptive_map.json`; it binds the
canonical model and accelerator sources and keeps the two identities separate.

## Chialvo map polyglot batch loop

The committed `benchmarks/bench_chialvo_map.py` runs the same
500,000-iteration recurrence through every production lane. Its recorded
`benchmarks/results/bench_chialvo_map.json` contains the
source hashes, toolchain versions, CPU affinity, governor, load, complete
two-state/output-packet digests, parity, final state, and event trace. The
2026-08-30 run was pinned to logical CPU 4; the exact host conditions remain in
the machine-readable artefact.

| Backend | Median call | Speed-up vs Python | Maximum trace difference | Events |
|---|---:|---:|---:|---:|
| Rust | 7.896 ms | 458.07x | `5.195e-12` | 12,935 |
| Julia | 14.446 ms | 250.39x | `1.736e-12` | 12,935 |
| Mojo | 25.116 ms | 144.02x | `6.839e-7` | 12,935 |
| Go | 31.117 ms | 116.24x | `3.542e-12` | 12,935 |
| Python | 3,617.089 ms | 1.00x | `0` | 12,935 |

These timings describe that recorded host and workload. They are used for the
host-matched fastest-first dispatcher, not presented as portable latency or
cross-framework claims.

## Medvedev first-return polyglot batch loop

The committed `benchmarks/bench_medvedev_map.py` measures the source-derived
slow-calcium first-return recurrence through all five production lanes. The
500,000-iteration, five-repeat record was pinned to logical CPU 4 on the same
Intel i5-11600K host under the `powersave` governor. The host reported no
kernel-isolated CPU set, and the artefact records workstation load rather than
claiming an isolated measurement.

| Backend | Median call | Speed-up vs Python | Maximum trace difference | Events |
|---|---:|---:|---:|---:|
| Julia | 8.230 ms | 29.52x | `0` | 375,000 |
| Rust | 10.799 ms | 22.50x | `0` | 375,000 |
| Mojo | 19.524 ms | 12.44x | `6.806e-14` | 375,000 |
| Go | 20.959 ms | 11.59x | `0` | 375,000 |
| Python | 242.929 ms | 1.00x | `0` | 375,000 |

The result, source hashes, runtime versions, affinity, parity, and final state
are committed in `benchmarks/results/bench_medvedev_map.json`. These are
host-specific batch timings, not portable single-step latency claims.

## Ibarz-Tanaka four-branch map parity horizon

The corrected `benchmarks/bench_ibarz_tanaka_map.py` measures the
Shilnikov-Rulkov (2004) recurrence in the Ibarz et al. (2007) analysis profile
over its committed 1,000-iteration `I=0.2` parity horizon, using 21 calls per
backend. The run was pinned to logical CPU 2
on the same i5-11600K host under the `powersave` governor. The host reported no
kernel-isolated CPU set and high concurrent load.

| Backend | Median call | Speed-up vs Python | Maximum trace difference | Events |
|---|---:|---:|---:|---:|
| Rust | 0.083427 ms | 4.34× | `0` | 33 |
| Mojo | 0.162366 ms | 2.23× | `6.883e-15` | 33 |
| Go | 0.182359 ms | 1.99× | `0` | 33 |
| Julia | 0.226963 ms | 1.60× | `0` | 33 |
| Python | 0.362416 ms | 1.00× | `0` | 33 |

Rust, Julia, and Go are bit-exact. Mojo is event-exact over the enrolled
horizon, but FMA-level differences can alter this sensitive map's branch
sequence over much longer runs; indefinite trajectory parity is not claimed.
Each row also records the full fast-trace digest, output-packet digest, exact
final-state difference, and a fail-closed parity verdict. The complete host
metadata and 14 implementation/ABI/schema/receipt source hashes are in
`benchmarks/results/bench_ibarz_tanaka_map.json`.
