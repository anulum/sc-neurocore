<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2026 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2026 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->
<!-- Contact: www.anulum.li | protoscience@anulum.li -->
<!-- SC-NeuroCore — Index of benchmark records -->

# SC-NeuroCore Performance Benchmarks

Generated on: 2026-03-07 00:40:28
Backend: NumPy (CPU only)

Note: the local Python/Rust precision benchmark rows were captured on a
shared host under concurrent load and without exclusive CPU core isolation.
Use them as committed contract/regression evidence only. Production throughput
claims require a rerun on isolated cores with recorded CPU affinity, host-load,
governor, and frequency evidence. The 2026-12-12 mixed-dense,
block-floating, precision-envelope, and precision-trap reruns plus the
2026-07-14 live-control update rerun below are pinned to CPUs `8-9` by process
affinity and record that affinity in the raw artefacts; they are not
kernel-reserved isolated-core claims.

| Benchmark | Backend | Iterations | Avg Latency | Throughput |
|-----------|---------|------------|-------------|------------|
| LFSR step (16-bit) | cpu | 1000000 | 0.8 us | 1.33 Mstep/s |
| Bitstream encoder step | cpu | 1000000 | 0.9 us | 1.10 Mstep/s |
| LIF neuron step (Q8.8) | cpu | 1000000 | 0.9 us | 1.07 Mstep/s |
| pack_bitstream 1-D (1024) | cpu | 10000 | 8.7 us | 0.12 Gbit/s |
| pack_bitstream 1-D (65536) | cpu | 2000 | 123.1 us | 0.53 Gbit/s |
| pack_bitstream 2-D (64x1024) | cpu | 2000 | 121.6 us | 0.54 Gbit/s |
| vec_and (1024 words) | cpu | 50000 | 1.6 us | 40.99 Gbit/s |
| vec_popcount SWAR (1024 words) | cpu | 50000 | 30.2 us | 2.17 Gbit/s |
| Dense forward (16x8, L=256) | cpu | 500 | 352.7 us | 0.09 GOP/s (SC) |
| Dense forward (64x32, L=1024) | cpu | 100 | 2405.8 us | 0.87 GOP/s (SC) |
| Mixed dense Q8.8/Q16.16 (64x32) | Python | 2000 | 112.466 us | max abs error 0, safe_bound=531400, safe_width=21/5/+11 |
| Mixed dense Q8.8/Q16.16 overflow telemetry (64x32) | Python | 2000 | 114.899 us | safe=0, saturating probe=32, saturation_width=45/29/-13 |
| Mixed dense Q8.8/Q16.16 (64x32) | Rust | 20000 | 7.513 us | safe=0, saturating probe=32, safe_bound=531400, widths=21/5/+11 and 45/29/-13 |
| Mixed dense Q8.8/Q16.16 lane telemetry | HDL/Yosys | N_OUTPUTS=32 | 12,708 cells | `overflow_vector` + `abs_bounds_q1616` registered |
| Block-floating dense BFP16E3X32/Q16.16 (64x32) | Python | 2000 | 112.521 us | max abs error 0.2231, safe_bound=610816, safe_width=21/5/+11, block_exponents=64 |
| Block-floating dense BFP16E3X32/Q16.16 overflow telemetry (64x32) | Python | 2000 | 114.030 us | safe=0, saturating probe=32, saturation_width=51/35/-19 |
| Block-floating dense BFP16E3X2/Q16.16 exponent-edge parity/trap | Python+Rust | deterministic sweep | contract | safe_codes=[1056736,-1069024], safe=0, max_exponent_trap=1, safe_width=22/6/+10, saturation_width=52/36/-20 |
| Block-floating dense BFP16E3X32/Q16.16 (64x32) | Rust | 20000 | 43.081 us | safe=0, saturating probe=32, safe_bound=610816, widths=21/5/+11 and 51/35/-19, block_exponents=64 |
| Block-floating dense BFP16E3X32/Q16.16 lane telemetry | HDL/Yosys | 2x2 parameterised report | 96 cells | `overflow_vector` + `abs_bounds_q1616` registered |
| Precision trap report mixed dense (64x32 overflow/underflow) | Python | 2000 | 160.831 us | overflow_count=32, underflow_probe=32 |
| Precision trap report mixed dense (64x32 overflow/underflow) | Rust | 20000 | 5.745 us | overflow_count=32, underflow_probe=32 |
| Precision trap report block-floating dense (64x32 overflow/underflow) | Python | 2000 | 161.611 us | overflow_count=32, underflow_probe=32 |
| Precision trap report block-floating dense (64x32 overflow/underflow) | Rust | 20000 | 30.621 us | overflow_count=32, underflow_probe=32 |
| Precision overflow trap latch | HDL/Yosys | TRAP_WIDTH=1 | 3 cells | `$adff`+`$mux`+`$or` |
| Precision envelope report mixed dense (64x32 safe/underflow) | Python | 2000 | 297.029 us | max_abs_bound=132850, underflow_probe=32, width=19/3/+13 |
| Precision envelope report mixed dense (64x32 safe/underflow) | Rust | 20000 | 5.891 us | max_abs_bound=132850, underflow_probe=32, width=19/3/+13 |
| Precision envelope report block-floating dense (64x32 safe/underflow) | Python | 2000 | 295.845 us | max_abs_bound=78032768, underflow_probe=32, width=28/12/+4 |
| Precision envelope report block-floating dense (64x32 safe/underflow) | Rust | 20000 | 30.643 us | max_abs_bound=78032768, underflow_probe=32, width=28/12/+4 |
| Precision envelope guard | HDL/Yosys | N_OUTPUTS=32 | 67 cells | `$adff`+`$gt`+`$mux`+`$reduce_or` |
| Live-control parameter update sequence | Python+SystemVerilog | 20000 | 15.466 us AXI4-Lite; 16.588 us PCIe-MMIO | process affinity `8-9`, CRC32 update guard, checksum-mismatch, invalid-selection, read-only-bank, and partial-write traps, AXI trap simulation passed, PCIe commit simulation passed |
| AER strict-priority queue backpressure | Python+SystemVerilog | 4096 events x 100 repeats | 4.138 us/event | runtime cpuset shield 10-11, priority=0 violations, FIFO=0 violations, drop/deadline traps latched |
| ADC-to-spike quantiser | Python+SystemVerilog | 4096 samples x 100 repeats | 3.705 us/sample | cpuset 10-11, formal pass, Yosys 7675 cells |
| DCLS Q8.8 tent-kernel layer | Python+PyTorch+SystemVerilog | 4096 samples x 100 repeats | 6.349 us/sample | cpuset 10-11, PyTorch parity 5/5, formal pass, Yosys 106003 cells |
| DCLS Q8.8 tent-kernel layer | Rust | 4096 samples x 100 iterations x 7 repeats | 40.184 ns/sample | cpuset 10-11, overflow_count=0, active_tap_total=2808700 |
| UltraScale+ target contract | Python+Vivado Tcl | 2 manifests x 2000 iterations x 7 repeats | 963.964 us/manifest | 2026-10-22–23 scalar-IR rerun, shared host, CPU/RAM/context recorded |
| UltraScale+ target contract | Rust | 64x32 graph x 2000 iterations x 7 repeats | 4670.093 us/emit | 2026-10-22–23 scalar-IR rerun, shared host, resource estimates only |
| UltraScale+ dense folding | Python+SystemVerilog | 64x32 plan x 20000 iterations x 7 repeats | 2.447 us/plan | cpuset 10-11, 320 DSP/cycle, 7 compute cycles, bounded Yosys 240 cells |
| UltraScale+ dense folding | Rust | 64x32 plan x 20000 iterations x 7 repeats | 6.661 ns/plan | cpuset 10-11, 320 DSP/cycle, 7 compute cycles |
| Full pipeline (4 syn, 256 steps) | cpu | 200 | 1830.0 us | 139.9 Kstep/s |
| Full pipeline (16 syn, 256 steps) | cpu | 50 | 8678.5 us | 29.5 Kstep/s |
| gpu_pack_bitstream (65536) | cpu | 2000 | 375.9 us | 0.17 Gbit/s |
| gpu_vec_mac (64x32x16w) | cpu | 1000 | 736.4 us | 2.85 GOP/s |

## Headless synthesis on 2026-12-30

The measurements below use Yosys 0.70+post (`0c11ea09`). All four
designs synthesised under a long temporary path with no terminal.
Host timings are for regression checks on a shared machine. Cell counts
refer to the complete generic design before device mapping.

| Record | Result |
| --- | --- |
| [HDL and SPICE generators](bench_hdl_gen.json) | 295 cells in the safety monitor |
| [AER priority queue](local_python_2026-12-30_aer_priority_queue.json) | 4,672 cells, no priority or FIFO violations |
| [ADC-to-spike quantiser](local_python_2026-12-30_adc_to_spike_quantiser.json) | 1,662 cells, bounded check and cover passed |
| [DCLS Q8.8 in Python and SystemVerilog](local_python_2026-12-30_dcls_q88.json) | 15,230 cells, five PyTorch comparisons and the bounded check passed |
| [DCLS Q8.8 in Rust](local_rust_2026-12-30_dcls_q88.json) | 2,808,700 active taps and zero overflows per run, matching Python |

The [protocol and mapper comparison](../../docs/benchmarks/BENCHMARKS.md#synthesis-on-a-shared-host-2026-12-30)
explain how to interpret the timings. The dated rows below retain their
original toolchains.

The [Xilinx 7-series report](yosys_synth.json) covers 50 designs.
Only the SHD event core's AXI interface changed its resource counts.
The [synthesis comparison](../../docs/benchmarks/BENCHMARKS.md#12-fpga-resource-utilization)
isolates the 201 additional LUTs by mapping both versions of the RTL.

## Timing-aware formal framework - 2026-06-04

| Artefact | Cpuset | Surfaces | Key result |
| --- | --- | --- | --- |
| `local_python_2026-06-04_timing_formal_framework.json` | `10-11` | Python, SystemVerilog, nuXmv, Kind 2 | SymbiYosys/cvc5 pass in `1.476097` s; 16 nuXmv models and 16 Kind 2 nodes emitted |

The run records `hardware_measurement_claimed=false` and `runtime_cpuset_shield_claimed=true`. The nuXmv and Kind 2 binaries were not installed locally, so the benchmark validates deterministic model emission for those surfaces and records runtime execution as unavailable.

## ADC-to-spike quantiser - 2026-11-19

| Artefact | Affinity | Surfaces | Key result |
| --- | --- | --- | --- |
| `local_python_2026-11-19_adc_to_spike_quantiser.json` | `10-11` (`Intel Xeon E5-2640 @ 2.50 GHz`, shared load `78.67`) | Python, SystemVerilog | `14049.745` ns/sample; SymbiYosys 0.70 / cvc5 1.1.2 `bmc`+`cover` pass in `29.711` s; Yosys 0.70 `1662` cells in `9.053` s |

The run records `hardware_measurement_claimed=false`, `benchmark_isolation_mode=non-isolated-shared-host`, and `runtime_cpuset_shield_claimed=false` (the 2026-06-04 record `local_python_2026-06-04_adc_to_spike_quantiser.json` stays retained as history). This is contract, formal, and synthesis-estimate evidence, not board-level throughput evidence.

## DCLS Q8.8 RTL contract - 2026-06-04

| Artefact | Cpuset | Surfaces | Key result |
| --- | --- | --- | --- |
| `local_python_2026-06-04_dcls_q88.json` | `10-11` | Python, PyTorch, SystemVerilog | `6349.497` ns/sample; PyTorch parity 5/5; SymbiYosys/cvc5 bounded check in `1.533` s; Yosys `106003` cells |
| `local_rust_2026-06-04_dcls_q88.json` | `10-11` | Rust | `40.184` ns/sample median; `overflow_count=0`; `active_tap_total=2808700` |

The run records `hardware_measurement_claimed=false` and
`runtime_cpuset_shield_claimed=true` for the Python/SystemVerilog artefact.
This is local contract, bounded-formal, and synthesis-estimate evidence, not
Vivado ZU3EG timing evidence.

## UltraScale+ target contract - 2026-10-22

| Artefact | Surfaces | Median |
| --- | --- | ---: |
| `local_python_2026-10-22_ultrascale_plus_target.json` | Python, Vivado Tcl | 279.706 us/manifest |
| `local_rust_2026-10-22_ultrascale_plus_target.json` | Rust release | 2945.496 us/emit |

Measured hardware: Intel Core i5-11600K, 12 logical CPUs, 33,422,090,240 bytes
RAM, Linux 7.0.0-34. Toolchains: Python 3.12.14, NumPy 2.5.4, Rust 1.98.1.
Both protocols use seven repetitions of 2,000 iterations; Python generates two
manifests per iteration. Reports preserve samples, source hashes and host load.
These are shared-host diagnostics, with no exclusive CPU, inference-throughput
or board-validation claim. The Rust emitter now handles per-neuron weights and
probability conversion, so its work differs from June. Historical June reports
are preserved, but cpuset/affinity alone does not prove an exclusive reservation.
The 2,048-DSP figure is an estimator result, not a measured synthesis result.

## UltraScale+ dense folding - 2026-06-04

| Artefact | Cpuset | Surfaces | Key result |
| --- | --- | --- | --- |
| `local_python_2026-06-04_ultrascale_dense_folding.json` | `10-11` | Python, SystemVerilog | `2.447` us/plan median; 64x32 plan uses 320 DSPs per compute cycle and completes in 7 cycles; bounded 8x8 Yosys elaboration reports 240 cells |
| `local_rust_2026-06-04_ultrascale_dense_folding.json` | `10-11` | Rust | `6.661` ns/plan median; same 320-DSP, 7-cycle fold contract |

Both artefacts record runtime cpuset evidence. This is deterministic
resource-planning and HDL-elaboration evidence. It does not claim Vivado
board-level timing closure or replace the generic stochastic dense path.

## Live-control AXI4-Lite / PCIe-MMIO register window - 2026-07-14

| Artefact | Cpuset | Surfaces | Key result |
| --- | --- | --- | --- |
| `local_python_2026-06-04_live_control_updates.json` | process affinity `8-9`; no kernel-isolated core | Python, SystemVerilog, AXI4-Lite, PCIe-MMIO | staged-update medians: AXI4-Lite `15466.492` ns, PCIe-MMIO `16588.369` ns; static-regeneration medians: AXI4-Lite `96171.857` ns, PCIe-MMIO `146003.571` ns; AXI trap and PCIe commit simulations passed |
| the same file, captured again on 2026-12-22 | process affinity `8-9`; no kernel-isolated core; one-minute load `30.66` to `33.24` | as above | staged-update medians: AXI4-Lite `19606.004` ns, PCIe-MMIO `19993.207` ns; static-regeneration medians: AXI4-Lite `172740.143` ns, PCIe-MMIO `227198.571` ns; both simulations passed with checks that end them with an error, which those of July did not |

The PCIe surface is a register-window adapter contract over the same staged
parameter-bank core used by AXI4-Lite. The update guard is
`crc32-ieee-le-4x32`, computed over bank select, entry index, low data word, and
high data word. A partial write strobe raises sticky `partial_write` trap bit
`0x20` and returns a write error before control or staged-data registers change.
A stale CRC32 guard raises sticky `checksum_mismatch` trap bit
`0x4`, and an out-of-range bank/entry selection raises sticky
`invalid_selection` trap bit `0x8`. A write to a valid but read-only bank raises
sticky `read_only_bank` trap bit `0x10`, before any shadow load can occur. It does
not claim a full PCIe hard-IP endpoint implementation.
The same simulation retargets the selection registers after a valid shadow load
and verifies that commit still applies the originally accepted bank and entry.
Upstream PCIe hard IP must decode MMIO transactions into the single-clock
strobes exposed by the generated wrapper.

## Scalar native IR qualification rerun — 2026-10-22–23

The existing target-contract protocols were rerun after scalar arithmetic and
declared-type admission changes. The Python workload generates two target
manifests; Rust emits a 64x32 Dense graph. Their timings measure different work.

| Report | Median | Protocol |
| --- | ---: | --- |
| [Python](local_python_2026-10-22_scalar_ir_target.json) | 963.964 us/manifest | 2 manifests x 2,000 iterations x 7 repeats |
| [Rust](local_rust_2026-10-22_scalar_ir_target.json) | 4670.093 us/emit | 64x32 graph x 2,000 iterations x 7 repeats |

Hardware: Intel Core i5-11600K, 12 logical CPUs, 33,422,090,240 bytes RAM,
Linux 7.0.0-34. Python 3.12.14/NumPy 2.5.4 and Rust 1.98.1 release were used.
Both jobs used a 100% CPU quota and observed about 3.7 GHz with the powersave
governor. Load averages were 56.98–53.98 for Python and 31.39–30.18 for Rust.
All repetitions, commands, execution limits and source hashes are retained.
These are shared-host diagnostics; they establish no performance regression,
exclusive-core result, inference throughput or board measurement. Earlier
reports remain historical records. The resource estimate remains
2,048 DSPs against ZU3EG's 360-DSP budget, requiring folding or a larger target.

The report filenames retain the campaign start date, 2026-10-22; each capture
records its actual timestamp.

## FPGA calibration and compiler benchmarks (2026-11-28)

| Record | Workload |
| --- | --- |
| [Equation compilation](local_python_2026-11-20_fpga_equation_ir.json) | 12 workloads through the installed Python and native Rust compiler, 11 samples and two warmups each |
| [Equation call domains](local_python_2026-11-20_fpga_call_domain_equation_ir.json) | The 10 call-domain workloads from the same measured run |
| [Compound compiler](local_rust_2026-11-20_fpga_compound_ir.json) | 144 Rust release workloads measured on 2026-12-12, 10 compiler calls per sample and seven samples per workload |
| [Python target manifest](local_python_2026-11-20_ultrascale_plus_target.json) | 2 manifests, 2,000 iterations and seven repeats, 584.679 µs per manifest |
| [Rust target RTL](local_rust_2026-11-20_ultrascale_plus_target.json) | 64 × 32 Dense graph, 2,000 iterations and seven repeats, 5214.036 µs per emit |
| [Calibrated report parity](local_python_rust_2026-11-20_calibrated_fpga_report.json) | Six paired Python and Rust emit-and-report cases, 300 calls per sample and seven samples per case |

The compound inputs were qualified on the installed compiler with 10,730
matching direct SystemVerilog and CIRCT simulation observations. Calibration
and report validation uses its own out-of-context FPGA toolchain measurements
at 100 MHz. The benchmark durations measure the compiler on the recorded host.
