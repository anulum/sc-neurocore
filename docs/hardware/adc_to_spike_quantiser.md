<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2026 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2026 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->
<!-- Contact: www.anulum.li | protoscience@anulum.li -->
<!-- SC-NeuroCore — ADC-to-spike quantiser -->

# ADC-to-Spike Quantiser HDL

The ADC-to-spike quantiser converts sampled analogue probe data into AER events. It sits between the JESD204B receive wrapper and the strict-priority AER queue in the MIF B-dot probe path.

## Contract

The module lives at `hdl/sensors/adc_to_spike_quantiser.v` and exposes three stages:

1. ADC sample quantisation into a signed Q-format value, default Q8.8.
2. Decimation over a fixed sample window, with rounded average amplitude.
3. Deterministic rate-coded AER event generation, where `floor(abs(window_q) / threshold_q)` events are emitted after each completed window.

Negative windows use `BASE_ADDRESS + NEGATIVE_OFFSET`; non-negative windows use `BASE_ADDRESS`. `aer_polarity` is also exported so downstream bridges can preserve signed sensor direction without decoding addresses.

### Transfer timing

The RTL defines the cycle contract. Both interfaces sample ready and valid
immediately before the rising edge. When the last pending event transfers,
`adc_ready` is still low on that edge. A simultaneous ADC offer sets
`dropped_sample` and leaves the sample count and window unchanged. With a
valid threshold and configured rate, the next edge can accept a new sample.

In `tools/adc_to_spike_reference.py`, the handshake fields returned by
`step()` describe that edge. Counts, pending events and the loss flag describe
the state after it. The model's `adc_ready` property then describes readiness
for the next edge. Use `step()` for a source that cannot pause. The `run()`
helper waits until the input is ready before offering each sample.

## Safety behaviour

`adc_ready` is asserted only when the quantiser can accept a sample. If a source asserts `adc_valid` while `adc_ready` is low, `dropped_sample` latches high. If `threshold_q == 0`, `threshold_error` latches high and `adc_ready` remains low. Pending AER events remain stable under downstream backpressure until `aer_ready` consumes them.

The formal harness (`hdl/formal/sensors/adc_to_spike_quantiser.sby`, `bmc` and `cover` tasks) proves the local safety and signed-quantisation contract across both nominal (`ADC_WIDTH == Q_TOTAL`) and down-scaled (`ADC_WIDTH > Q_TOTAL`) configurations under bounded backpressure:

1. Ready-obeying ADC sources do not drop samples.
2. AER addresses match the encoded polarity.
3. Completed windows transfer their computed signed average and spike budget into registered diagnostics without false clamping.
4. Positive, negative, and interior non-clamped windows are covered across both scaling regimes.

## Replication

Run the focused tests:

```bash
PYTHONPATH=src .venv/bin/pytest tests/test_adc_to_spike_quantiser.py cosim/test_adc_to_spike_cosim.py -q
```

### Reproduce the benchmark

From the repository root, set `OUT` to an empty writable directory.
Install SymbiYosys, cvc5 and Yosys to collect the formal results and
the generic cell count alongside the Python timing.

```bash
python benchmarks/bench_adc_to_spike_quantiser.py \
  --samples 4096 --repeats 100 --json "$OUT/adc.json"
```

Each pass starts with fresh quantiser state. The report gives the median
of the 100 per-pass times per sample and the total spike count over
409,600 samples. Check `formal.passed` for the bounded check and cover
tasks. Check `yosys.exit_code` and `yosys.cells` separately. The driver
uses a temporary directory for each proof and records unavailable tools
explicitly.

The [December run](../benchmarks/BENCHMARKS.md#synthesis-on-a-shared-host-2026-12-30)
and the [previous measurements](../benchmarks/BENCHMARKS.md#adc-to-spike-quantiser-2026-11-19)
record host conditions. For a throughput comparison, reserve the cores
on the runner and record the actual isolation settings. CPU affinity
alone does not establish exclusive access.
