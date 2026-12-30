<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — Vivado CI gate contract
-->

# Vivado CI Gates

The default local and GitHub-hosted test lanes do not require Vivado.
The three UltraScale+ synthesis tests below are opt-in. They need a vendor
installation, target-device support and enough disk and memory for synthesis
or implementation runs.

## Runner contract

Set `MIF_VIVADO_CI=1` only on a runner that provides:

- Vivado 2024.2 on `PATH` as `vivado`;
- Xilinx Zynq UltraScale+ device support for `xczu3eg-sbva484-1-e`;
- enough scratch space for Vivado project directories and report output;
- no public hardware-measurement claim unless a matching board, pin map, timing
  report, utilisation report, and power report are committed as evidence.

Without `MIF_VIVADO_CI=1`, these tests skip intentionally. With the variable set
but without `vivado` on `PATH`, they also skip rather than pretending the runner
validated synthesis.

## Test selector

```bash
MIF_VIVADO_CI=1 PYTHONPATH=src:. python -m pytest \
  tests/test_ultrascale_plus_flow.py \
  tests/test_adc_to_spike_quantiser_synth.py \
  tests/test_dcls_synth_zu3eg.py \
  -q
```

| Test file | What it proves |
| --- | --- |
| `tests/test_ultrascale_plus_flow.py` | Generates a ZU3EG Vivado Tcl project from a manifest and runs the UltraScale+ batch flow. |
| `tests/test_adc_to_spike_quantiser_synth.py` | Elaborates the ADC-to-spike quantiser RTL through Vivado. |
| `tests/test_dcls_synth_zu3eg.py` | Synthesises the DCLS layer core out of context for the ZU3EG target. |

These tests are synthesis-flow gates. They do not by themselves establish board
timing closure, routed power, or hardware energy numbers. Publish those claims
only with committed Vivado reports and the exact runner, device, constraint, and
workload context.

## Zynq resource checks

`tests/test_vivado_route_evidence.py` and `tests/test_vivado_diagnostics.py`
use a Vivado 2025.2 recording of a Zynq-7000 synthesis run with the top module
`no_such_top`. The recording starts at the first error and runs through the
end of the log. The last 600 bytes alone omit the missing module. The tests
check that the report names it first, keeps the failed design command and
leaves the verdict undetermined.

The route tests also exercise the installed executable when `vivado` is on
`PATH`, independently of `MIF_VIVADO_CI`. Hosted Linux runs Icarus Verilog
on the recorded RTL to exercise the batch process, including launch failures
and timeouts. Every module in `safety_cert` participates in hosted coverage.
The process runner also has a separate measurement on a host with Vivado.
