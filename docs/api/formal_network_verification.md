<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2027 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2027 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->

# Network Formal Verification

`sc-neurocore formal verify-network` emits a deterministic dense LIF fixture,
SystemVerilog assertions, a SymbiYosys job file, and a validated JSON report for
network-level rate, refractory, antagonistic-output exclusion, temporal
separation, population coactivation, and post-coactivation population-silence
checks, plus bounded global inactivity checks. The command is designed for CI and release evidence: invalid
contracts fail before artefacts are accepted, and counterexample traces are
replayed against the same property parameters recorded in the report.

```bash
sc-neurocore formal verify-network \
  --module-name dense_lif_frontier_fixture \
  --input-width 3 \
  --output-width 2 \
  --state-width 16 \
  --output-index 0 \
  --window-cycles 8 \
  --max-spikes 4 \
  --refractory-cycles 2 \
  --antagonistic-pair 0,1 \
  --temporal-separation 0,1,2 \
  --coactivation-cap 1 \
  --population-silence 2,2 \
  --population-inactivity 3 \
  --output build/formal
```

The default report path is
`build/formal/formal_rate_bound_report.json`. Supplying `--out` writes the same
schema to an explicit path.

## Generated Artefacts

For a module named `dense_lif_frontier_fixture`, the command writes:

| Artefact | Purpose |
|----------|---------|
| `dense_lif_frontier_fixture.v` | Deterministic dense LIF fixture RTL |
| `dense_lif_frontier_fixture_rate_bound.sv` | Rate-bound assertion module and `bind` statement |
| `dense_lif_frontier_fixture_refractory.sv` | Refractory assertion module and `bind` statement, when `--refractory-cycles` is set |
| `dense_lif_frontier_fixture_antagonistic.sv` | Antagonistic-output exclusion assertion module and `bind` statement, when `--antagonistic-pair` is set |
| `dense_lif_frontier_fixture_temporal_separation.sv` | Temporal-separation assertion module and `bind` statement, when `--temporal-separation` is set |
| `dense_lif_frontier_fixture_population_coactivation.sv` | Population coactivation assertion module and `bind` statement, when `--coactivation-cap` is set |
| `dense_lif_frontier_fixture_population_silence.sv` | Post-coactivation population-silence assertion module and `bind` statement, when `--population-silence` is set |
| `dense_lif_frontier_fixture_population_inactivity.sv` | Bounded population-inactivity assertion module and `bind` statement, when `--population-inactivity` is set |
| `dense_lif_frontier_fixture_formal_bundle.sv` | Combined assertion bundle and the module `dense_lif_frontier_fixture_proof`, from which SymbiYosys starts |
| `dense_lif_frontier_fixture.sby` | Bounded model checking job file |
| `formal_rate_bound_report.json` | Machine-readable verification report |

`--run-symbiyosys` executes `sby -f <module>.sby` in the output directory when
`sby`, `yosys` and the solver are available on `PATH`. `--formal-engine` names
the solver: `yices` (the default), `z3` or `boolector`. If one of them is not
installed, the command still writes the generated artefacts and records
`tool_unavailable` in the report instead of fabricating a proof result. A refuted
contract, a run without a verdict and a replay violation return a non-zero exit code.

## What a Proof Says

The proof starts from the module `<module>_proof`. It holds the network and one
instance of each assertion module, leaves the inputs free and assumes that the
reset is active in the first cycle. The job counts the assertions that Yosys has
read, so a run that checks nothing ends with an error. The `bind` statements are
for simulators and formal tools that read them: Yosys 0.33 ignores `bind`, and
Yosys 0.70 refuses it.

| `--formal-mode` | A pass means |
|-----------------|--------------|
| `bmc` | No input breaks a contract within `--formal-depth` cycles |
| `prove` | No input ever breaks a contract |
| `cover` | Every output can spike within `--formal-depth` cycles, so the contracts speak of something that happens |

The windows of a rate bound follow one another from the reset on, and each valid
sample belongs to one of them. `--spike-trace` counts in the same windows.

The time of a proof grows quickly with the depth and with the number of outputs;
`--formal-depth` bounds it.

An induction (`prove`) often finds neither a proof nor a counterexample, because
it starts from states that the network never reaches. The report then has the
status `no_verdict` and not `failed`, as after a fault of the tools, and the exit
status of the command is 1.

A refuted contract is printed with the cycle in which it breaks and with the
trace, a VCD file of all signals:

```text
SymbiYosys failed: returncode=2
  failed assertion dense_lif_frontier_fixture_proof.dense_lif_frontier_fixture_refractory_sva_i.a_output0_refractory at dense_lif_frontier_fixture_formal_bundle.sv:74.13-74.65 step 6
  trace: build/formal/dense_lif_frontier_fixture/engine_0/trace.vcd
```

The potential of an output rises by a fixed weight for each active input, falls by
a leak in each valid sample and rests at zero, so the network is silent without
input. All outputs of the generated network add up the same inputs, so they spike
together, in every second sample while all inputs are active. The command at the
top of this page therefore ends with status 1 when `--run-symbiyosys` is added:
two silent cycles after a spike, the exclusion and the separation of the two
outputs, one active output at a time and a bound on the silence are not true of
this network. One silent cycle (`--refractory-cycles 1`,
`--population-silence 2,1`) and `--coactivation-cap 2` are.

*Correction, 27 December 2026.* Up to release 4.3.0 `--run-symbiyosys` could not
check any contract. The job did not find its files, Yosys could not read them, and
the start from the reset was not assumed. Each run was reported as `failed`,
which says nothing about the network.

## Report Contract

Reports are versioned by `FORMAL_NETWORK_REPORT_SCHEMA_VERSION` and validated by
`validate_formal_network_report` before they are written. The stable top-level
fields are:

| Field | Meaning |
|-------|---------|
| `schema_version` | Formal report schema identifier |
| `network` | Dense LIF fixture dimensions, signal names, and module name |
| `rate_bound` | Output index, window length, and max spike budget |
| `refractory` | Optional output index and refractory-cycle contract |
| `antagonistic_exclusion` | Optional mutually-exclusive output pair contract |
| `temporal_separation` | Optional bidirectional temporal gap contract for a nominated output pair |
| `population_coactivation` | Optional population-level cap on simultaneously active outputs |
| `population_silence` | Optional global silence window after a population coactivation trigger |
| `population_inactivity` | Optional bound on consecutive valid cycles with no active outputs |
| `artifacts.rtl` | Generated RTL fixture path |
| `artifacts.sva` | Compatibility alias for the rate-bound assertion path |
| `artifacts.rate_sva` | Generated rate-bound assertion path |
| `artifacts.refractory_sva` | Generated refractory assertion path or `null` |
| `artifacts.antagonistic_sva` | Generated antagonistic-output assertion path or `null` |
| `artifacts.temporal_sva` | Generated temporal-separation assertion path or `null` |
| `artifacts.population_sva` | Generated population coactivation assertion path or `null` |
| `artifacts.population_silence_sva` | Generated population-silence assertion path or `null` |
| `artifacts.population_inactivity_sva` | Generated population-inactivity assertion path or `null` |
| `artifacts.formal_bundle` | Combined assertion bundle path |
| `artifacts.sby` | SymbiYosys job path |
| `artifacts.report` | Report path |
| `rate_replay` | Counterexample replay result for the rate-bound contract |
| `replay` | Backward-compatible alias of `rate_replay` |
| `refractory_replay` | Counterexample replay result for the refractory contract |
| `antagonistic_replay` | Counterexample replay result for the antagonistic-output exclusion contract |
| `temporal_replay` | Counterexample replay result for the temporal-separation contract |
| `population_replay` | Counterexample replay result for the population coactivation contract |
| `population_silence_replay` | Counterexample replay result for the population-silence contract |
| `population_inactivity_replay` | Counterexample replay result for the population-inactivity contract |
| `symbiyosys` | Tool status (`not_requested`, `tool_unavailable`, `passed`, `failed` or `no_verdict`), command, return code, verdict, stdout, and stderr; for a refuted contract also `violations` and `trace` |

The validator rejects unknown schema versions, invalid network dimensions,
invalid property parameters, mismatched replay aliases, mismatched `.sby`
references, path traversal outside an optional artefact root, and missing
artefact files when filesystem validation is requested.

```python
import json
from pathlib import Path

from sc_neurocore.formal import validate_formal_network_report

report_path = Path("build/formal/formal_rate_bound_report.json")
if report_path.is_file():  # written by the command above
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    validate_formal_network_report(payload, artifact_root=report_path.parent)
```

## Python API

The CLI is backed by the same public formal helpers exposed from
`sc_neurocore.formal`:

```python
from sc_neurocore.formal import (
    DenseLIFNetworkSpec,
    NetworkAntagonisticOutputExclusion,
    NetworkOutputTemporalSeparation,
    NetworkPopulationCoactivationCap,
    NetworkPopulationInactivityBound,
    NetworkPopulationSilenceAfterCoactivation,
    NetworkRateBound,
    NetworkRefractoryInvariant,
    compile_dense_lif_fixture_rtl,
    compile_network_antagonistic_exclusion_sva,
    compile_network_population_coactivation_sva,
    compile_network_population_inactivity_sva,
    compile_network_population_silence_sva,
    compile_network_proof_top,
    compile_network_rate_bound_sva,
    compile_network_refractory_sva,
    compile_network_temporal_separation_sva,
    validate_formal_network_report,
)
```

`compile_dense_lif_fixture_rtl` emits the deterministic fixture RTL.
`compile_network_rate_bound_sva`, `compile_network_refractory_sva`,
`compile_network_antagonistic_exclusion_sva`, and
`compile_network_temporal_separation_sva`, and
`compile_network_population_coactivation_sva`, and
`compile_network_population_silence_sva`, and
`compile_network_population_inactivity_sva` emit SystemVerilog assertion modules
that Yosys reads, each with a `bind` statement for other tools.
`compile_network_proof_top` joins the network and the assertion modules of a list
of contracts for Yosys. The report validator is
intentionally independent of the CLI so CI jobs and downstream release tooling
can validate archived evidence without regenerating artefacts.

## CI Evidence Check

Repository CI jobs can use `tools/verify_formal_network_evidence.py` as the
single formal-evidence gate. The tool runs `sc-neurocore formal verify-network`
with contracts that the fixture keeps, passes `--run-symbiyosys` only when `sby`
is available, then reloads
`formal_rate_bound_report.json` and validates it with
`validate_formal_network_report(..., artifact_root=<output>)`.

```bash
PYTHONPATH=src python tools/verify_formal_network_evidence.py \
  --output build/formal-evidence \
  --summary build/formal-evidence/summary.json
```

Without further options the tool asks for contracts that the generated network
keeps: four spikes in eight samples, one silent sample after a spike, at most as
many active outputs as there are, and one silent sample after two outputs were
active together. `--antagonistic-pair`, `--temporal-separation` and
`--population-inactivity` add contracts; the network breaks each of them, so they
show what a refuted contract looks like.

*Correction, 27 December 2026.* Up to release 4.3.0 the tool asked for contracts
that the network breaks. It could pass only where `sby` was not installed, and it
then checked the files and the report, not the contracts.

The tool verifies every generated output index. For an `--output-width 2`
fixture it writes per-output artefacts under:

```text
build/formal-evidence/output_0/formal_rate_bound_report.json
build/formal-evidence/output_1/formal_rate_bound_report.json
```

It also writes `formal_network_coverage_manifest.json`, whose stable coverage
fields are:

| Field | Meaning |
|-------|---------|
| `output_width` | Number of output bits that require formal evidence |
| `required_outputs` | Complete output-index list expected by CI |
| `covered_outputs` | Output indexes with validated rate/refractory/antagonistic/temporal/population/silence/inactivity reports |
| `all_outputs_covered` | `true` only when every output has validated evidence |
| `reports` | Per-output report paths, artefact roots, property metadata, and SymbiYosys status |

The summary JSON records every executed command, return code, captured output,
artefact root, coverage-manifest path, whether SymbiYosys was requested, and
the final pass/fail state. Missing per-output reports, reports that target the
wrong output index, or artefact paths outside the per-output root fail the gate.
A missing `sby` binary is not treated as a fabricated proof; it simply keeps
SymbiYosys unrequested while still enforcing generated artefact and report
schema validity. `symbiyosys_requested` in the summary tells both cases apart.
Contracts that the fixture breaks, such as `--coactivation-cap 1`, fail the gate
wherever `sby` is installed.

## Scope

The current command verifies generated properties over a deterministic dense LIF
fixture. It does not claim whole-model biological correctness and does not
replace model-specific validation, simulation parity, or hardware synthesis
evidence. Its purpose is a strict, reproducible formal-evidence surface for
network-level spike-rate, refractory, antagonistic-output, temporal
separation, population coactivation, post-coactivation population-silence, and
bounded population-inactivity invariants.
