<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2026 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2026 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->
<!-- Contact: www.anulum.li | protoscience@anulum.li -->
<!-- SC-NeuroCore — Formal verification inventory and qualification -->

# Tutorial 52: Formal Equivalence Verification

Two circuits get the same inputs, and a solver looks for any inputs that make their outputs differ. This page
does it for the LIF neuron of the library and a short reference model, and shows how to set it up for a pair of
your own.

## What You'll Learn

- What formal equivalence means vs co-simulation
- How the miter circuit works
- How to run a SymbiYosys proof
- How to generate custom equivalence proofs

## Why formal verification?

A co-simulation compares two models on the inputs that you chose. The neuron takes four words of 16 bits in every
clock cycle, so there are 2^64 inputs for one cycle alone. A bounded proof covers all of them, for every sequence
of inputs up to a number of cycles that you set. It says nothing about longer sequences.

## Pre-Built Proof: LIF Neuron

The repository includes a ready-to-run proof in `hdl/equiv/`:

```bash
# Requires: sby (SymbiYosys), yosys, z3
cd hdl/equiv
sby -f equiv_lif.sby
```

If the proof passes, SymbiYosys prints `PASS`: the design under test, `sc_lif_neuron`, and the reference,
`sc_lif_reference`, give the same spikes and the same potential for every sequence of inputs up to 30 clock
cycles, the first of which are the reset.

## From Python

```python
from sc_neurocore.nas.equiv import check_equivalence

# Without run=True nothing is checked: the status is NOT_RUN
result = check_equivalence(run=False)
print(result.status, result.passed)

# Run the proof (requires sby, yosys and z3 on PATH)
result = check_equivalence(run=True, depth=30)
print(result.summary())
```

```text
NOT_RUN False
Equivalence [sc_lif_neuron]: PROVED (BMC depth=30, engine=smtbmc z3)
```

A run copies the two Verilog sources into a temporary directory with a
generated miter and `.sby` script, so nothing is written into `hdl/`.
`result.status` is `PROVED` (no mismatch up to `depth` cycles), `REFUTED`
(SymbiYosys found a counterexample), `TIMEOUT` (the `timeout_s` limit,
300 s by default, stopped it), `ERROR` (the tools failed, for example on
Verilog that does not parse) or `TOOL_MISSING` (sby, yosys or z3 is not
on `PATH`). `result.passed` is true only for `PROVED`.

`depth` must be at least 5: the circuit is held in reset for the first clocks, and a
shorter check would end before the two models are compared once.

## How It Works

1. **Reference model**: a short Verilog model written by hand after the
   equations of the Python class `FixedPointLIFNeuron` (Q8.8 fixed-point).

2. **Miter circuit**: Drives both DUT and reference with identical
   symbolic inputs, which stand for every value:

   ```text
   [symbolic inputs] → DUT     → spike_dut, v_dut
                     → Reference → spike_ref, v_ref

   assert(spike_dut == spike_ref)
   assert(v_dut == v_ref)
   ```

3. **Bounded model checking**: the solver Z3 looks for a sequence of
   inputs that violates an assertion. When there is none up to the chosen
   depth, the two circuits are equal up to that depth.

## Generating Custom Proofs

```python
from sc_neurocore.nas.equiv import generate_miter, generate_sby

# Generate miter for a different module pair
verilog = generate_miter(
    dut_module="sc_lif_neuron",
    ref_module="sc_lif_reference",
    top_name="my_equiv_check",
    data_width=8,
    fraction=4,
)

# Generate SymbiYosys script
sby = generate_sby(
    top_name="my_equiv_check",
    verilog_files=["my_equiv_check.v", "dut.v", "ref.v"],
    depth=50,
)
```

## Proof Scope

The current LIF equivalence proof covers:

- Membrane potential update (leak + input + noise)
- Threshold crossing and spike generation
- Reset after spike
- Q8.8 fixed-point arithmetic

Not covered:

- The Python class itself: the proof compares two Verilog modules. That Python and Verilog agree is tested on
  chosen inputs, as in [Tutorial 9](09_hardware_cosimulation.md).
- Verilog that the equation compiler generates: a generated neuron needs a reference and a proof of its own
- The refractory period, which is 0 in the proof
- Several neurons and their connections
- The multiplication by synaptic weights

## Co-simulation and formal verification

| Property | Co-simulation | Equivalence proof |
|----------|---------------|-------------------|
| Inputs | Those that you chose | Every sequence up to the depth |
| Finds a difference | When a chosen input shows it | When it appears within the depth |
| Result of a failure | The values that differ | A counterexample as a waveform |
| Tools | Icarus Verilog or Verilator | SymbiYosys, Yosys and Z3 |

The time of a proof grows with the depth and with the circuit, above all with its multipliers. Co-simulate while
you develop, and prove the finished circuit.

## In the Studio

The Studio compares a compiled model with simulated Verilog ([Compiler Inspector](../studio/compiler-inspector.md),
[Studio guide](../guides/studio.md)). It runs no proof. `check_equivalence` takes two modules with the ports of
`sc_lif_neuron`; for a circuit with other ports write the miter yourself, after the one that `generate_miter`
gives.

## Comparison

| Feature | SC-NeuroCore | Brian2 | snnTorch | NEST |
|---------|:-----------:|:------:|:--------:|:----:|
| Formal verification | 95 proof jobs, 656 formal statements | No | No | No |
| Equivalence proof | LIF (BMC, Z3) | No | No | No |
| Co-simulation | Python ↔ Verilog | No | No | No |
| RTL generation | Yes | No | No | No |

The columns for the other simulators say what their own packages ship; none of
them generates a hardware description that could be proved.

## References

- E. M. Clarke, T. A. Henzinger, H. Veith and R. Bloem (eds.), *Handbook of Model Checking*, Springer, 2018,
  [doi:10.1007/978-3-319-10575-8](https://doi.org/10.1007/978-3-319-10575-8)
- [Documentation of SymbiYosys](https://yosyshq.readthedocs.io/projects/sby/en/latest/)
