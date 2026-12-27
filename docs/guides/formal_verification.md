<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2026 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2026 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->
<!-- Contact: www.anulum.li | protoscience@anulum.li -->
<!-- SC-NeuroCore — Properties of generated hardware, decided by a formal tool -->

# Formal Verification Flow

A formal tool decides a property for every input and not only for those that a
simulation happens to use. This guide writes the checks of one compiled neuron, runs
them with the open tool SymbiYosys and reads the answer.

The formal files of the hardware library are a separate matter:
[tutorial 21](../tutorials/21_formal_verification.md) lists and runs them.

---

## 1. What is checked

`generate_sva()` writes these statements for a neuron from `compile_to_verilog()`.
All of them hold at the rising clock edge outside reset.

| Statement | Meaning |
|-----------|---------|
| `a_no_overflow_<state>` | The next state `<state>_raw`, before it is fitted to the word, lies inside the word |
| `a_<state>_not_stuck_max` | The state does not rest at its largest code for 100 cycles |
| `c_spike_reachable` | Some input makes the neuron spike |
| `c_no_spike` | Some cycle passes without a spike |
| `c_<state>_nonzero` | The state can differ from zero |
| `m_<input>_bound` | **Assumption**: the input stays inside the bounds that you give |

Three points decide what a `PASS` is worth:

- **The assumptions are yours.** A proof with `input_bounds` says nothing about
  inputs outside them.
- **Values inside the equation are not visible here.** Each product and quotient is
  narrowed to a word before the next state exists. Prove them with
  `prove_no_overflow()` from the [static analysis guide](static_analysis_guide.md).
- **The checks compare the circuit with these statements**, not with the Python
  model. The [co-simulation guide](cosimulation_guide.md) covers that comparison.

---

## 2. Requirements

SymbiYosys (`sby`), Yosys and an SMT solver must be on `PATH`. The examples use
Yices (`yices-smt2`). `generate_sby_script()` names Boolector unless you choose
another engine.

---

## 3. Prove that a neuron never overflows

Write the neuron, its checks and the job into one folder:

```python
from pathlib import Path

from sc_neurocore.compiler.equation_compiler import compile_to_verilog
from sc_neurocore.compiler.sby_formal import generate_sby_script
from sc_neurocore.compiler.static_analysis import generate_sva
from sc_neurocore.neurons.equation_builder import from_equations

neuron = from_equations(
    "dv/dt = -(v - E_L)/tau_m + I/C",
    threshold="v > -50",
    reset="v = -65",
    params=dict(E_L=-65, tau_m=10, C=1),
    init=dict(v=-65),
)
Path("sc_lif.v").write_text(compile_to_verilog(neuron, module_name="sc_lif"))

# The current stays between 0 and 20, which is 5120 in Q8.8.
checks = generate_sva(["v"], input_bounds={"I_t": (0, 5120)}, module_name="sc_lif")
Path("sc_lif_sva.sv").write_text(checks)

job = generate_sby_script("sc_lif", mode="prove", depth=20, engine="yices")
Path("sc_lif.sby").write_text(job)
```

Run the job in that folder:

```bash
sby -f sc_lif.sby
```

The last line reads `DONE (PASS, rc=0)`. The mode `prove` uses k-induction, so the
answer holds for every reachable state and for any number of cycles.

---

## 4. Read a counterexample

Without a bound, the current may take any value of the word:

```python
checks = generate_sva(["v"], module_name="sc_lif")
Path("sc_lif_sva.sv").write_text(checks)
job = generate_sby_script("sc_lif", mode="bmc", depth=20, engine="yices")
Path("sc_lif.sby").write_text(job)
```

```bash
sby -f sc_lif.sby
```

Now the job ends with `DONE (FAIL, rc=2)` and names the check:

```text
failed assertion sc_lif_formal.checks.a_no_overflow_v
```

The folder `sc_lif/engine_0/` holds the inputs that lead there as a waveform
(`trace.vcd`) and as a test bench (`trace_tb.v`). An overflow here means that the
circuit saturates, wraps or traps, as you chose with the overflow mode. Give the
input a bound, choose a wider format, or accept the behaviour knowingly.

The mode `bmc` searches from reset up to `depth` cycles. Its `PASS` says nothing
about later cycles.

---

## 5. Show that the neuron can spike

A check that forbids too much also passes when nothing happens at all. The mode
`cover` looks for inputs that reach each `c_…` statement:

```python
checks = generate_sva(["v"], input_bounds={"I_t": (0, 5120)}, module_name="sc_lif")
Path("sc_lif_sva.sv").write_text(checks)
job = generate_sby_script("sc_lif", mode="cover", depth=20, engine="yices")
Path("sc_lif.sby").write_text(job)
```

```bash
sby -f sc_lif.sby
```

`PASS` means that all of them were reached. With the bound `(0, 256)`, a current of
at most 1, the state stays below -55 and the job ends with `FAIL`, because no spike is
reachable.

---

## 6. How the checks reach the neuron

The file `<module>_sva.sv` holds the module `<module>_sva` with the checks. It is
joined to the neuron in one of two ways:

- **Yosys** has no working `bind`: version 0.70 refuses the word, version 0.33 reads
  it and drops the checks without a message. The file therefore holds a further module
  `<module>_formal` that contains the neuron and its checks. The job makes the state
  registers and the raw next states visible with `expose` and takes that module as top.
  It also assumes that the neuron starts in reset.
- **Every other tool** gets a `bind` line that attaches the checks to the neuron. A
  test reads this form with Verilator. No commercial formal tool has been tried.

The checks are plain clocked statements instead of `assert property`, because the open
edition of Yosys reads neither `default clocking` nor `disable iff`.

---

## 7. Other neurons

| Case | What to do |
|------|------------|
| Several states | Name all of them: `generate_sva(["v", "u"], …)` |
| Another format | Give the `data_width` and `fraction` of `compile_to_verilog()` |
| Further inputs | Each name in `input_bounds` becomes a port of the checks |
| A discrete map (`method="map"`) | Its next state is twice as wide as the word: `raw_width=2 * data_width` |

Products of states make the search much harder for the solver than sums do. If a job
does not finish, reduce the depth or the word width, or prove a smaller part.

---

## 8. If something fails

| Message | Cause | Remedy |
|---------|-------|--------|
| `sby: command not found` | SymbiYosys is missing | Install the formal tools of section 2 |
| `FAIL` in the mode `prove`, but not in `bmc` | The induction starts from states that cannot be reached | Increase the depth or bound the inputs |
| `FAIL` in the mode `cover` | No input inside the bounds reaches the statement | Widen the bounds or the depth |
| `Module … referenced in module … is not part of the design` | The names of the neuron and of its checks differ | Use the same `module_name` in all three calls |

A passed proof is one piece of evidence. It is no certification; the
[safety certification guide](safety_certification.md) describes the packets for one.

---

## See also

- [Static analysis](static_analysis_guide.md): overflow proof of an expression, guard bits
- [Verification and debugging](verification_debug.md): simulation of the same circuit
- [SymbiYosys documentation](https://yosyshq.readthedocs.io/projects/sby/)
