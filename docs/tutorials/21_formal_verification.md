<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Tutorial 21: Prove Properties of a Circuit

A formal proof shows that a property of a circuit holds for every input that you allow, while a simulation
covers only the inputs that you try. You write down what must always hold, and a solver either proves it or
shows a run in which it fails.

This tutorial proves a property of a small counter with [SymbiYosys](https://symbiyosys.readthedocs.io/) and then
shows the jobs that the library keeps for its own circuits.

The examples build on one another; run them in order. They need the programs `sby`, `yosys` and `z3`. The
[OSS CAD Suite](https://github.com/YosysHQ/oss-cad-suite-build) contains all three.

## 1. A circuit with its properties

The counter counts spikes and stops at ten:

```python
import re
import subprocess
from pathlib import Path

DESIGN = """
module counter (input wire clk, input wire rst_n, input wire spike, output reg [3:0] count);
    always @(posedge clk)
        if (!rst_n) count <= 0;
        else if (spike && count < 10) count <= count + 1;

`ifdef FORMAL
    reg started = 0;
    always @(posedge clk) begin
        started <= 1;
        if (!started) assume (!rst_n);
        if (started) assert (count <= 10);
        cover (started && count == 10);
    end
`endif
endmodule
"""
```

| Word | What it says |
|------|--------------|
| `assert` | this holds in every run |
| `assume` | only runs in which this holds are looked at; here every run begins with a reset |
| `cover` | there is a run in which this happens |

The properties stand between `` `ifdef FORMAL `` and `` `endif ``. Synthesis and simulation do not see them.

## 2. A job

The file with the ending `.sby` says what to do:

```python
JOB = """
[tasks]
prove
cover

[options]
prove: mode prove
cover: mode cover
depth 15

[engines]
smtbmc z3

[script]
read -formal counter.v
prep -top counter

[files]
counter.v
"""
Path("counter.sby").write_text(JOB)


def run(design):
    """Run both tasks of the job and return what sby prints."""
    Path("counter.v").write_text(design)
    return subprocess.run(["sby", "-f", "counter.sby"], capture_output=True, text=True).stdout


def verdicts(printed):
    """Return the verdict of each task."""
    return dict(sorted(re.findall(r"\[counter_(\w+)\] DONE \((\w+)", printed)))


print(verdicts(run(DESIGN)))
```

```text
{'cover': 'PASS', 'prove': 'PASS'}
```

The counter never passes ten, and it can reach ten. What such a result covers depends on the mode:

- `mode bmc` looks at all runs up to `depth` steps. It says nothing about later steps.
- `mode prove` also shows that a longer run cannot break the property. This result has no limit in time. When the
  solver finds no such argument, the answer is `UNKNOWN`, which does not mean that the property is wrong.
- `mode cover` looks for the runs that `cover` asks for, up to `depth` steps.

## 3. A mistake

One character more, and the counter goes one step too far:

```python
printed = run(DESIGN.replace("count < 10", "count <= 10"))
print(verdicts(printed))
print(re.search(r"failed assertion .* at (counter\.v:\d+).* (step \d+)", printed).groups())
print(Path("counter_prove/engine_0/trace.vcd").exists())
```

```text
{'cover': 'PASS', 'prove': 'FAIL'}
('counter.v:12', 'step 13')
True
```

`sby` gives the line of the property and the step in which it notices the failure. The file `trace.vcd` holds the
run that leads there. A viewer for waveforms such as GTKWave opens it.

## 4. A proof of nothing

An assumption that is too strong makes every property true. Here the reset never ends:

```python
print(verdicts(run(DESIGN.replace("if (!started) assume (!rst_n);", "assume (!rst_n);"))))
```

```text
{'cover': 'FAIL', 'prove': 'PASS'}
```

The proof still passes, although the counter never counts. Only `cover` shows it. Give every group of properties at
least one `cover` for the case that matters.

## 5. The jobs of the library

A source checkout has the jobs under `hdl/formal/`:

| Inventory | Count |
|-----------|------:|
| SymbiYosys `.sby` proof jobs | 95 |
| `assert(...)` statements | 456 |
| `assume(...)` statements | 139 |
| `cover(...)` statements | 80 |
| Total formal statements | 675 |

**Total: 95 SymbiYosys proof jobs and 675 formal statements (456 assert, 139 assume, 80 cover).**

These numbers count what is written down, not what is proven. Most jobs use `mode bmc` and cover only the first
steps after a reset. For some large neuron models the solvers have not finished within their limits. The page on
[external formal evidence](../formal/external_results.md) lists which results exist and what is still open.

Run one job:

```bash
cd hdl/formal
sby -f sc_lif_neuron.sby
```

This one proves four things about the neuron `sc_lif_neuron` in `mode prove`. The threshold, the refractory period and
the width of the numbers are fixed; the input, the leak, the gain and the noise are free:

- During a reset the potential is at rest.
- With a spike the potential goes to its reset value.
- In the refractory period there is no spike, and the potential stays at rest.
- The counter of the refractory period stays within its limit.

It does not prove that the neuron integrates its input correctly. The comparison with the Python model in
[Tutorial 09](09_hardware_cosimulation.md) looks at that, for the inputs that it tries.

The jobs of the neuron models are in `hdl/formal/catalogue/`, and two more folders are `timing/` and `sensors/`. The
solver stands under `[engines]`; the library uses Z3, cvc5 and Yices. The jobs `sc_axil_cfg.sby`,
`sc_firing_rate_bank.sby` and `sc_neurocore_top.sby` also need the program `sv2v`.

A run of all jobs takes hours. The workflow `yosys-synth.yml` does it when it is started by hand with
`run_all_formal`, and not at every change.

## 6. Add a job

1. Write a module `my_module_formal.v` that contains your circuit and the properties, or put the properties into the
   circuit as above.
2. Copy a `.sby` file and change the names of the files and the top module.
3. Break the circuit on purpose and look whether the proof fails. A property that no mistake can break is of no use.

## Further reading

- [Tutorial 52: Formal Equivalence](52_formal_equiv.md) proves that two circuits do the same.
- [Tutorial 60: Temporal Verification](60_temporal_verification.md) checks properties of recorded spikes.
- [Hardware Guide](../hardware/HARDWARE_GUIDE.md)
