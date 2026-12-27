<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Tutorial 09: Compare the Python Model With the Hardware

A co-simulation gives a circuit and a Python model the same input and compares their outputs, clock cycle by
clock cycle. It shows before a design goes to an FPGA whether the circuit does what the Python program does.

This page does so for the leaky integrate-and-fire neuron. It exists twice:

| | Where | Numbers |
|---|---|---|
| Python | `sc_neurocore.FixedPointLIFNeuron` | integers, wrapped to 16 bits as in the circuit |
| Verilog | `sc_lif_neuron.v`, part of the package | signed 16-bit words, 8 bits of them after the point |

The examples build on one another; run them in order. They need [Icarus
Verilog](https://steveicarus.github.io/iverilog/), which provides the commands `iverilog` and `vvp`.

## 1. The Python side

With 8 bits after the point the number 256 stands for 1.0. In each step the neuron loses the share `leak_k / 256` of
its potential and gains `I_t * gain_k / 256`. At the threshold, 256 by default, it fires:

```python
import numpy as np
from sc_neurocore import FixedPointLIFNeuron

currents = np.random.default_rng(1).integers(-20, 60, size=500)
neuron = FixedPointLIFNeuron(refractory_period=2)
python = np.array([neuron.step(leak_k=16, gain_k=256, I_t=int(current)) for current in currents])
print("spikes:", python[:, 0].sum(), "largest potential:", python[:, 1].max())

np.savetxt("stimulus.txt", currents, fmt="%d")
```

```text
spikes: 19 largest potential: 253
```

Here `leak_k=16` takes away one sixteenth in each step.

## 2. The hardware side

The package holds the Verilog source. A testbench drives it with the same numbers and writes down what comes out:

```python
from pathlib import Path
from sc_neurocore.hdl.resources import baseline_primitive_text

Path("sc_lif_neuron.v").write_text(baseline_primitive_text("sc_lif_neuron.v"), encoding="utf-8")
Path("tb_lif.v").write_text(r"""
`timescale 1ns / 1ps
module tb_lif;
    parameter integer REFRACTORY = 2;
    reg clk = 0, rst_n = 0;
    reg signed [15:0] current = 0;
    wire spike;
    wire signed [15:0] potential;
    integer stimulus, result, value;

    sc_lif_neuron #(.REFRACTORY_PERIOD(REFRACTORY)) neuron (
        .clk(clk), .rst_n(rst_n), .leak_k(16'sd16), .gain_k(16'sd256),
        .I_t(current), .noise_in(16'sd0), .spike_out(spike), .v_out(potential)
    );
    always #5 clk = ~clk;

    initial begin
        stimulus = $fopen("stimulus.txt", "r");
        result = $fopen("rtl_output.txt", "w");
        repeat (2) @(negedge clk);
        rst_n = 1;
        while ($fscanf(stimulus, "%d", value) == 1) begin
            current = value;
            @(negedge clk);  // the neuron has computed at the rising edge in between
            $fdisplay(result, "%0d %0d", spike, potential);
        end
        $fclose(result);
        $finish;
    end
endmodule
""", encoding="utf-8")
```

## 3. Compare

```python
import subprocess


def simulate(*options):
    """Compile and run the testbench and return a row (spike, potential) for each step."""
    subprocess.run(["iverilog", "-g2012", *options, "-o", "tb_lif", "tb_lif.v", "sc_lif_neuron.v"], check=True)
    subprocess.run(["vvp", "tb_lif"], check=True, capture_output=True)
    return np.loadtxt("rtl_output.txt", dtype=int)


verilog = simulate()
print("steps:", len(verilog), "- all equal:", np.array_equal(python, verilog))
```

```text
steps: 500 - all equal: True
```

The comparison proves nothing about inputs that you have not tried. Choose them so that the neuron fires, rests,
falls below zero and comes near the ends of the 16-bit range, if that can happen in your design.

## 4. What a difference looks like

The two sides have different defaults: the Python neuron rests for 2 steps after a spike, the Verilog module for 0.
Leave the parameter out on one side, and they part at the first spike:

```python
verilog = simulate("-Ptb_lif.REFRACTORY=0")
first = np.flatnonzero((python != verilog).any(axis=1))[0]
print("spike at step", np.flatnonzero(python[:, 0])[0], "- first difference at step", first)
print("Python:", python[first], "Verilog:", verilog[first])
```

```text
spike at step 22 - first difference at step 23
Python: [0 0] Verilog: [ 0 23]
```

Look at the first difference only. All later ones may follow from it.

## 5. The bitstream encoder

`FixedPointBitstreamEncoder` models `sc_bitstream_encoder.v` in the same way. Each step gives a one when a shift
register with feedback holds a number below `x_value`, so the share of ones is close to `x_value / 65536`:

```python
from sc_neurocore import FixedPointBitstreamEncoder

encoder = FixedPointBitstreamEncoder(seed_init=0xACE1)
bits = [encoder.step(x_value=16_384) for _ in range(65_535)]
print("ones:", sum(bits), "of", len(bits))
print("the register is back at its start:", encoder.lfsr.reg == 0xACE1)
```

```text
ones: 16383 of 65535
the register is back at its start: True
```

After 65,535 steps the register has held every number except zero once, and the bits repeat.

## Other models

- A neuron that the [equation compiler](33_equation_to_verilog.md) has made comes with a testbench. The
  [co-simulation guide](../guides/cosimulation_guide.md) lists the models that are compared in the tests, with the
  number format and the allowed difference of each.
- In a source checkout `scripts/cosim_gen_and_check.py --generate` writes stimuli for this neuron, and `--check`
  compares a recording with the Python model.

A simulation that agrees says nothing about timing. Whether the circuit reaches its clock on a device is what
synthesis and place-and-route report.

## Further reading

- [Tutorial 13: Fixed-Point Design](13_fixed_point_design.md) chooses the number of bits.
- [Tutorial 21: Formal Verification](21_formal_verification.md) proves properties for all inputs.
- The [toolchain guide](../hardware/FPGA_TOOLCHAIN_GUIDE.md) says how to install the hardware tools.
