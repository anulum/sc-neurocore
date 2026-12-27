<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Tutorial 40: Prepare an FPGA Project

This tutorial writes a network as Verilog, prepares a build project for an FPGA and measures how well a PyTorch
network fits the numbers of the chip. Two commands do it:

| Command | What you get |
|---------|--------------|
| `sc-neurocore compile-nir` | your network in Verilog, for graphs of the kinds that the compiler supports |
| `sc-neurocore deploy` | a project with build files around one sample neuron, and for a PyTorch network a report on how well it fits the numbers of the chip |

`deploy` does not put your network into the project. The sample neuron shows that the tools work from the source to
a bitstream; your own top module takes its place later.

The examples build on one another; run them in order. They need `nir` and `torch`, and no FPGA tools.

## 1. A network

```python
import nir
import numpy as np

graph = nir.NIRGraph(
    nodes={
        "input": nir.Input(input_type={"input": np.array([3])}),
        "weights": nir.Affine(weight=np.array([[0.8, 0.4, 0.2], [0.3, 0.9, 1.0]]), bias=np.zeros(2)),
        "neurons": nir.LIF(tau=np.full(2, 20.0), r=np.ones(2), v_leak=np.zeros(2), v_threshold=np.full(2, 0.7)),
        "output": nir.Output(output_type={"output": np.array([2])}),
    },
    edges=[("input", "weights"), ("weights", "neurons"), ("neurons", "output")],
)
nir.write("model.nir", graph)
```

[Tutorial 30](30_nir_bridge.md) explains the format and how other programs write it.

## 2. The network as Verilog

In the shell:

```bash
sc-neurocore compile-nir model.nir --target artix7 --dt 1.0 -o network/
```

The same from Python:

```python
import subprocess
import sys
from pathlib import Path


def command(*arguments):
    """Run sc-neurocore and return the lines that it prints."""
    ended = subprocess.run(
        [sys.executable, "-m", "sc_neurocore.cli", *arguments], capture_output=True, text=True, check=True,
    )
    return ended.stdout.splitlines()


command("compile-nir", "model.nir", "--target", "artix7", "--dt", "1.0", "-o", "network")
print([path.name for path in sorted(Path("network").glob("sc_*.v"))])
```

```text
['sc_equation_neuron.v', 'sc_nir_lif.v', 'sc_nir_weight_rom.v']
```

These are the top module, the neuron and the weights. The folder also has the generators of the bitstreams and two
files that describe them. Compare the circuit with the Python network in a simulation before you go on, as [Tutorial
09](09_hardware_cosimulation.md) does for one neuron.

## 3. A project

```bash
sc-neurocore deploy model.nir --target artix7 -o project/
```

```python
command("deploy", "model.nir", "--target", "artix7", "-o", "project")
print(sorted(path.name for path in Path("project").iterdir()))
```

```text
['README.md', 'hdl', 'power_thermal_model.json', 'project.tcl', 'sc_deploy_lif.sv']
```

| File | What it is |
|------|------------|
| `sc_deploy_lif.sv` | the sample neuron, with 8 bits before and 8 after the point |
| `project.tcl` or `Makefile` | the build file for the tools of the target |
| `hdl/` | modules of the library for a design of your own: encoders, synapses, neurons, layers |
| `power_thermal_model.json` | an estimate of power and temperature, made without any tool of the vendor |

`deploy` reads a NIR file to see whether it is valid. Nothing of it enters the project, and the estimate is made for
one neuron with one input.

The time step is the one that the file states. For a file that states none, `--dt` gives it, and it is one time unit
without that option. A value that contradicts the file is refused.

| Target | Device | Build |
|--------|--------|-------|
| `ice40` | Lattice iCE40 HX8K | `make synth`, `make bitstream` with Yosys, nextpnr and IceStorm |
| `ecp5` | Lattice ECP5-85K | the same with Yosys, nextpnr and Trellis |
| `artix7` | AMD Artix-7 100T | `vivado -mode batch -source project.tcl` |
| `zynq` | AMD Zynq 7020 | the same |

When Yosys is installed, `deploy` builds a project for `ice40` or `ecp5` at once and says which step failed, if any. A
bitstream made in this way has no pins assigned. Before it goes to a board, add a file with the pins of that board.

Both build files read the sample neuron alone. For a design of your own, name its top module, its files and the
modules of `hdl/` that it uses: in `project.tcl` with `set_property top` and `add_files`, in the `Makefile` with `TOP`
and `VERILOG_FILES`.

## 4. A PyTorch network

`deploy` also takes the `state_dict` of a chain of dense layers with ReLU between them. It converts the network into
one with spikes and stores it. Samples of the input, with values between 0 and 1, let it choose the thresholds and
measure what the numbers of the target do to the result:

```python
import hashlib
import json
import torch

torch.manual_seed(0)
model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 2))  # train it here
torch.save(model.state_dict(), "weights.pt")
np.save("samples.npy", np.random.default_rng(0).random((64, 4)))

digest = hashlib.sha256(Path("weights.pt").read_bytes()).hexdigest()
command(
    "deploy", "weights.pt", "--checkpoint-sha256", digest, "--calibration", "samples.npy",
    "--T", "256", "--target", "artix7", "-o", "converted",
)
report = json.loads(Path("converted/target_report.json").read_text())
print("fits:", report["compatible"], "with", report["profile"]["q_format"], "numbers and T =", report["timesteps"])
print("samples with the same answer:", report["agreement"])
print("largest change of an output below 0.05:", report["output_max_abs_difference"] < 0.05)
```

```text
fits: True with Q8.9 numbers and T = 256
samples with the same answer: 1.0
largest change of an output below 0.05: True
```

The checksum is required, because a file in the format of PyTorch can contain a program. Pass the checksum that the
maker of the file has given you, and not one that you computed from a file of unknown origin.
Save the `state_dict` and not the whole model: `deploy` refuses a whole model, because reading it would run its code.

- `T` is the number of steps in which the converted network counts its spikes. More steps are more precise and slower.
- Convolutions, normalisation and any other parameters are refused and not left out in silence.
- `sc_neurocore.conversion.converted_io.load_converted_network` reads `converted_network.npz` again and refuses a
  damaged file.

[Tutorial 38](38_ann_to_snn_conversion.md) explains the conversion.

## Further reading

- [Command line](../api/cli.md) lists the options of both commands.
- The [compilation guide](../guides/nir_fpga_compilation.md) says which graphs become Verilog.
- The [toolchain guide](../hardware/FPGA_TOOLCHAIN_GUIDE.md) and the [hardware guide](../hardware/HARDWARE_GUIDE.md)
  go on from here.
