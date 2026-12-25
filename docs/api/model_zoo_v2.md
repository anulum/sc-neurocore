# Model Zoo

A neuron plugin holds one model: its parameters, a step of its dynamics, its threshold and
its reset. LIF, Izhikevich, AdEx and Hodgkin-Huxley are built in. `simulate()` runs a plugin
in Python, `VerilogGenerator` compiles its equations into a circuit, and `DocGenerator`
writes its page.

## Quick Start

```python
import numpy as np

from sc_neurocore.model_zoo.model_zoo import LIFPlugin, VerilogGenerator

plugin = LIFPlugin()
voltages, spikes = plugin.simulate(np.full(300, 2e-9), dt=1e-3)
verilog = VerilogGenerator(bit_width=16, frac_bits=8).generate(plugin)
```

The simulation takes amperes and returns volts, with the index of every step that fires. One
clock of the circuit computes one step of 1 ms. Its input `I_t` takes nanoamperes and its
output `V_out` gives millivolts, both in Q8.8; the head of the file states the units.

## Circuit of your own plugin

`VerilogGenerator` compiles what `equations()` of the plugin returns. Without this method a
plugin has a simulation but no circuit. State the equations in units whose values fit a
fixed-point word; time runs in milliseconds:

```python
from sc_neurocore.model_zoo.neuron_equations import NeuronEquations

equations = NeuronEquations(
    derivatives={"V": "(E - V + R * I) / tau"},
    threshold="V >= 20",
    reset={"V": "E"},
    parameters={"E": 0.0, "R": 10.0, "tau": 10.0},
    initial={"V": 0.0},
    integer_bits=8,
    dt=1e-3,
    units={"I": "nA", "V": "mV"},
    scales={"I": 1e9, "V": 1e3},
)
neuron = equations.neuron()
fired = [step for step in range(100) if neuron.step(3.0)]
```

`scales` says how these units follow from those of the plugin. A format with fewer than
`integer_bits` is refused, and so is a time step above `largest_dt`, at which the equations
would leave the simulation.

::: sc_neurocore.model_zoo.model_zoo

::: sc_neurocore.model_zoo.neuron_equations
