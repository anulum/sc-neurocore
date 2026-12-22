# Platform Profiler

Estimates of latency, power and energy of an SNN in Python, in Rust and on FPGAs. Nothing is measured:
the CPU figures use a fixed time for each neuron and step, the FPGA figures come from the energy estimator.

```python
from sc_neurocore.profiler import compare
from sc_neurocore.profiler.platform_profiler import format_table

results = compare(layer_sizes=[(64, 32), (32, 10)], platforms=["python", "rust", "fpga_ice40"])
print(format_table(results))
```

See [Tutorial 43: Platform Profiler](../tutorials/43_platform_profiler.md).

::: sc_neurocore.profiler
    options:
      show_root_heading: true
