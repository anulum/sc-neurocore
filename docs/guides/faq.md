# Frequently Asked Questions

## Installation

### Why is the first import slow?

SC-NeuroCore lazy-loads neuron model modules on first access. The
initial import takes ~10s (down from 200s in v3.12). Subsequent imports
within the same process are instant (<1ms).

### Do I need the Rust engine?

No. The Rust engine (`sc-neurocore-engine`) is optional. All Python
functionality works without it. The committed Brunel balanced-network
benchmark artefact `benchmarks/results/rust_scaling_benchmark.json` records
39-202x wall-clock ratios against Brian2 for its 10K-100K Rust rows, but
those rows measure an unconnected fixed-point LIF layer rather than the
recurrent Brunel network, so they are not a dynamics-parity result. The
parity-validated NumPy lane in the same artefact is 2.4x faster than Brian2
at 1,000 neurons, 1.3x at 5,000, and slower than Brian2 at 10,000.

Use `sc-neurocore info` to see whether the current environment can import
`sc_neurocore_engine`. For source checkouts, build the local bridge with
`maturin develop --release`; the base `pip install sc-neurocore` path does not
require the engine.

### Do I need a GPU?

No. SC-NeuroCore runs on CPU by default. GPU acceleration is available
via CuPy (`pip install sc-neurocore[gpu]`) or PyTorch for surrogate
gradient training (`pip install sc-neurocore[training]`).

### Which Python versions are supported?

Python 3.14 and 3.15. CI runs the complete test suite on both.

On 3.15, two packages that some extras need have no wheel yet, so `pip` builds
them from source: see
[Python 3.15](install_profiles.md#python-315).

---

## Usage

### How do I define a custom neuron model?

Use `EquationNeuron` with ODE strings (Brian2-style):

```python
from sc_neurocore.neurons.equation_builder import from_equations

neuron = from_equations(
    "dv/dt = -(v - E_L)/tau_m + I/C",
    threshold="v > -50",
    reset="v = -65",
    params=dict(E_L=-65.0, tau_m=10.0, C=1.0),
    init=dict(v=-65.0),
)
```

See [Notebook 08](https://github.com/anulum/sc-neurocore/blob/main/notebooks/08_equation_to_verilog.ipynb).

### How do I compile a neuron to FPGA?

```python
from sc_neurocore.compiler.equation_compiler import compile_to_verilog

verilog = compile_to_verilog(neuron, module_name="my_lif")
```

The output is synthesisable Q8.8 signed fixed-point Verilog. Target
ice40, ECP5, Gowin, or Xilinx via `sc-neurocore deploy model.nir --target ice40`.

### What does 100% test coverage mean?

100% line coverage on the core package (`src/sc_neurocore/`), excluding
hardware-dependent modules (GPU, Lava, PYNQ), optional dependencies
(PyTorch, JAX, NIR), neuron model files (tested via model-agnostic
step/reset), and the Studio web UI. The omitted modules are listed in
`pyproject.toml [tool.coverage.run] omit`.

### What is the FIM feedback parameter?

`Network(fim_lambda=λ)` weakens the connections of neurons that are more active
than their population. After each step the strength of a neuron's outgoing
connections falls by `λ · (activity_i - μ) / N`, and grows when the neuron is
below the mean.

The default is 0, which switches it off, and we have no value to recommend. The
idea and the law λ_c ≈ 0.149·N come from coupled phase oscillators. In our
[experiment with leaky neurons](https://github.com/anulum/sc-neurocore/blob/main/experiments/RESULTS_fim_lambda_scaling_2026-03-29.md)
the law did not hold.

---

## Stochastic Computing

### Why use stochastic computing?

1. **Multiplication is one AND gate** (vs ~100 LUTs for fixed-point)
2. **Fault tolerance**: a stuck bit shifts probability by 1/L, not 50%
3. **Noise tolerance**: inherent to the representation
4. **Area efficiency**: thousands of neurons per FPGA

Trade-off: precision scales as O(1/√L) with bitstream length L. For 1%
error, L ≈ 2,500 (Bernoulli) or L ≈ 100 (Sobol quasi-random).

### Unipolar vs bipolar — when to use which?

- **Unipolar** [0,1]: AND gate = multiply. Use for weights ≥ 0.
- **Bipolar** [-1,1]: XNOR gate = multiply. Use for signed weights.

See [Notebook 14](https://github.com/anulum/sc-neurocore/blob/main/notebooks/14_sc_arithmetic_theory.ipynb).

---

## FPGA

### What FPGA boards are supported?

SC-NeuroCore generates Verilog RTL, not board-specific bitstreams.
Synthesis targets:

| Target | Toolchain | Tested |
|--------|-----------|--------|
| ice40 | Yosys + nextpnr | Yes (CI) |
| ECP5 | Yosys + nextpnr | Yes |
| Gowin | Yosys | Partial |
| Artix-7 | Vivado | Yes |
| Zynq | Vivado | Project TCL |

### How many neurons fit on an FPGA?

Rough estimates for a single LIF neuron at Q8.8:

| FPGA | LUTs available | LIF neurons (est.) |
|------|---------------|-------------------|
| iCE40 HX8K | 7,680 | ~150 |
| ECP5 85K | 84,000 | ~1,600 |
| Artix-7 100T | 63,400 | ~1,200 |
| Zynq 7020 | 53,200 | ~1,000 |

These are conservative estimates. Actual density depends on connectivity,
bitstream length, and whether DSP48 blocks are used for multiplies.

---

## Troubleshooting

### `ImportError: cannot import name 'sc_neurocore_engine'`

The Rust engine is not installed. Either:

- Build the local source bridge with `maturin develop --release` from the
  checkout.
- Install a matching release wheel when one is provided for your platform.
- Or use Python backend: `net.run(backend="python")`

### `SCEncodingError: Probability p must be in [0,1]`

Input to `BitstreamEncoder.encode()` or `generate_bernoulli_bitstream()`
is outside [0,1]. Check weight normalisation.

### Tests fail with `ModuleNotFoundError: torch`

PyTorch-dependent tests are skipped automatically when torch is not
installed. If you need training features: `pip install sc-neurocore[training]`

### `CuPy not available` warning

GPU acceleration requires CuPy: `pip install sc-neurocore[gpu]`.
The warning is informational; CPU computation continues normally.
