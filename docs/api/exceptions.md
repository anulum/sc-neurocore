# Exception Hierarchy

**Module:** `sc_neurocore.exceptions`
**Source:** `src/sc_neurocore/exceptions.py`

Thirteen exception classes with `SCNeuroError` as their root. The package raises four of
them; the others are reserved names (§4).

---

## 1. Hierarchy at a glance

```text
Exception
├── SCNeuroError                        # base — catch-all for sc-neurocore
│   ├── SCEncodingError(ValueError)     # probability / bitstream out of range
│   │   └── BitstreamOverflowError      # bitstream length exceeds max width
│   ├── SCConfigError(ValueError)       # invalid layer config
│   ├── SCWeightError(ValueError)       # weight value or shape mismatch
│   ├── SCCompilerError(ValueError)
│   │   └── IRCompilationError          # IR graph failed verification
│   ├── SCDependencyError(RuntimeError) # optional dep not installed
│   ├── SCHardwareError(RuntimeError)
│   │   └── HardwareSimMismatchError    # Python golden vs Verilog RTL
│   ├── SeedCollisionError              # two encoders shared an LFSR seed
│   ├── BitwidthMismatchError           # incompatible fixed-point widths
│   └── CoverageGateError               # test coverage below threshold
```

Every public exception inherits from `SCNeuroError`, so callers can
catch broad or narrow:

```python
from sc_neurocore.exceptions import SCEncodingError, SCNeuroError
from sc_neurocore.utils.bitstreams import generate_bernoulli_bitstream

try:
    generate_bernoulli_bitstream(p=1.5, length=64)
except SCEncodingError as error:
    print("narrow:", error)      # probability and bitstream issues
except SCNeuroError as error:
    print("broad:", error)       # anything else from sc-neurocore
```

The four domain exceptions (`SCEncodingError`, `SCConfigError`,
`SCWeightError`, `SCCompilerError`) **also** subclass the standard
`ValueError`, and the two runtime exceptions (`SCDependencyError`,
`SCHardwareError`) subclass `RuntimeError`. This double-inheritance
keeps the library compatible with code that catches stdlib
exceptions:

```python
try:
    generate_bernoulli_bitstream(p=1.5, length=64)
except ValueError as error:      # also catches SCEncodingError
    print(type(error).__name__)
```

```text
SCEncodingError
```

---

## 2. Public surface

All thirteen are importable from `sc_neurocore.exceptions`:

| Class | Parents | Purpose | Raised by the package |
|-------|---------|---------|:---------------------:|
| `SCNeuroError` | `Exception` | common root for `except` | only through subclasses |
| `SCEncodingError` | `SCNeuroError, ValueError` | probability or bitstream outside its range | yes |
| `SCConfigError` | `SCNeuroError, ValueError` | invalid layer configuration | no |
| `SCWeightError` | `SCNeuroError, ValueError` | weight value or shape mismatch | no |
| `SCCompilerError` | `SCNeuroError, ValueError` | compiler configuration, target or tool output | yes |
| `SCDependencyError` | `SCNeuroError, RuntimeError` | optional dependency not installed | yes |
| `SCHardwareError` | `SCNeuroError, RuntimeError` | FPGA driver or hardware export | yes |
| `BitstreamOverflowError` | `SCEncodingError` | length exceeds the maximum width | no |
| `SeedCollisionError` | `SCNeuroError` | two encoders share an LFSR seed | no |
| `BitwidthMismatchError` | `SCNeuroError` | operand widths do not fit | no |
| `CoverageGateError` | `SCNeuroError` | test coverage below a threshold | no |
| `HardwareSimMismatchError` | `SCHardwareError` | Python model and Verilog RTL differ | no |
| `IRCompilationError` | `SCCompilerError` | IR verification or code generation failed | no |

---

## 3. Where each exception fires

### 3.1 `SCEncodingError`

| Module | Trigger |
|--------|---------|
| `utils/bitstreams.py` | a probability outside `[0, 1]`, a bipolar value outside `[-1, 1]`, an empty or non-finite bitstream, a negative length, `x_min ≥ x_max`, an unknown encoder mode, a bit other than 0 or 1 |
| `accel/jax_backend.py` | a bitstream that is not a non-empty binary `uint8` array, or not 1-D or 2-D |

### 3.2 `SCDependencyError`

| Module | Missing package |
|--------|-----------------|
| `accel/jax_backend.py`, `layers/jax_dense_layer.py` | JAX, or an installed JAX that cannot be loaded |
| `quantum/hardware_bridge.py` | Qiskit or PennyLane |
| `learning/callbacks.py` | PyTorch for TensorBoard, `wandb` for W&B |
| `core/mdl_parser.py` | PyYAML |
| `export/onnx_exporter.py`, `license.py`, `neurons/_units.py` | the package that the message names |

### 3.3 `SCCompilerError`

- `compiler/pipeline.py` — an unknown target, an invalid output name, a path that leaves the
  work directory or collides with an output, an invalid `timeout`, and an external tool whose
  output is missing, empty or a link
- `compiler/mlir_emitter.py` — `circt-opt` is missing or fails

### 3.4 `SCHardwareError`

- `drivers/sc_neurocore_driver.py` — a loaded bitstream lacks the IP block
  `scpn_layer_1_0`. The driver passes it on as `RealityHardwareError`
  ([`api/drivers.md`](drivers.md))
- `network/export.py` — the Verilog export cannot represent the network: no population, a
  population without neurons, a model outside the LIF family, or an invalid number format

### 3.5 `NotImplementedError` — unsupported configuration

`NotImplementedError` raised from a public entry point means that the operation exists, but this release does
not support the configuration it was asked for. The message names the unsupported option and, where one exists,
the supported alternative, for example "use `backend='python'`" or "use `pipeline_stages=0`". Abstract base
methods, such as those of `BaseNeuron`, raise it only when a subclass does not implement them.

Areas that refuse unsupported configurations this way:

- `Network` backends: options that the Rust or MPI backend does not implement;
- `Network.to_torch()`: models, projections and neuron settings the Torch bridge cannot represent;
- array-based BPTT learners: network topologies other than a direct input-to-output projection;
- the NIR bridge: node types it does not yet map;
- the equation-to-Verilog and native-equation compilers: unsigned state, stochastic rounding without an LFSR,
  and combinations of substeps, resets and multiply pipelining;
- the hardware driver: DMA transfer without a PYNQ overlay.

A function whose whole body is "not implemented" is not part of the public API.

One known exception: `sc_neurocore.optics` `CompilationResult.to_gdsii()` raises `NotImplementedError` when the
compiler produced an empty layout (`num_modulators == 0`). That is an input error rather than an unsupported
configuration; changing the exception type is an API change and is planned for the next major release.

---

## 4. Reserved classes

Nothing in the package raises these eight classes. They can be imported and caught, but an
`except` for one of them never matches an error of the package itself:

| Class | What happens instead |
|-------|----------------------|
| `SCConfigError` | constructors raise `ValueError` |
| `SCWeightError` | weight loaders raise `ValueError` or `KeyError` |
| `BitstreamOverflowError` | no width limit is checked |
| `SeedCollisionError` | two encoders with equal seeds are not detected |
| `BitwidthMismatchError` | the compiler raises `ValueError` for a format it does not support |
| `CoverageGateError` | the coverage gates are workflow steps |
| `HardwareSimMismatchError` | co-simulations return the mismatch or fail an assertion |
| `IRCompilationError` | the compiler raises `SCCompilerError` |

---

## 5. Tests

```bash
PYTHONPATH=src python3 -m pytest tests/test_exceptions.py -q
```

The tests check that every class derives from `SCNeuroError`, that the domain classes can be
caught as `ValueError` and the runtime classes as `RuntimeError`, and that each reserved class
can be raised and caught. The refusals of §3 are tested beside the code that raises them.

---

## 6. References

- PEP 3134 (Python 3 exception chaining) — [peps.python.org/pep-3134](https://peps.python.org/pep-3134/) — the basis for the exception hierarchy design.
- *Effective Python*, Item 87 (Slatkin, 2nd ed., 2019) — recommendation
  to define a single root exception per package.

Internal:

- Compiler: [`api/compiler.md`](compiler.md)
- Hardware driver: [`api/drivers.md`](drivers.md)

---

## 7. Auto-rendered API

::: sc_neurocore.exceptions
    options:
      show_root_heading: true
      show_source: true
      members:
        - SCNeuroError
        - SCEncodingError
        - SCConfigError
        - SCWeightError
        - SCCompilerError
        - SCDependencyError
        - SCHardwareError
        - BitstreamOverflowError
        - SeedCollisionError
        - BitwidthMismatchError
        - CoverageGateError
        - HardwareSimMismatchError
        - IRCompilationError
