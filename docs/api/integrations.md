# Framework Integrations

**Module:** `sc_neurocore.integrations`
**Source:** `src/sc_neurocore/integrations/`

The package holds one bridge, to Intel's Lava framework for Loihi 2 (or Lava's
CPU simulation). Intel has archived `lava-nc`; it supports Python below 3.11 and
this package needs a newer one, so the two Lava classes are not available in a
supported environment (§2). The converter and the weight and threshold encoders
work without Lava.

---

## 1. Public surface

`sc_neurocore.integrations.__init__` re-exports the 5 always-importable
symbols from `lava_bridge.py` plus, conditionally, the 2 Lava-only
classes:

```python
# Always works (lava-nc not required)
from sc_neurocore.integrations import (
    HAS_LAVA,
    LoihiNetworkConfig,
    SCtoLavaConverter,
    export_weights_loihi,
    loihi_threshold_from_sc,
)

# Only when HAS_LAVA is True
if HAS_LAVA:
    from sc_neurocore.integrations import SCDenseProcess, PySCDenseModel
```

The submodule path
`from sc_neurocore.integrations.lava_bridge import ...` continues
to work.

The module-level `HAS_LAVA: bool` flag in `lava_bridge.py` is `True`
when the `lava-nc` library is importable. When `HAS_LAVA is False`,
the `SCDenseProcess` and `PySCDenseModel` classes (§5) are not
defined, but everything else still imports cleanly.

| Symbol | Defined in | Available without lava-nc? |
|--------|-----------|----------------------------|
| `HAS_LAVA` | `lava_bridge.py` | yes (always set) |
| `LoihiNetworkConfig` | `lava_bridge.py` (dataclass) | yes |
| `SCtoLavaConverter` | `lava_bridge.py` | yes |
| `export_weights_loihi` | `lava_bridge.py` | yes |
| `loihi_threshold_from_sc` | `lava_bridge.py` | yes |
| `SCDenseProcess` | `lava_bridge.py` (in `if HAS_LAVA` block) | **no — undefined when `lava-nc` absent** |
| `PySCDenseModel` | `lava_bridge.py` (in `if HAS_LAVA` block) | **no — undefined when `lava-nc` absent** |

Importing a name from the conditional block when `lava-nc` is missing
raises `ImportError`: the `if HAS_LAVA` guard omits the class definitions.

---

## 2. `lava-nc` dependency

`lava_bridge.py` performs a multi-import inside `try/except
ImportError`. The block depends on the following lava modules:

```python
from lava.magma.core.process.process import AbstractProcess
from lava.magma.core.process.ports.ports import InPort, OutPort
from lava.magma.core.process.variable import Var
from lava.magma.core.model.py.model import PyLoihiProcessModel
from lava.magma.core.model.py.type import LavaPyType
from lava.magma.core.model.py.ports import PyInPort, PyOutPort
from lava.magma.core.resources import CPU
from lava.magma.core.decorator import implements, requires
from lava.magma.core.sync.protocols.loihi_protocol import LoihiProtocol
```

If any one of these fails, `HAS_LAVA` is set to `False` and all 9
names go out of scope.

`lava-nc` officially supports only Python 3.10, below this package's floor, so
`pip` finds no version of it for a supported interpreter and the three tests that
need Lava skip. A target description of Loihi 2 that does not depend on Lava is in
`nir_bridge/silicon_mapping.py`.

---

## 3. Weight + threshold quantisation

The two helper functions handle the SC ↔ Loihi numeric mapping.

### 3.1 `export_weights_loihi(weights, weight_bits=8, weight_exp=0)`

```python
max_val =  (1 << (weight_bits - 1)) - 1     # 127 for 8-bit
min_val = -(1 << (weight_bits - 1))         # -128
scaled = (weights * 2.0 - 1.0) * max_val    # [0, 1] → [-127, 127]
quantised = np.clip(np.round(scaled), min_val, max_val).astype(int32)
return quantised * (2 ** weight_exp)
```

SC weights live in `[0, 1]` (probability scale); Loihi expects signed
integers with configurable bit width. The mapping is **`weight - 0.5`
shifted to ±max**:

- `w = 0.0` → `-127`
- `w = 0.5` → `0`
- `w = 1.0` → `+127`

`weight_exp > 0` shifts the result left by `weight_exp` bits, giving
the caller a pre-scaled magnitude for Loihi's `wgtExp` field
(Loihi uses `effective_weight = stored_weight * 2**wgtExp`). The
default `weight_exp = 0` returns the raw quantised value.

The mapping treats `0.5` as the SC zero-point. This matches Loihi's
balanced bipolar encoding but differs from many SC frameworks where
the zero-point is `0` (unsigned probabilities): there a weight of `0`
becomes `-127`. Convert such weights before the export.

### 3.2 `loihi_threshold_from_sc(sc_threshold, weight_bits=8)`

```python
max_val = (1 << (weight_bits - 1)) - 1
return int(np.round(sc_threshold * max_val))
```

Threshold scales linearly: `sc_threshold = 1.0` → `127`. Used by
`SCtoLavaConverter.convert_dense_layer` to set the per-output
`thresholds` array (defaults to `1.0 → 127` for every output).

---

## 4. `LoihiNetworkConfig` and `SCtoLavaConverter`

```python
@dataclass
class LoihiNetworkConfig:
    n_inputs: int
    n_outputs: int
    weights: np.ndarray
    thresholds: np.ndarray
    weight_bits: int = 8
    weight_exp: int = 0
    decay: int = 128
```

A POD struct that captures everything `PySCDenseModel.run_spk` needs
to instantiate a Loihi-style integrate-and-fire layer. `decay = 128`
is the default linear decay factor used in the integer membrane
update (§5).

### 4.1 `SCtoLavaConverter`

```python
class SCtoLavaConverter:
    def __init__(self, weight_bits: int = 8): ...

    def convert_dense_layer(self, sc_layer) -> LoihiNetworkConfig: ...
    def convert_training_model(self, spiking_net) -> list[LoihiNetworkConfig]: ...
```

`convert_dense_layer(sc_layer)` reads `sc_layer.weights` (a 2-D array
of shape `(n_out, n_in)`), calls `export_weights_loihi`, and builds
a single `LoihiNetworkConfig` with thresholds set uniformly to the
quantised value of `1.0`.

`convert_training_model(spiking_net)` walks the result of
`spiking_net.to_sc_weights()` (assumed to return an iterable of
`(n_out, n_in)` weight tensors, possibly PyTorch — handled by
`hasattr(w, "numpy")`) and produces one `LoihiNetworkConfig` per
layer. There is no explicit handling of layer-specific thresholds,
biases, or sparse connectivity — every layer gets the same threshold
default.

Both methods accept any object with the attribute they read: `weights`, or
`to_sc_weights()` returning 2-D weight tensors. A missing attribute raises
`AttributeError`.

---

## 5. `SCDenseProcess` and `PySCDenseModel` (Lava only)

When `HAS_LAVA is True`, two Lava classes are defined.

### 5.1 `SCDenseProcess(AbstractProcess)`

A Lava `Process` with:

- `s_in: InPort(shape=(n_inputs,))` — incoming spike vector
- `s_out: OutPort(shape=(n_outputs,))` — outgoing spike vector
- `weights: Var(shape=(n_out, n_in))` — quantised weight matrix
- `v: Var(shape=(n_outputs,))` — membrane state, initialised to zeros
- `threshold: Var(shape=(n_outputs,))` — per-output spike threshold
- `decay: Var(shape=(1,))` — single decay factor

### 5.2 `PySCDenseModel(PyLoihiProcessModel)`

The Python-side model implementation that runs in Lava's Loihi
simulator. The hot path is `run_spk`:

```python
def run_spk(self) -> None:
    spikes_in = self.s_in.recv()
    current = self.weights @ spikes_in
    self.v[:] = (self.v * self.decay[0]) // 256 + current
    spikes_out = (self.v >= self.threshold).astype(int)
    self.v[spikes_out == 1] = 0
    self.s_out.send(spikes_out)
```

This is **integer current-based LIF**:

- `(v * decay) // 256` — linear decay scaled by the integer `decay`
  field (default 128 → keeps half the membrane each step)
- `+ current` — synaptic input from `weights @ spikes_in`
- threshold-and-reset — binary spike emission, hard reset to zero

The `// 256` divisor implies Loihi-style 16-bit fixed-point decay
scaling (decay value `d` in `[0, 255]` scales by `d / 256`). This
matches Loihi 1's CUBA integer model qualitatively but is **not a
verified Loihi 2 parity model** — Loihi 2 has additional features
(threshold adaptation, conductance-based COBA mode, programmable
neuron logic) that this bridge does not cover.

The `@implements(proc=SCDenseProcess, protocol=LoihiProtocol)` and
`@requires(CPU)` decorators bind the model to the Lava simulator on
CPU. The bridge does not currently expose a hardware-deployment
helper for actual Loihi silicon.

---

## 6. Performance — not measured

There are no measured numbers: `lava-nc` cannot be installed beside this package.
The encoders and the converter are single NumPy operations over the weight matrix.

---

## 7. Pipeline wiring

| Surface | How it's wired | Verifier |
|---------|---------------|----------|
| `from sc_neurocore.integrations import …` | re-exports in `__init__.py`; the Lava classes only when `HAS_LAVA` | `tests/test_lava_integration.py::test_integrations_init_reexports_helpers`, `test_integrations_init_lava_classes_only_when_has_lava` |
| `SCtoLavaConverter.convert_dense_layer` → `export_weights_loihi` → `LoihiNetworkConfig` | direct call inside the converter | `tests/test_new_neurons_lava_bridge.py` |
| `loihi_threshold_from_sc` | called from both conversions | `tests/test_new_neurons_lava_bridge.py` |
| `PySCDenseModel.run_spk` | bound by `@implements(proc=SCDenseProcess)` | none |

---

## 8. Known limits

### 8.1 `PySCDenseModel` is not verified against Loihi

The integer LIF in §5.2 follows Loihi 1's CUBA model qualitatively. No test
compares it with Loihi silicon or with Lava's Loihi 2 simulator, and no test runs
`SCDenseProcess` or `PySCDenseModel` at all.

## 9. Tests

```bash
PYTHONPATH=src python3 -m pytest tests/test_lava_integration.py tests/test_new_neurons_lava_bridge.py -v
```

- `test_new_neurons_lava_bridge.py` — the weight mapping `[0, 1] → [-127, 127]`,
  the threshold mapping and the sizes in the converter's configuration
- `test_lava_integration.py` — the re-exports with and without `lava-nc`

Three further tests need `lava-nc` and skip without it: the import, a run of
Lava's own `Dense` and `LIF` processes, and a comparison of whether both sides
fire. None of them runs the classes of this bridge.

Not covered: `weight_exp`, `convert_training_model` and layers with
thresholds of their own.

---

## 10. References

- Davies M. *et al.* "Loihi: A Neuromorphic Manycore Processor with
  On-Chip Learning." *IEEE Micro* 38(1):82-99 (2018). The Loihi 1
  architecture this bridge mostly targets.
- Orchard G. *et al.* "Efficient Neuromorphic Signal Processing with
  Loihi 2." *2021 IEEE Workshop on Signal Processing Systems
  (SiPS)*. Loihi 2 architecture overview.
- Lava framework — [github.com/lava-nc/lava](https://github.com/lava-nc/lava) — Intel's archived open-source Python framework for neuromorphic computing.

Internal:

- Stochastic LIF neuron: [`api/neurons.md`](neurons.md)
- Compiler Q-format reference (Loihi uses 8-bit, sc-neurocore
  uses Q8.8 for FPGA): [`api/cli.md`](cli.md)

---

## 11. Auto-rendered API

::: sc_neurocore.integrations.lava_bridge
    options:
      show_root_heading: true
      show_source: true
      members:
        - HAS_LAVA
        - LoihiNetworkConfig
        - SCtoLavaConverter
        - export_weights_loihi
        - loihi_threshold_from_sc
