# Framework Integrations

**Module:** `sc_neurocore.integrations`
**Source:** `src/sc_neurocore/integrations/`

The package holds one bridge, to Intel's Lava framework for Loihi 2 (or Lava's
CPU simulation). Intel has archived `lava-nc`; it supports Python below 3.11 and
this package needs a newer one, so the two Lava classes are not available in a
supported environment (§2). The conversion of layers and trained networks and the
step of a converted layer work without Lava.

---

## 1. Public surface

`sc_neurocore.integrations` offers 6 names that are always importable and, with
Lava, 2 classes more:

```python
# Always works (lava-nc not required)
from sc_neurocore.integrations import (
    HAS_LAVA,
    LoihiNetworkConfig,
    SCtoLavaConverter,
    export_weights_loihi,
    loihi_layer_step,
    loihi_threshold_from_sc,
)

# Only when HAS_LAVA is True
if HAS_LAVA:
    from sc_neurocore.integrations import SCDenseProcess, PySCDenseModel
```

The earlier path `from sc_neurocore.integrations.lava_bridge import ...` gives
the same objects.

The module-level `HAS_LAVA: bool` flag in `lava_bridge.py` is `True`
when the `lava-nc` library is importable. When `HAS_LAVA is False`,
the `SCDenseProcess` and `PySCDenseModel` classes (§5) are not
defined, but everything else still imports cleanly.

| Symbol | Defined in | Available without lava-nc? |
|--------|-----------|----------------------------|
| `HAS_LAVA` | `lava_bridge.py` | yes (always set) |
| `LoihiNetworkConfig` | `loihi_layer.py` (dataclass) | yes |
| `loihi_layer_step` | `loihi_layer.py` | yes |
| `SCtoLavaConverter` | `loihi_conversion.py` | yes |
| `export_weights_loihi` | `loihi_conversion.py` | yes |
| `loihi_threshold_from_sc` | `loihi_conversion.py` | yes |
| `SCDenseProcess` | `lava_bridge.py` (in `if HAS_LAVA` block) | **no — undefined when `lava-nc` absent** |
| `PySCDenseModel` | `lava_bridge.py` (in `if HAS_LAVA` block) | **no — undefined when `lava-nc` absent** |

Importing a name from the conditional block when `lava-nc` is missing
raises `ImportError`: the `if HAS_LAVA` guard omits the class definitions.

---

## 2. `lava-nc` dependency

`lava_bridge.py` imports each of the following Lava modules in a block of its own
that accepts an `ImportError`:

```pyi
# sc_neurocore.integrations.lava_bridge, excerpt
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

`HAS_LAVA` is `True` only when all twelve names could be imported. If one of them is
missing, the two classes are not defined.

`lava-nc` officially supports only Python 3.10, below this package's floor, so
`pip` finds no version of it for a supported interpreter and the three tests that
need Lava skip. A target description of Loihi 2 that does not depend on Lava is in
`nir_bridge/silicon_mapping.py`.

---

## 3. Weight + threshold quantisation

### 3.1 `export_weights_loihi(weights, weight_bits=8, weight_exp=0, encoding="bipolar")`

The function converts the probabilities of weight bitstreams, in `[0, 1]`, to
signed integers. `encoding` says what a probability stands for:

| Probability | `"bipolar"`, weight `2p - 1` | `"unipolar"`, weight `p` |
|---|---:|---:|
| `0.0` | `-127` | `0` |
| `0.5` | `0` | `64` |
| `1.0` | `127` | `127` |

The bipolar encoding is the default. Take `"unipolar"` where zero means "always
off". Finite values outside `[0, 1]` are clipped. The result is multiplied by
`2 ** weight_exp`, the scale of Loihi's `wgtExp` field.

A weight that is not finite, a width outside 2 to 32 bits, and a `weight_exp`
that is negative or leaves the range of `int32` raise `ValueError`.

### 3.2 `loihi_threshold_from_sc(sc_threshold, weight_bits=8)`

The threshold scales linearly: `1.0` becomes the largest weight, `127` with 8
bits.

---

## 4. Converted layers

### 4.1 `LoihiNetworkConfig` and `loihi_layer_step`

```pyi
# sc_neurocore.integrations.loihi_layer
@dataclass
class LoihiNetworkConfig:
    n_inputs: int
    n_outputs: int
    weights: np.ndarray  # integers, shape (n_outputs, n_inputs)
    thresholds: np.ndarray  # integers, one for each neuron
    weight_bits: int = 8
    weight_exp: int = 0
    decay: int = 128  # share of the membrane left after a step, in 1/256
    bias: np.ndarray | None = None  # integer current of each neuron in every step
    reset: LoihiReset = "zero"  # after a spike: "zero", or "subtract" the threshold
```

`loihi_layer_step(config, membrane, spikes)` advances such a layer by one step and
returns the new membranes and the spikes. The membrane decays to
`floor(membrane * decay / 256)`, receives the weights of the inputs that spiked
and the bias, and spikes when it has reached the threshold.

### 4.2 `SCtoLavaConverter`

`convert_dense_layer(layer)` returns one `LoihiNetworkConfig`,
`convert_training_model(network)` one for each layer.

| Object | Weights | Threshold, leak, reset |
|---|---|---|
| `SpikingNet` | trained weights and bias of each layer | those of the trained cells: `threshold`, `beta`, subtraction of the threshold |
| `SCDenseLayer` | mean current that the bitstreams of a layer carry for an input spike, with the constant part as bias | those of its neurons; the membrane returns to rest |
| `VectorizedSCLayer` | its weights and bias; 1.0 becomes the largest integer | the layer has no neurons: threshold 1.0, half of the membrane is left after a step, return to zero |

Every layer of a network is scaled on its own. Threshold and bias are scaled with
the weights, and the leak is rounded to 1/256. The input of a `SpikingNet` must
consist of spikes, zero or one; its summed membrane is not converted.

```python
import numpy as np
from sc_neurocore.integrations import SCtoLavaConverter, loihi_layer_step
from sc_neurocore.training import SpikingNet

network = SpikingNet(n_input=8, n_hidden=16, n_output=4)
layers = SCtoLavaConverter(weight_bits=8).convert_training_model(network)
membranes = [np.zeros(layer.n_outputs, dtype=np.int64) for layer in layers]
spikes = np.ones(8, dtype=np.int64)
for index, layer in enumerate(layers):
    membranes[index], spikes = loihi_layer_step(layer, membranes[index], spikes)
print(spikes.shape)
```

These are refused:

- `ConvSpikingNet` and other objects that are no dense layer (`TypeError`)
- an `SCDenseLayer` whose neurons have noise, which is its default
  (`noise_std=0.02`), or whose `v_reset` differs from `v_rest`: the integer
  neuron has neither (`ValueError`)
- a threshold that rounds to zero beside the weights; a larger `weight_bits`
  helps (`ValueError`)
- a weight or a bias that is not finite, a weight of a `VectorizedSCLayer` outside
  `[-1, 1]`, and a threshold or a bias that needs more than 64 bits beside the
  weights (`ValueError`)

*Correction, 28 December 2026.* Up to version 4.3.0 `convert_training_model`
failed for every network and `convert_dense_layer` for every `SCDenseLayer`. The
weights of a `VectorizedSCLayer` were read as bipolar probabilities, so that every
weight below 0.5 became negative: 0.29 became -53. Threshold, leak, bias and
reset of a layer were ignored.

---

## 5. `SCDenseProcess` and `PySCDenseModel` (Lava only)

When `HAS_LAVA is True`, two Lava classes are defined. They use the weights, the
thresholds and the leak of a `LoihiNetworkConfig`. A bias and the subtractive
reset, which a converted `SpikingNet` has, are not part of them.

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

```pyi
# sc_neurocore.integrations.lava_bridge, excerpt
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

There are no measured numbers. The encoders and the converter are single NumPy
operations over the weight matrix.

---

## 7. Pipeline wiring

| Surface | How it's wired | Verifier |
|---------|---------------|----------|
| `from sc_neurocore.integrations import …` | re-exports in `__init__.py`; the Lava classes only when `HAS_LAVA` | `tests/test_lava_integration.py::test_integrations_init_reexports_helpers`, `test_integrations_init_lava_classes_only_when_has_lava` |
| `SCtoLavaConverter` → `LoihiNetworkConfig` → `loihi_layer_step` | direct calls; the names are also importable from `lava_bridge.py` | `tests/test_loihi_conversion.py` |
| `export_weights_loihi`, `loihi_threshold_from_sc` | public functions for weights and thresholds of your own | `tests/test_loihi_conversion.py` |
| `PySCDenseModel.run_spk` | bound by `@implements(proc=SCDenseProcess)` | none |

---

## 8. Known limits

### 8.1 `PySCDenseModel` is not verified against Loihi

The integer LIF in §5.2 follows Loihi 1's CUBA model qualitatively. No test
compares it with Loihi silicon or with Lava's Loihi 2 simulator, and no test runs
`SCDenseProcess` or `PySCDenseModel` at all. `loihi_layer_step` is compared with exact
integers and with the layers and networks it was converted from, not with a chip.

## 9. Tests

```bash
PYTHONPATH=src python3 -m pytest tests/test_lava_integration.py tests/test_loihi_conversion.py -v
```

- `test_loihi_conversion.py` — both encodings, the refusals, the integer step
  against exact integers, and the spikes of converted layers and networks against
  those of their sources, step by step
- `test_lava_integration.py` — the re-exports with and without `lava-nc`

Three further tests need `lava-nc` and skip without it: the import, a run of
Lava's own `Dense` and `LIF` processes, and a comparison of whether both sides
fire. None of them runs the classes of this bridge.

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

::: sc_neurocore.integrations.loihi_conversion
    options:
      show_root_heading: true
      show_source: true

::: sc_neurocore.integrations.loihi_layer
    options:
      show_root_heading: true
      show_source: true

::: sc_neurocore.integrations.lava_bridge
    options:
      show_root_heading: true
      show_source: true
      members:
        - HAS_LAVA
