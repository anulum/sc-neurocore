# Advanced Usage Patterns

For readers who know the basic layers and networks. Every example on this page runs as it stands.

---

## 1. A layer on the GPU

`VectorizedSCLayer` runs on the graphics processor when CuPy is installed and on the CPU otherwise.
`use_gpu=False` keeps it on the CPU.

```python
import numpy as np
from sc_neurocore.layers.vectorized_layer import HAS_CUPY, VectorizedSCLayer

layer = VectorizedSCLayer(n_inputs=64, n_neurons=128, length=1024)
rates = layer.forward(np.full(64, 0.5))
print(rates.shape, "GPU" if HAS_CUPY else "CPU")
```

For sparse weights pass `sparse=True`; it needs SciPy.

---

## 2. The PYNQ-Z2 driver

`SC_NeuroCore_Driver` cannot run a network on a board yet. `mode="HARDWARE"` loads a bitstream and
then `run_step` raises `NotImplementedError`, because the data transfer is not written. In
`mode="EMULATION"` `run_step` returns 16 pseudo-random numbers, so that you can write the code
around it. The package `sc_neurocore.drivers` is in the source checkout, not in the default wheel.

```python
from sc_neurocore.drivers.sc_neurocore_driver import SC_NeuroCore_Driver

driver = SC_NeuroCore_Driver(mode="EMULATION")
driver.write_layer_params(1, {"gain": 0.5})
print(driver.run_step([0.5, 0.8, 0.1]))
```

To compare a circuit with the Python model use [co-simulation](cosimulation_guide.md).

---

## 3. Your own learning rule

A learning rule is a synapse that changes its weight. Take an existing one as the base, for example
the reward-modulated rule: it collects coincidences in a trace and changes the weight only when a
reward arrives.

```python
from sc_neurocore.synapses.r_stdp import RewardModulatedSTDPSynapse


class CappedRewardSynapse(RewardModulatedSTDPSynapse):
    """Limit the reward that one step can apply."""

    def apply_reward(self, reward: float) -> None:
        """Apply at most a reward of one in either direction."""
        super().apply_reward(max(-1.0, min(1.0, reward)))


synapse = CappedRewardSynapse(w_min=0.0, w_max=1.0, w=0.5, length=64)
for _ in range(20):
    synapse.process_step(pre_bit=1, post_bit=1)
synapse.apply_reward(5.0)
print(synapse.w)
```

---

## 4. Speed

1. Give a whole layer to one `VectorizedSCLayer` instead of looping over neurons in Python.
2. Use `backend="auto"` in `Network.run`. It takes the Rust engine when the engine can run the
   network exactly and Python otherwise.
3. Short bitstreams are faster and less exact. The standard error of a value p in a stream of L bits
   is √(p(1−p)/L): 0.031 at p = 0.5 and L = 256.
