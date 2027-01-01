<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Tutorial 25: SC→Quantum Bridge

A stochastic bitstream whose bits are 1 with probability $p$ corresponds to the qubit
$|\psi\rangle = \sqrt{1-p}\,|0\rangle + \sqrt{p}\,|1\rangle$, which is measured as 1 with
probability $p$. SC-NeuroCore compiles the product of two such probabilities to a circuit of two
qubits and simulates it on the host. Nothing here runs on quantum hardware.

A bitstream of finite length only estimates a probability. The simulated state holds it exactly,
so the simulation returns the product without sampling noise; a real device would have to sample
its measurements as well.

## 1. Encode a probability

```python
from sc_neurocore.quantum import prob_to_ry_angle, sc_prob_to_statevector, statevector_to_prob

state = sc_prob_to_statevector(0.7)
print(f"amplitudes: {state.real.round(4)}")
print(f"P(1) = {statevector_to_prob(state):.4f}")
print(f"angle: {prob_to_ry_angle(0.7):.4f} rad")
```

```text
amplitudes: [0.5477 0.8367]
P(1) = 0.7000
angle: 1.9823 rad
```

The angle is $2\arcsin\sqrt{p}$: a rotation by it about the y axis turns $|0\rangle$ into the
encoded state.

## 2. Compile a multiplication

The AND of two independent bitstreams multiplies their probabilities. The circuit rotates the
first qubit by the angle of $p_a$ and lets it control the rotation of the second qubit by the
angle of $p_b$. The second qubit is then 1 with probability $p_a p_b$:

```python
from sc_neurocore.quantum import compile_sc_multiply

circuit = compile_sc_multiply(0.6, 0.7)
print(circuit.summary())
print(f"P(output = 1) = {circuit.output_probability():.4f}")
```

```text
SCQuantumCircuit: 2 qubits, 2 gates
  Ry(p_a) on qubit(s) [0]
  controlled Ry(p_b) on qubit(s) [0, 1]
  output: qubit 1
P(output = 1) = 0.4200
```

## 3. Compile a layer

`compile_sc_layer` builds and simulates one such circuit for every weight and its input. The mean
over the inputs is taken outside the circuits:

```python
import numpy as np
from sc_neurocore.quantum import compile_sc_layer

weights = np.array([[0.5, 0.3, 0.7], [0.8, 0.2, 0.4]])
inputs = np.array([0.6, 0.4, 0.8])
for neuron in compile_sc_layer(weights, inputs):
    print(
        f"neuron {neuron['neuron_idx']}: product {neuron['expected_output']:.4f}, "
        f"circuit {neuron['quantum_output']:.4f}"
    )
```

```text
neuron 0: product 0.3267, circuit 0.3267
neuron 1: product 0.2933, circuit 0.2933
```

## 4. Add noise

`simulate_noisy` applies one depolarising channel to each qubit after the last gate, and
`output_probability_noisy` samples measurements with a readout error that differs for 0 and 1:

```python
from sc_neurocore.quantum.noise_models import HeronR2NoiseModel, HeronR2NoiseParams

noise = HeronR2NoiseModel(HeronR2NoiseParams(single_qubit_error=0.03))
density = circuit.simulate_noisy(noise)
print(f"trace: {np.trace(density).real:.4f}")
print(f"P(output = 1) before the readout: {density[2, 2].real + density[3, 3].real:.4f}")

np.random.seed(1)
print(f"sampled: {circuit.output_probability_noisy(noise, n_shots=20000):.2f}")
```

```text
trace: 1.0000
P(output = 1) before the readout: 0.4232
sampled: 0.42
```

The model also has methods for amplitude and phase damping and for a qubit that waits; the
simulation of this circuit does not use them.

## 5. Differentiate a circuit

The parameter-shift rule gives the exact derivative with respect to a rotation angle from two
more evaluations of the circuit. It holds for angles, not for the probabilities they encode:

```python
from sc_neurocore.quantum import QuantumGate, SCQuantumCircuit, ry_gate
from sc_neurocore.quantum.param_shift import ParameterShiftOptimizer, parameter_shift_gradient

def probability(angles):
    """Probability of a 1 after one rotation: sin²(angle / 2)."""
    gate = QuantumGate("Ry", ry_gate(angles[0]), [0])
    return SCQuantumCircuit(1, [gate], [0], 0).output_probability()

angles = np.array([1.0])
print(f"parameter shift: {parameter_shift_gradient(probability, angles)[0]:.6f}")
print(f"sin(angle) / 2:  {np.sin(1.0) / 2:.6f}")

optimizer = ParameterShiftOptimizer(probability, n_params=1, lr=0.5)
for _ in range(5):
    angles = optimizer.step(angles)
print(f"probability: {probability(np.array([1.0])):.4f}, after 5 steps {probability(angles):.4f}")
```

```text
parameter shift: 0.420735
sin(angle) / 2:  0.420735
probability: 0.2298, after 5 steps 0.0179
```

## 6. Minimise an energy

`HybridQuantumClassicalPipeline` lowers the expectation value of $Z \otimes Z$ of a circuit of
rotations and CNOT gates by gradient descent, starting near zero angles. `train` returns the
history and the parameters:

```python
from sc_neurocore.quantum.hybrid_pipeline import HybridQuantumClassicalPipeline

np.random.seed(0)
pipeline = HybridQuantumClassicalPipeline(n_qubits=2, n_layers=1)
history, parameters = pipeline.train(n_steps=100, lr=0.1)
print(f"start {history[0]:.3f}, end {pipeline.evaluate(parameters):.3f}")
```

```text
start 0.999, end -1.000
```

## 7. Correct flipped bits

`QecShield` keeps three copies of each stream and decodes by majority, so one flipped copy does no
harm:

```python
from sc_neurocore.quantum.qec import QecShield

shield = QecShield(code_type="repetition", distance=3)
streams = np.array([[1, 0, 1, 1]], dtype=np.uint8)
copies = shield.encode(streams)  # one stream, three copies, four bits
copies[0, 1] ^= 1
print("decoded:", shield.decode(copies))
```

```text
decoded: [[1 0 1 1]]
```

`SurfaceCodeShield` keeps `distance`² copies on the lattice of a rotated surface code. It decodes by
majority too, so at distance 3 four of the nine copies may be wrong, and from the syndromes of its
stabilisers it estimates how often a copy is flipped:

```python
from sc_neurocore.quantum.qec import SurfaceCodeShield

lattice = SurfaceCodeShield(distance=3)
stream = np.random.default_rng(1).integers(0, 2, size=(1, 20000), dtype=np.uint8)
copies = lattice.encode(stream)
copies ^= (np.random.default_rng(2).random(copies.shape) < 0.05).astype(np.uint8)
print("wrong bits:", int(np.sum(lattice.decode(copies) != stream)))
print(f"estimated flips: {lattice.get_error_rate(*lattice.measure_syndrome(copies)):.3f}")
```

```text
wrong bits: 0
estimated flips: 0.050
```

Both classes work on classical bits. A classical bit has no phase, so the X and the Z stabilisers
compare the same copies.

## Further reading

- [Tutorial 15: Quantum-SC Hybrid Networks](15_quantum_sc_hybrid.md)
- [API: Quantum](../api/quantum.md)
