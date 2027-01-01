# Quantum

Quantum-classical hybrid spiking layers: hardware backend bridge,
hybrid quantum-spiking circuits, quantum error correction, noise
modelling, and parameter-shift gradient optimisation.

## Research-grade optional backend boundary

The quantum stack is an opt-in research-grade backend. The default
`pip install sc-neurocore` path does not install Qiskit, PennyLane, Aer, IBM
Runtime, or quantum hardware credentials. Use `pip install
"sc-neurocore[quantum]"` only when a local experiment explicitly needs those
packages.

Simulator results, noisy emulation, and QPU dispatch artefacts are different
evidence classes. Do not promote simulator or PennyLane results as hardware
claims unless the run cites committed hardware provenance, backend name,
credentials-free metadata, and result artefacts.

## Hardware Bridge

::: sc_neurocore.quantum.hardware_bridge

## Hybrid Layer

::: sc_neurocore.quantum.hybrid

## Noise Models

IBM Heron r2 noise model with depolarising, amplitude damping,
phase damping channels, and asymmetric readout error.

`thermal_relaxation(time_ns)` is the channel of a qubit that waits: the excited
state keeps $e^{-t/T_1}$ and a superposition $e^{-t/T_2}$. The hybrid pipeline
applies it to the qubits that wait for a CNOT. A gate error contains the
relaxation during the gate already; `coherence_limit(qubits)` gives its share
from the gate time, $T_1$ and $T_2$. With the calibration of 2024 it is
5.6 · 10⁻⁵ of 3 · 10⁻⁴ for one qubit and 5.3 · 10⁻⁴ of 5 · 10⁻³ for two.

::: sc_neurocore.quantum.noise_models

## Parameter-Shift Gradient

Exact gradient computation for parameterised quantum circuits.

::: sc_neurocore.quantum.param_shift

## Hybrid Pipeline

VQE-style quantum-classical optimisation pipeline.

::: sc_neurocore.quantum.hybrid_pipeline

## QEC

::: sc_neurocore.quantum.qec

## SC→Quantum Compiler

Compiles the product of two stochastic-computing probabilities to a circuit of two qubits: a
rotation Ry(2·arcsin(√p_a)) of the first qubit controls the rotation Ry(2·arcsin(√p_b)) of the
second, whose probability of a 1 is then p_a · p_b. The circuits are simulated on the host, without
noise as a state vector and with a `HeronR2NoiseModel` as a density matrix.

```python
import numpy as np
from sc_neurocore.quantum import compile_sc_layer, compile_sc_multiply

print(f"{compile_sc_multiply(0.6, 0.7).output_probability():.2f}")
(neuron,) = compile_sc_layer(np.array([[0.5, 0.3]]), np.array([0.6, 0.4]))
print(f"{neuron['quantum_output']:.2f}")
```

```text
0.42
0.21
```

[Tutorial 25](../tutorials/25_sc_quantum_bridge.md) goes through the module step by step.

::: sc_neurocore.quantum.sc_quantum_compiler.sc_prob_to_statevector

::: sc_neurocore.quantum.sc_quantum_compiler.compile_sc_multiply

::: sc_neurocore.quantum.sc_quantum_compiler.compile_sc_layer

::: sc_neurocore.quantum.sc_quantum_compiler.SCQuantumCircuit
