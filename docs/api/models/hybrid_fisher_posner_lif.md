<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2026 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2026 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->
<!-- Contact: www.anulum.li | protoscience@anulum.li -->
<!-- SC-NeuroCore — Reference page of HybridFisherPosnerLIFNeuron -->

# HybridFisherPosnerLIFNeuron

**Module:** `sc_neurocore.neurons.models.hybrid_fisher_posner_lif`, defined in
`sc_neurocore.quantum_cognition.fisher_posner`

**Source:** SC-NeuroCore project model. The idea of nuclear spins in Posner molecules
comes from Fisher (2015), *Annals of Physics* 362, 593–602,
[doi:10.1016/j.aop.2015.08.020](https://doi.org/10.1016/j.aop.2015.08.020). The
coupling to a neuron is not part of that paper.

**Family:** leaky integrate-and-fire with a metabolic resource

## Equations

One call to `step(I)` runs three updates in this order. The level of the resource
(`atp_level`) is called $A$ here:

$$A \leftarrow \min\left(1,\; A + (r_0 + 0.01\,\eta)(1 - A)\right)$$

$$I_\text{pump} = 2\,(\eta - 0.5)\,A$$

$$V \leftarrow V + \frac{dt}{\tau_m}\left(-(V - V_\text{rest}) + I + I_\text{pump}\right)$$

$\eta$ is the probability of a singlet on two neighbouring sites of the spin pool, and
$r_0$ is `atp_basal_regeneration`.

When $V \geq V_\text{threshold}$ after the update:

- with $A \geq$ `atp_consumption` the neuron spikes, $V$ goes to `v_reset`, $A$ falls by
  `atp_consumption`, and the site of the neuron in the pool is measured;
- with less the neuron does not spike, $V$ is set to `v_threshold - 1`, and
  `metabolic_failures` in `get_state()` grows by one.

## Parameters

| Parameter | Default | Unit | Meaning |
|-----------|---------|------|---------|
| `dt` | 1.0 | ms | Time step |
| `v_rest` | -70.0 | mV | Resting potential |
| `v_threshold` | -50.0 | mV | Threshold |
| `v_reset` | -70.0 | mV | Potential after a spike |
| `tau_m` | 20.0 | ms | Membrane time constant |
| `atp_initial` | 1.0 | – | Resource at the start, 0 to 1 |
| `atp_consumption` | 0.05 | – | Resource that one spike takes, above 0 up to 1 |
| `atp_basal_regeneration` | 0.001 | per step | Recovery without the spin pool |
| `n_sites` | 32 | – | Sites in the shared pool, at least 2 |

Studio offers 2 to 100 sites. Both neuron constructors raise `ValueError` for
a single site because the pump needs a pair. A refused neuron takes no site
in the shared pool.

A value outside its range and a current that is not finite are refused with a
`ValueError`.

## What the spin pool does in this class

`HybridFisherPosnerLIFNeuron` measures its pool and never evolves it. A fresh pool is a
product state in which $\eta = 0$, and measuring keeps it so. In a network the neuron is
therefore a leaky integrate-and-fire cell with a resource: the pump current is
$-A$, and with a full resource a constant current has to exceed 21 instead of 20.

To couple neurons through the spins, evolve the pool between the steps: `spin_pool` gives the
shared one, and `HybridFisherPosnerLIF` takes a `SpinPoolMPS` of your own. See the
[quantum cognition package](../quantum_cognition.md).

All instances of one process with the same `n_sites` share one pool, and more instances than
sites use the sites again from the beginning.

## Measured behaviour

Constant current, 1000 steps, default parameters, a new pool for each row:

| Current | Spikes | Spikes in the last 500 steps | Resource at the end | Metabolic failures |
|--------:|-------:|-----------------------------:|--------------------:|-------------------:|
| 21 | 0 | 0 | 1.000 | 0 |
| 22 | 18 | 10 | 0.412 | 0 |
| 25 | 29 | 15 | 0.077 | 0 |
| 40 | 36 | 10 | 0.020 | 482 |
| 80 | 38 | 10 | 0.013 | 767 |

A strong current does not raise the rate for long. The resource recovers by about 0.001
per step and a spike takes 0.05, so no more than about one spike in 50 steps can be kept
up.

## Example

```python
from sc_neurocore.neurons.models.hybrid_fisher_posner_lif import (
    HybridFisherPosnerLIFNeuron,
)

neuron = HybridFisherPosnerLIFNeuron()
spikes = [neuron.step(40.0) for _ in range(1000)]
state = neuron.get_state()
print(sum(spikes), state["metabolic_failures"], round(state["atp_level"], 3))
# 36 482 0.02
```

`reset()` returns the potential to rest, the resource to `atp_initial` and the counters to 0.
It does not touch the pool.

## Backends

Python only. The state of the pool and the effect of a measurement on neighbouring
neurons have no counterpart in the engine, so no Rust class carries this name.

## Limits

The parameters are not fitted to a cell. The model says nothing about whether spins of
this kind play a part in neurons.
