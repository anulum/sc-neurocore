# SCStochasticRateAdaptationNeuron

**Module:** `sc_neurocore.neurons.models.sc_stochastic_rate_adaptation`

This count-neutral SC project model preserves the former `BendaHerzNeuron`
behavior: a logistic onset curve, candidate-first RK4 adaptation, and
exponential-hazard Bernoulli spike sampling. It intentionally carries no
Benda-Herz paper attribution.

```python
from sc_neurocore.neurons.models.sc_stochastic_rate_adaptation import (
    SCStochasticRateAdaptationNeuron,
)

neuron = SCStochasticRateAdaptationNeuron(seed=42)
event = neuron.step(10.0)
```

`step_with_uniform(current, uniform)` exposes the same transition using a
controlled variate for exact backend and hardware parity checks.

`sc_neurocore.accel.sc_stochastic_rate_adaptation` runs a trace of currents and
uniforms on Python, Rust, Julia, Go or Mojo. A refused argument and an
adaptation below zero or beyond the numbers, also within a Runge-Kutta step,
end the batch with a `ValueError`. The Rust backend looks only at the end of a
step, not at the stages within it.
