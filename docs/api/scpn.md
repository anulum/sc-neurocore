# SCPN Layers

Stochastic Coupled Phase-oscillator Network layer adapters.

Maps the 16-layer SCPN holonomic model (L1 Quantum through L16 Meta) into SC-NeuroCore's simulation engine. JAX-accelerated Kuramoto coupling, UPDE solvers, and phase coherence metrics.

```python
from sc_neurocore.scpn import build_knm_matrix, create_full_stack, get_global_metrics, run_integrated_step

layers = create_full_stack()
run_integrated_step(layers, dt=0.001)
print(get_global_metrics(layers))
print(build_knm_matrix().shape)
```

::: sc_neurocore.scpn
    options:
      show_root_heading: true
