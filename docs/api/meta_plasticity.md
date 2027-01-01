# Meta-Plasticity

Self-modifying plasticity rules. A threshold controller and an evolver
change STDP, short-term, homeostatic and bitstream parameters from
performance metrics the caller supplies.

## Quick Start

```python
from sc_neurocore.meta_plasticity.meta_plasticity import (
    EngineConfig,
    MetaPlasticityEngine,
)

engine = MetaPlasticityEngine(EngineConfig(meta_interval=10, evolve_interval=20))
for _ in range(400):
    stdp = engine.effective_stdp()
    # Run a network with these parameters here; this formula fires faster with the learning rate.
    rate = 2.0 + 300.0 * stdp.lr
    engine.step({"novelty": 0.5, "surprise": 0.2, "gci": 0.6, "mean_rate_hz": rate})
best = engine.adopt_best()
print(engine.evolver.generation, round(best.fitness, 2))
```

The engine holds no neurons. The caller runs a network with the active rules and
reports its metrics in every step. Each rule set of the evolver is active for
`evolve_interval` steps, and its fitness is measured in these steps; when every set
has had its turn, a new generation is made. Neuromodulators scale the learning rate
and the time constants of `effective_stdp()` and leave the rules unchanged.

::: sc_neurocore.meta_plasticity.meta_plasticity
