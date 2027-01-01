# Explainability

Bitstream-level explainability and causal attribution for SC decisions.
A verifiability report can name formal-verification properties and their
status as supplied; the module neither runs nor reads the proofs.

## Replay Guardrails

`ExplainabilityEngine.explain_spike` and `ExplainabilityEngine.replay_bitstream`
validate deterministic replay inputs before allocating streams or mutating
provenance. `threshold_q16` must be an integer in `[0, 65535]`, replay lengths
must be positive integers, and `spike_threshold_count` must be between `0` and
the replayed bitstream length. Rejected inputs raise `ValueError` before any
decision node or provenance step is recorded.

## Quick Start

```python
from sc_neurocore.explainability.explainability import (
    ExplainabilityEngine,
    LFSRReplay,
    NaturalLanguageExplainer,
)

engine = ExplainabilityEngine()
generator = LFSRReplay(0xACE1)  # the generator of the neuron on the device
for timestep in range(3):
    state = generator.reg
    bits = generator.encode(threshold=30000, length=256)  # read from the device
    node = engine.explain_spike(
        "n0", 30000, 256, 120, timestep=timestep, seed=state, observed=bits
    )
    print(NaturalLanguageExplainer.explain_node(node))

report = engine.verify()
assert report.replay_matches and report.all_hashes_valid
```

`seed` is the state of the neuron's generator at the first bit of a decision, and
`observed` holds the bits that were seen. `verify` generates the bits of every
decision again: `replay_matches` tells whether they are the observed ones, and
`all_hashes_valid` whether each node still follows from its bits. Without `observed`
the engine explains its own replay, which then matches by construction.

::: sc_neurocore.explainability.explainability
