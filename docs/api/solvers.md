# Solvers

Combinatorial optimisation via SC-native Ising machines.

- `StochasticIsingGraph` — Quantum-inspired Ising solver. Spins S_i in {-1, +1} (mapped to 0/1 for SC). Energy: `E = -Sum(J_ij * S_i * S_j) - Sum(h_i * S_i)`. Finds minimum-energy configuration via simulated annealing with SC arithmetic.

Maps to SC hardware: spin products = AND gates, energy accumulation = popcount.

*Correction, 26 December 2026.* `StochasticIsingGraph` computes with floating-point
numbers and has no hardware form: it uses no bitstreams, no AND gates and no popcount.
For spins of -1 and +1 a stream product would take an XNOR gate, not an AND gate. In
releases up to 4.3.0 it flipped all spins of a step at once and could stay at the
highest energy for ever: a chain of three equal couplings ended there in 200 of 200
runs. The spins take their turn now.

Each step draws every spin anew, in a random order and given the others, and then lowers
the temperature. `solve` runs a number of steps and returns the best configuration of the
start and of every step, as zeros and ones. Simulated annealing gives no proof that this
is the lowest energy.

```python
import numpy as np
from sc_neurocore.solvers import StochasticIsingGraph

rng = np.random.default_rng(1)
J = rng.normal(size=(10, 10))
J = (J + J.T) / 2
np.fill_diagonal(J, 0)
solver = StochasticIsingGraph(num_spins=10, J=J, temperature=5.0, seed=1)
solution = solver.solve(n_steps=1000)
energy = solver.get_energy()
```

::: sc_neurocore.solvers.ising
    options:
      show_root_heading: true

## Exact-current LIF profile

`ExactCurrentLIFProfile` is the versioned semantic contract for the existing
`ExactLIFSolver` exact-flow, hard-reset current-based LIF model. Its canonical JSON and
SHA-256 bind the equation, model-source bytes, parameters, normalised units,
piecewise-constant input family, analytical crossing solver, inclusive
threshold, hard reset, zero refractory interval, explicit shot reset,
binary64 behaviour, and absence of stochastic state. Unknown fields, schema
versions, unit changes, source drift, and digest mismatches fail closed.

`ExactCurrentLIFSession` preserves voltage and shot-relative time across calls.
Each call returns an immutable packet containing the exact producer commit,
profile digest, input ticks, initial and final state, exact spike events, and an
ordered state trace. Threshold and reset samples share the analytical crossing
timestamp, so downstream consumers do not have to infer event ordering from a
grid-aligned spike count.

```python
from sc_neurocore.solvers import (
    CurrentDriveTick,
    ExactCurrentLIFProfile,
    ExactCurrentLIFSession,
)

profile = ExactCurrentLIFProfile(tau_ms=10.0)
session = ExactCurrentLIFSession(
    profile,
    producer_commit="0123456789abcdef0123456789abcdef01234567",
    shot_id="mif-shot-17",
)
packet = session.execute(
    [
        CurrentDriveTick(duration_ms=2.0, currents=(10.0, 20.0)),
        CurrentDriveTick(duration_ms=3.0, currents=(30.0,)),
    ]
)
assert packet.profile_digest == profile.digest
checkpoint = session.serialize_state()
validated = type(packet).from_json(
    packet.to_json(),
    profile=profile,
    expected_producer_commit="0123456789abcdef0123456789abcdef01234567",
)
assert validated == packet
```

The canonical default profile is shipped as `exact_current_lif_profile_v2.json`
under `src/sc_neurocore/neurons/reference_trace_data/`; it binds the current
solver source. Its four-tick complete-state receipt,
`exact_current_lif_multitick_v2.json`, binds the profile digest and the commit
that produced it and includes three off-grid events. The v1 profile and its four-tick complete-state receipt
(`exact_current_lif_profile_v1.json`, `exact_current_lif_multitick_v1.json`)
were published with the commit the receipt names and are kept unchanged as
records of the solver source at that commit; the library refuses them, and
their test checks them against that source in git history.

The profile is a precise software/reference contract. It does not by itself
claim fixed-point equivalence, generated RTL parity, synthesis timing, PPA,
board/HIL evidence, or biological fidelity. Those remain separate gates.

::: sc_neurocore.solvers.exact_lif_profile
    options:
      show_root_heading: true
