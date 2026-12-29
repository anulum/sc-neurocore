# Kobayashi MAT* non-resetting neuron

**Class:** `sc_neurocore.neurons.models.mat.MATNeuron`
**Source:** Kobayashi, Tsubo, and Shinomoto (2009),
[*Made-to-order spiking neuron model equipped with a multi-timescale adaptive threshold*](https://doi.org/10.3389/neuro.10.009.2009)

## Identity

`MATNeuron` is the paper's non-resetting MAT* point neuron. Voltage is measured
relative to rest. A spike changes the adaptive threshold and starts a 2 ms
absolute refractory interval, but it does not reset voltage. The historical
SC-NeuroCore reset/RK4 recurrence is retained separately as
[`SCResettingMATNeuron`](sc_resetting_mat.md).

## Maintained equations

The membrane follows Equation 1:

$$
\tau_m \frac{dV}{dt} = -V + RI.
$$

One maintained step uses the paper's 0.001 ms forward-Euler voltage update:

$$
V_{n+1}=V_n+\frac{\Delta t}{\tau_m}(-V_n+RI_n).
$$

The MAT* threshold is the baseline plus two spike-history memories:

$$
\theta(t)=\omega+\sum_k\left[
\alpha_1e^{-(t-t_k)/\tau_1}+\alpha_2e^{-(t-t_k)/\tau_2}
\right].
$$

The implementation carries those histories as `theta1` and `theta2`, decays
them exactly over each sampled interval, and adds `alpha_1` / `alpha_2` after an
eligible level event. During refractory, voltage and both histories continue to
evolve. A voltage still above threshold may emit again when refractory expires.
No within-step root localisation is claimed.

## Source profiles

| Profile | `omega` | `alpha_1` | `alpha_2` |
|---|---:|---:|---:|
| regular spiking (default) | 19 | 37 | 2 |
| intrinsically bursting | 26 | 1.7 | 2 |
| fast spiking | 11 | 10 | 0.002 |

All profiles retain `tau_m=5 ms`, `R=50 MOhm`, `tau_1=10 ms`,
`tau_2=200 ms`, `dt=0.001 ms`, and a 2 ms refractory interval unless explicitly
overridden. These are named examples from the paper, not universal cortical-cell
calibrations.

Each named factory accepts all thirteen state and parameter overrides, including
`omega`, `alpha_1` and `alpha_2`. Explicit values replace the named profile's
defaults and pass through the complete constructor validation. Unsupported
field names raise `TypeError`; invalid configured values raise `ValueError`.
For example, `MATNeuron.fast_spiking(alpha_1=7.0, dt=0.05)` keeps the FS baseline
and slow increment while replacing the fast increment and timestep.

```python
from sc_neurocore.neurons.models.mat import MATNeuron

rs = MATNeuron.regular_spiking()
ib = MATNeuron.intrinsically_bursting()
fs = MATNeuron.fast_spiking()

events = [rs.step(0.7) for _ in range(5000)]
print(sum(events), rs.v, rs.threshold)
```

## Executable runtimes

| Lane | Surface | Enrolled parity |
|---|---|---|
| Python | `MATNeuron.step` | reference |
| Rust engine | `MATNeuron` and `py_mat_simulate` | complete trace within `2e-12` |
| Rust safety | `accel/rust/safety/mat.rs` | complete trace within `2e-12` |
| Julia | `MatAccel` through the dispatcher | complete trace within `2e-12` |
| Go | `accel/go/mat/libmat.so` | complete trace within `2e-12` |
| Mojo | `accel/mojo/mat/libmat.so` | complete trace within `2e-12` |

`sc_neurocore.accel.mat.simulate_mat(currents, backend="auto")` chooses the
fastest available complete runtime. Explicitly requesting an unavailable or
unknown backend fails; it never substitutes a surrogate. On every lane a refused
state, parameter or input raises `ValueError`, and a computed state that leaves
its range raises `FloatingPointError`. The Go and Mojo wrappers raise
`ImportError` when their library is missing, damaged or built from other
sources; the message names the command that builds it.

The configured native `py_mat_simulate` accepts all thirteen state and parameter
fields and a contiguous, aligned, native-endian `float64` input vector.
Read-only vectors are supported. Voltage, both adaptation histories,
refractory history and `int32` events are independently owned output arrays.
Unsupported layouts raise `TypeError` before output allocation. A real
allocation failure raises Python `MemoryError` and releases partial outputs;
the input vector remains unchanged and a subsequent valid call can recover.

The Go and Mojo `mat_simulate_c` exports validate all thirteen fields before
writing any caller output, including an empty batch. Status `1` refuses a
negative length or any null pointer; status `2` refuses invalid configuration
or a failed transition. An empty valid call writes only its four initial final
values. A later transition failure retains the accepted trace prefix, leaving
the suffix and all final buffers untouched. The Python facades expose outputs
only after status `0`. Go's state `Validate()` checks the complete profile
without mutation.

`reset()` restores zero-rest voltage, both history terms and refractory state
only after validating the retained configuration. Python raises `ValueError`
and Julia raises `ArgumentError` on refusal without changing any field. Rust
`try_reset()` and Go `TryReset()` report refusal; their legacy void resets leave
the refused state unchanged. A valid profile can recover corrupted dynamics.
Julia validates the state and every current before the first step, even for an
empty vector, and commits caller state only after the complete vector succeeds.
Its vector simulator throws `MATConfigurationError` for a refused argument and
`MATCandidateError` for a step that leaves its range. Its constant-current overload rejects a
negative count, nonfinite current or invalid timestep before simulation.

## Reproducibility and hardware boundary

The independent 10,272-step source receipt is
`reference_trace_data/mat_2009_rs.json`. It records one event at index 3945 and
canonical trace SHA-256
`3382c1a73215026c1c1f41749cbc2061ff338c044e336e8a25ca59b8ac139de8`.
Paired TOML/JSON schemas reproduce the same discrete contract.

The hand-written signed Q32.32 RTL is a bounded hardware specialisation. It is
cycle-exact to its independent integer oracle and preserves the Python event
vector over the enrolled trace. Yosys synthesises the circuit and the
optimised netlist matches that trace cycle by cycle. A [12-step Yices
check](../../formal/external_results.md#what-the-hosted-jobs-observe) covers reset, voltage, thresholds and the refractory period
after a spike. The separate simulation at current 4 spikes at clock 500.
The evidence leaves timing, PPA, device measurements and universal binary64
equivalence open.

The five-runtime 200,000-step result is
`benchmarks/results/bench_mat.json`. It is loaded-host local regression evidence,
with retained functional trajectories. Its timing values cannot qualify
performance acceptance.

See [source and runtime fidelity evidence](../../validation/mat_source_fidelity.md).
