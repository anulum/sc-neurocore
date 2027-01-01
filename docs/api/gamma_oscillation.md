# Gamma Oscillation Circuit (PINGCircuit)

**Module:** `sc_neurocore.network.gamma_oscillation`
**Source:** `src/sc_neurocore/network/gamma_oscillation.py`

`PINGCircuit` simulates a gamma rhythm that arises between pyramidal cells and inhibitory interneurons:
excitatory (E) and inhibitory (I) leaky integrate-and-fire cells with AMPA and GABA conductances, an
absolute refractory period and membrane noise. The kernel exists in Python, Rust, Julia, Go and Mojo.

The circuit follows the mechanism of the cited papers, not their networks: its cells are leaky
integrate-and-fire cells and every cell is connected to every other (§3).

---

## 1. What the cited papers specify

### 1.1 Whittington, Traub, Jefferys 1995

*Nature* 373:612-615 (1995) — *Synchronized oscillations in interneuron
networks driven by metabotropic glutamate receptor activation*. The
**original PING / ING** observation:

- Hippocampal slice, pharmacologically activated metabotropic glutamate
  receptors on **inhibitory interneurons** drive 30–80 Hz population
  oscillation.
- Mechanism: tonic depolarisation of the inhibitory population →
  network-wide synchronous bursts of the IPSC → coherent gamma rhythm.
- The interneuron-only variant ("ING") establishes the principle that
  the **GABAₐ time constant** sets the period:
  `T ≈ τ_GABA × ln(g_synap / g_threshold)` ≈ 25 ms ⇒ ~40 Hz.
- The full PING extends ING with pyramidal cells whose firing both
  drives the interneurons and is paced by them.

The paper specifies conductance-based Hodgkin-Huxley-style cells with
explicit GABAₐ and AMPA kinetics.

### 1.2 Börgers & Kopell 2003

*Neural Computation* 15(3):509-538 (2003) — *Synchronization in Networks
of Excitatory and Inhibitory Neurons with Sparse, Random Connectivity*.
The **theoretical analysis** of PING:

- N_E excitatory + N_I inhibitory neurons, sparse Erdős–Rényi
  connectivity (each E cell connected to a random ~25 of N_I, each I
  cell similarly).
- Conductance-based reduced spiking model (theta-neuron / Wang-Buzsáki),
  not a rate model.
- Synaptic kinetics: α-function or biexponential, separate τ_AMPA and
  τ_GABA.
- Oscillation **frequency emerges** from `τ_GABA` and the coupling
  strengths via the Börgers–Kopell formula; it is not hand-tuned by
  ratio of `tau_e / tau_i`.
- Robustness: gamma persists over a wide parameter window (Figure 4 of
  the paper) — the network is **structurally stable**, not fragile.

---

## 2. Public surface

```python
from sc_neurocore.network.gamma_oscillation import PINGCircuit

ping = PINGCircuit(n_excitatory=80, n_inhibitory=20, seed=42)
spikes_e, spikes_i = ping.step(dt=0.1)      # dt in ms; two boolean arrays
```

The parameters are fields of the dataclass:

| Fields | Default | Meaning |
|--------|---------|---------|
| `n_excitatory`, `n_inhibitory` | 80, 20 | cells of the two populations |
| `c_m`, `g_l`, `e_l` | 1 µF/cm², 0.1 mS/cm², −67 mV | membrane |
| `v_threshold`, `v_reset`, `t_refrac` | −52 mV, −67 mV, 2 ms | spike, reset, absolute refractory period |
| `tau_ampa`, `e_ampa` | 3 ms, 0 mV | excitatory conductance |
| `tau_gaba`, `e_gaba` | 9 ms, −80 mV | inhibitory conductance |
| `w_ee`, `w_ei`, `w_ie`, `w_ii` | 0.0006, 0.003, 0.005, 0.01 | conductance step per spike, source to target |
| `i_drive_e_mean`, `i_drive_e_sigma` | 2.0, 0.05 µA/cm² | drive of the E cells and its spread |
| `i_drive_i_mean`, `i_drive_i_sigma` | 0.0, 0.05 µA/cm² | drive of the I cells and its spread |
| `sigma_e`, `sigma_i` | 0.10, 0.05 | membrane noise |
| `seed` | 42 | seed of the circuit's own generator |
| `backend` | `"auto"` | `"auto"`, `"python"`, `"rust"`, `"julia"`, `"go"` or `"mojo"` |

The weights hold for 80 and 20 cells; the constructor scales them with the sizes, so
the total conductance of one volley stays the same in a larger circuit. `"auto"` takes
the Rust kernel when it is built and Python otherwise. A named backend that is not
built raises `RuntimeError`.

`reset_state()` draws new voltages and clears the conductances.
`population_rate(log, dt, bin_ms)` turns a list of spike arrays into a rate, and
`dominant_frequency(log, dt)` returns the frequency of its rhythm (§8.1).

---

## 3. Comparison with the papers

| Aspect | Whittington 1995 | Börgers & Kopell 2003 | `PINGCircuit` |
|--------|-------------------|------------------------|---------------|
| Cell | Hodgkin–Huxley | theta neuron | leaky integrate-and-fire |
| Synapse | AMPA and GABAₐ conductances | conductance with decay | conductance step per spike, exponential decay |
| Connectivity | slice tissue | sparse, random | every cell to every cell |
| Drive | mGluR activation of the interneurons | tonic input | tonic input to the E cells |

The weights and the drive were chosen so that the default circuit runs near 40 Hz. They
are not values from the papers, and no test compares a figure of either paper.

---

## 4. Dynamics

### 4.1 What sets the frequency

Each E cell fires about once per cycle, so the mean E rate is the frequency of the rhythm.
Measured with the Python kernel, 80 and 20 cells, `seed=42`, 500 ms after 100 ms of
run-in:

| Change from the defaults | E rate (Hz) | I rate (Hz) |
|--------------------------|------------:|------------:|
| none | 40.0 | 34.9 |
| `i_drive_e_mean=1.4` | 12.6 | 9.9 |
| `i_drive_e_mean=1.6` | 25.8 | 23.1 |
| `i_drive_e_mean=2.5` | 60.0 | 45.3 |
| `i_drive_e_mean=3.0` | 82.7 | 55.9 |
| `i_drive_e_mean=6.0` | 183.2 | 107.0 |
| `tau_gaba=3` | 71.7 | 72.0 |
| `tau_gaba=18` | 26.1 | 18.8 |
| `tau_gaba=27` | 22.0 | 14.0 |
| `w_ie=0` (no inhibition of the E cells) | 104.3 | 49.4 |

Inhibition slows the E cells from 104 to 40 Hz and its decay time sets the pace. The drive
sets it as well: outside about 1.7 to 2.9 µA/cm² the rhythm leaves the 30–80 Hz band.

### 4.2 Speed

One run each at 4000 E and 1000 I cells, 10 000 steps of 0.1 ms, `seed=42`, with
`benchmarks/bench_gamma_oscillation.py`; the record is
`benchmarks/results/bench_gamma_oscillation.json`:

| Backend | Wall time | Per step |
|---------|----------:|---------:|
| Python (NumPy 2.4.3) | 1.64 s | 164.2 µs |
| Rust | 0.68 s | 67.6 µs |

The record holds no run of the Julia, Go and Mojo kernels.

---

## 5. Determinism

- Two circuits with the same parameters and `seed` produce the same spike trains for the
  same sequence of `step` calls on the same backend.
- The process-wide NumPy generator has no effect: every draw comes from the circuit's own
  generator.
- `reset_state()` continues that generator. To repeat a run from its start, build a new
  circuit with the same seed.

`tests/test_gamma_oscillation_ping_circuit_determinism.py` checks all three.

---

## 6. Use beside a `Network`

`PINGCircuit` is re-exported by `sc_neurocore.network`. It is **not** a `Population`: a
`Network` does not accept it, and the caller records the spikes that `step` returns.

---

## 7. Tests

```bash
PYTHONPATH=src python3 -m pytest tests/test_gamma_oscillation_*.py -q
```

- `test_gamma_oscillation_ping_circuit.py` — construction, spikes under drive, silence
  without it, suppression by inhibition, reset, refused sizes
- `test_gamma_oscillation_published_fidelity.py` — the spectral peak lies between 30 and
  80 Hz with `seed=42` at 80/20 and 400/100 cells; no E drive means no I spikes
- `test_gamma_oscillation_*_parity.py` — population rates and spectral peaks of the Rust,
  Julia, Go and Mojo kernels against Python; the cases skip where a kernel is not built
- `test_gamma_oscillation_native_backend_dispatch.py` — the choice of the backend

---

## 8. Known limits

### 8.1 `dominant_frequency` needs a rhythm

The volleys are short, so the harmonics of the rhythm are about as strong as the
fundamental. `dominant_frequency` starts from the strongest line and goes down to
the lowest line at a whole fraction of its frequency that is comparably strong.
It returns a frequency for every rate that changes, also where the volleys come
at irregular times, as at `i_drive_e_mean=1.4`; there the value means little.

### 8.2 No `run` method

The caller writes the loop over `step`.

---

## 9. References

Cited by the module docstring:

- Whittington M. A., Traub R. D., Jefferys J. G. R. "Synchronized
  oscillations in interneuron networks driven by metabotropic
  glutamate receptor activation." *Nature* 373:612-615 (1995).
- Börgers C., Kopell N. "Synchronization in Networks of Excitatory and
  Inhibitory Neurons with Sparse, Random Connectivity." *Neural
  Computation* 15(3):509-538 (2003).

Background on PING / cortical gamma:

- Buzsáki G., Wang X.-J. "Mechanisms of Gamma Oscillations." *Annu Rev
  Neurosci* 35:203-225 (2012). The textbook review.
- Tiesinga P., Sejnowski T. J. "Cortical Enlightenment: Are Attentional
  Gamma Oscillations Driven by ING or PING?" *Neuron* 63(6):727-732
  (2009).
- Wang X.-J., Buzsáki G. "Gamma Oscillation by Synaptic Inhibition in a
  Hippocampal Interneuronal Network Model." *J Neurosci* 16:6402-6413
  (1996).

Internal:

- Network simulation engine: [`api/network.md`](network.md)
- Cortical column: [`api/cortical_column.md`](cortical_column.md)

---

## 10. Auto-rendered API

::: sc_neurocore.network.gamma_oscillation
    options:
      show_root_heading: true
      show_source: true
      members:
        - PINGCircuit
