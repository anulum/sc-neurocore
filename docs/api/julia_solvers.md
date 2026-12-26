# Julia ODE Solvers

The Julia suite integrates continuous models with `DifferentialEquations.jl`.
The Rust comparisons in §8b apply to specific equations, initial states,
inputs and observation times. The Python wrapper launches the benchmark.

```python
from sc_neurocore.accel.julia.solvers import JuliaFusionSolver

solver = JuliaFusionSolver()             # raises if `julia` not on PATH
solver.run_dynamics(steps=100)           # runs fusion_solver.jl, 100 timed solves per case
```

---

## 1. Mathematical formalism

The benchmark exercises 13 ODEs and one closed-form STDP curve. Most
ODEs use adaptive Tsit5 with samples every 0.1 model time units.
Hodgkin-Huxley saves every 0.01, and the memristor uses Rodas5 with a
0.001 sampling interval. The separate diffusion SDE uses Euler-Maruyama.

### 1.1 LIF (Leaky Integrate-and-Fire)

$$
\tau \frac{dV}{dt} = -(V - V_\text{rest}) + I_\text{ext},
\qquad
V(0) = V_\text{rest}.
$$

The default resting potential is −65 mV and the time constant is 20 ms.
The constant drive shifts the asymptote by 15 mV. The solver accepts
`V_thresh` but neither detects spikes nor resets the voltage.

### 1.2 Izhikevich (4-regime quadratic)

$$
\frac{dv}{dt} = 0.04 v^2 + 5 v + 140 - w + I,
\qquad
\frac{dw}{dt} = a (b v - w).
$$

With reset rule $v \leftarrow c,\ w \leftarrow w + d$ when
$v \ge 30$ mV. Four presets (Izhikevich 2003 Table 1):

| Regime | a    | b    | c    | d    | Behaviour                |
| ------ | ---- | ---- | ---- | ---- | ------------------------ |
| RS     | 0.02 | 0.2  | -65  | 8    | regular spiking          |
| IB     | 0.02 | 0.2  | -55  | 4    | intrinsically bursting   |
| CH     | 0.02 | 0.2  | -50  | 2    | chattering               |
| LTS    | 0.02 | 0.25 | -65  | 2    | low-threshold spiking    |

### 1.3 Hodgkin-Huxley

The classical 4-state HH system (Hodgkin & Huxley 1952) with Na⁺,
K⁺, and leak conductances:

$$
C_m \frac{dV}{dt} = -(g_\text{Na} m^3 h (V - E_\text{Na})
+g_\text{K} n^4 (V - E_\text{K})
+g_\text{L} (V - E_\text{L}))
+I,
$$

$$
\frac{dx}{dt} = \alpha_x(V) (1 - x) - \beta_x(V) x,
\qquad x \in \{m, h, n\}.
$$

At −40 and −55 mV the activation rates have removable singularities.
For $x=V+40$ or $V+55$, $1-\exp(-x/10)$ approaches $x/10$ to first
order. Thus the limit of $c x/(1-\exp(-x/10))$ is $10c$, giving
$\alpha_m=1$ and $\alpha_n=0.1$ per ms respectively. The implementation
uses `expm1` away from those points to avoid cancellation.

### 1.4 FitzHugh-Nagumo (2D relaxation oscillator)

$$
\frac{dv}{dt} = v - \tfrac{v^3}{3} - w + I,
\qquad
\tau_w \frac{dw}{dt} = v + a - b w.
$$

Canonical relaxation oscillator (FitzHugh 1961, Nagumo et al. 1962).
Default $\tau_w = 12.5$, $a = 0.7$, $b = 0.8$.

### 1.5 Morris-Lecar (Ca²⁺ + K⁺)

$$
C_m \frac{dV}{dt} = -g_\text{Ca}\, m_\infty(V) (V - E_\text{Ca})
-g_\text{K}\, w (V - E_\text{K})
-g_\text{L} (V - E_\text{L}) + I,
$$

$$
\frac{dw}{dt} = \phi\, (w_\infty(V) - w) / \tau_w(V),
$$

with $m_\infty, w_\infty, \tau_w$ as sigmoid + hyperbolic functions
of $V$ (Morris & Lecar 1981). Used as the 2D reference for
bifurcation analysis in ``dynamical_analysis.jl``.

### 1.6 AdEx IF (adaptive exponential)

$$
C \frac{dV}{dt} = -g_L(V - E_L) + g_L \Delta_T \exp\!\Big(\frac{V-V_T}{\Delta_T}\Big) - w + I,
$$

$$
\tau_w \frac{dw}{dt} = a(V - E_L) - w,
$$

with reset $V \leftarrow V_r,\ w \leftarrow w + b$ when
$V \ge V_\text{peak}$ (Brette & Gerstner 2005).

### 1.7 Gamma oscillations

The all-to-all Kuramoto network evolves phases according to
$\dot{\theta}_i=\omega_i+(K/N)\sum_j\sin(\theta_j-\theta_i)$.
The solver draws angular frequencies around $2\pi\cdot40$ radians per
unit time. This corresponds to 40 Hz if the time unit is a second.

### 1.8 Memristor I-V (Biolek model)

$$
\frac{dx}{dt} = k\, \text{f}_\text{window}(x)\, I,
\qquad
V = (R_\text{on} x + R_\text{off} (1 - x))\, I,
$$

with window function preventing $x$ from leaving $[0, 1]$ (Biolek et
al. 2009). Used as the Rust memristor bridge's continuous reference.

### 1.9 Predictive coding

For each pair of states the solver forms $e=(x-y)/\sigma^2$, then
integrates $\dot x=-e$ and $\dot y=e+0.1(\mu_{prior}-y)$.

### 1.10 Homeostatic PI controller

For target rate $r^*$, the rate and accumulated error obey
$\dot r=-0.1r+K_p(r^*-r)+K_i z$ and $\dot z=r^*-r$.

### 1.11 Quantum decoherence (Lindblad)

$$
\dot{\rho} = -\frac{i}{\hbar}[H, \rho]
+\sum_k \gamma_k\!\left(L_k \rho L_k^\dagger
-\tfrac{1}{2}\{L_k^\dagger L_k, \rho\}\right).
$$

Two-level system with a single Lindblad dephasing operator; used as
the reference for the quantum-bridge SC emulator.

### 1.12 STDP curve

Positive lags potentiate the weight. Zero and negative lags depress it.
The zero-lag convention differs from the Rust synapse (see §8b).

---

## 2. Theoretical context

Use the continuous solutions as references only where the state variables
and time scales agree. Explicit Euler, RK4, fixed-point arithmetic and
adaptive integration introduce different errors. A mismatch can also signal
an incorrect parameter mapping or a different model.

---

## 3. Pipeline position

Julia is a reference path — it never sits on the SC inference hot
path. It lives beside the GPU / JAX / MPI backends under
``src/sc_neurocore/accel/``:

```text
Python SC network
       │
       ▼
 ┌──────────────────────────────────────────────────┐
 │     Accelerator dispatch (src/sc_neurocore/)     │
 │  ┌────────┬─────────┬────────┬────────┬───────┐  │
 │  ▼        ▼         ▼        ▼        ▼       ▼  │
 │ Rust    NumPy     Mojo    Julia     JAX     GPU  │
 │ (prod)  (fallback)(opt)   (ref)    (opt)    (opt)│
 └──────────────────────────────────────────────────┘
```

The Python wrapper passes the number of timed solves to the script and inherits its stdout.
The benchmark prints timings and uses each solver's own time span. For
trajectories, include the script and call a solver directly in Julia.

---

## 4. Features

| Feature                                 | Detail                                                         |
| --------------------------------------- | -------------------------------------------------------------- |
| 14 benchmark cases        | LIF, Izhikevich (4 regimes), HH, FHN, ML, AdEx, Kuramoto, Memristor, Phase Field, Predictive Coding, Homeostasis PI, Quantum Decoherence, SC Equilibrium, STDP curve |
| Canonical parameter presets             | Matches textbook values (HH 1952, Izhikevich 2003 Table 1, …) |
| Tsit5 5ᵗʰ-order RK                      | Default; switchable via inline script edit                    |
| Dense output ``saveat = 0.1``           | Common output spacing in model time units   |
| Subprocess isolation                    | Fresh ``julia`` per call; no PyCall / PythonCall dependency   |
| Graceful missing-binary                 | ``__init__`` raises clear ``FileNotFoundError`` if no Julia   |
| Deterministic under seed                | The reference generator calls `Random.seed!(42)` before random initialisation                 |
| Population-scale catalogue              | ``neuron_zoo.jl`` — batched over ``n_neurons``                 |
| Phase-plane / bifurcation tools         | ``dynamical_analysis.jl`` — nullclines, Jacobian, fixed points|
| Spike-train metrics                     | ``spike_analysis.jl`` — ISI, Fano, CV, synchrony              |

---

## 5. Running the benchmark

```python
import time
from sc_neurocore.accel.julia.solvers import JuliaFusionSolver

solver = JuliaFusionSolver()
t0 = time.perf_counter()
solver.run_dynamics(steps=100)          # times 100 solves per case
print(f"wall: {time.perf_counter() - t0:.2f} s")
```

The script prints milliseconds per solve after one warmup per case.
The Python wrapper forwards `steps` as the only argument, and the script times
that many solves per case; without an argument it times 100. Up to version
4.3.0 the script ignored the argument and always timed 100.

---

## 6. Technical reference

### 6.1 `JuliaFusionSolver`

```python
class JuliaFusionSolver:
    julia_script: Path        # absolute path to fusion_solver.jl
    _julia_bin: str           # resolved via shutil.which("julia")

    def __init__(self, julia_bin: str | None = None) -> None: ...
    def run_dynamics(self, steps: int) -> None: ...
```

``__init__`` raises ``FileNotFoundError`` with an install hint if
``julia`` is not on ``PATH``. ``run_dynamics(steps)`` invokes
``julia fusion_solver.jl <steps>``; non-zero exit raises
``subprocess.CalledProcessError``, and a ``steps`` below 1 a ``ValueError``.

To change solver parameters, include the script in Julia and call the
solver directly with keyword arguments.

### 6.2 `fusion_solver.jl` (module structure)

Including the script makes these functions available in the calling module.

```text
solve_lif(; τ=20.0, V_rest=-65.0, V_thresh=-50.0, I_ext=15.0, tspan=(0.0, 100.0))
solve_izhikevich(; mode=:RS, I=10.0, tspan=(0.0, 200.0))
solve_hh(; I_ext=10.0, tspan=(0.0, 50.0))
solve_sc_equilibrium(; target=0.5, τ=5.0, tspan=(0.0, 50.0))
solve_fhn(; a=0.7, b=0.8, τ=12.5, I=0.5, tspan=(0.0, 200.0))
solve_adex(; I=500.0, tspan=(0.0, 200.0))
solve_morris_lecar(; I=90.0, tspan=(0.0, 200.0))
solve_gamma_oscillation(; N=8, K=2.0, tspan=(0.0, 100.0))
solve_memristor(; V_amp=1.0, freq=1.0, tspan=(0.0, 5.0))
solve_phase_field(; N=64, ε=0.1, γ=0.0, tspan=(0.0, 10.0))
solve_predictive_coding(; N=16, σ=1.0, tspan=(0.0, 50.0))
solve_homeostasis(; target=5.0, Kp=0.5, Ki=0.1, tspan=(0.0, 100.0))
solve_decoherence(; T1=50.0, T2=20.0, ω=1.0, tspan=(0.0, 100.0))
compute_stdp_curve(; dt_range=-50.0:0.5:50.0)
solve_diffusion(; μ=0.5, σ=0.1, tspan=(0.0, 100.0))
```

### 6.3 Sibling scripts

| Script                    | Purpose                                                    |
| ------------------------- | ---------------------------------------------------------- |
| ``neuron_zoo.jl``         | Population-scale drivers for each ODE (batched over n_neurons) |
| ``dynamical_analysis.jl`` | Phase-plane / fixed-point / Jacobian / bifurcation tooling |
| ``spike_analysis.jl``     | Spike-train metrics: ISI, Fano, CV, van-Rossum, SPIKE-dist |
| ``solver_timing.jl``      | Timing of the cases of ``fusion_solver.jl``; loads no package |

None of the four loads ``DifferentialEquations``, so they can be loaded with
``fusion_solver.jl`` in a single Julia session by ``include(...)`` if the
caller wants to reuse a warm JIT cache.

---

## 7. Performance benchmarks

On 2026-12-23 the default Hodgkin-Huxley solve took 15.84 ms on average
over 100 calls after one warmup on a shared Intel i5-11600K workstation
(Julia 1.11.9, DifferentialEquations.jl 7.17.0). This is a single-host
measurement of the corrected rate equations.

The suite reports elapsed milliseconds per solve. By default it times 100 calls
per case after a warmup. This excludes loading Julia and its packages. For a
local measurement run the following from the repository root in an
environment containing DifferentialEquations.jl.

```bash
julia --startup-file=no src/sc_neurocore/accel/julia/solvers/fusion_solver.jl
```

---

## 8. Citations

1. **Biolek, Z., Biolek, D., Biolková, V.** (2009). *SPICE model of
   memristor with nonlinear dopant drift.* Radioengineering 18(2):
   210–214. — Window-function memristor model (§1.8).
2. **Brette, R. & Gerstner, W.** (2005). *Adaptive exponential
   integrate-and-fire model as an effective description of neuronal
   activity.* Journal of Neurophysiology 94(5): 3637–3642. — AdEx
   IF (§1.6).
3. **FitzHugh, R.** (1961). *Impulses and physiological states in
   theoretical models of nerve membrane.* Biophysical Journal 1(6):
   445–466. — FitzHugh-Nagumo (§1.4).
4. **Hodgkin, A. L. & Huxley, A. F.** (1952). *A quantitative
   description of membrane current and its application to conduction
   and excitation in nerve.* Journal of Physiology 117(4): 500–544.
   — Canonical 4-state HH (§1.3).
5. **Izhikevich, E. M.** (2003). *Simple model of spiking neurons.*
   IEEE Transactions on Neural Networks 14(6): 1569–1572. — 4-regime
   Izhikevich (§1.2).
6. **Morris, C. & Lecar, H.** (1981). *Voltage oscillations in the
   barnacle giant muscle fiber.* Biophysical Journal 35(1): 193–213.
   — Morris-Lecar (§1.5).
7. **Nagumo, J., Arimoto, S., Yoshizawa, S.** (1962). *An active
   pulse transmission line simulating nerve axon.* Proceedings of
   the IRE 50(10): 2061–2070. — FitzHugh-Nagumo (§1.4).
8. **Rackauckas, C. & Nie, Q.** (2017). *DifferentialEquations.jl —
   a performant and feature-rich ecosystem for solving differential
   equations in Julia.* Journal of Open Research Software 5(1): 15.
   — Solver stack.
9. **Rao, R. P. N. & Ballard, D. H.** (1999). *Predictive coding in
   the visual cortex: a functional interpretation of some
   extra-classical receptive-field effects.* Nature Neuroscience
   2(1): 79–87. — Predictive coding (§1.9).
10. **Wang, X.-J.** (2010). *Neurophysiological and computational
    principles of cortical rhythms in cognition.* Physiological
    Reviews 90(3): 1195–1268. — Gamma oscillation E-I models (§1.7).

---

## 8b. Cross-validation with the Rust neuron zoo

The Rust integration test in `engine/tests/fusion_traces.rs` reads saved
states from `engine/tests/fusion_traces.txt`. The Julia generator calls
the public solvers, checks the two Hodgkin-Huxley rate limits at each
singularity and its floating-point neighbours, and records the states.

| Julia equation | Rust comparison and its limits |
| --- | --- |
| Subthreshold LIF | `KLIFNeuron` uses exact exponential decay. `StochasticLIFNeuron` uses Euler without noise. `FixedPointLif` uses Q8.8 mV relative to rest. No reset is compared. |
| Izhikevich | `Izhikevich` with the RS, IB, CH and FS presets. Compare voltage and recovery before a spike. |
| Hodgkin-Huxley | `HodgkinHuxleyNeuron` advances 1 ms per call, subdivided into 0.0001 ms steps. Compare voltage and three gates. Traub-Miles has different kinetics. |
| FitzHugh-Nagumo | `FitzHughNagumoNeuron` uses RK4 with epsilon 0.08. FitzHugh-Rinzel has a third state. |
| AdEx | `AdExNeuron` uses a membrane time constant of 281/30 and 0.0001 ms Euler steps. Only the subthreshold interval is compared. |
| Morris-Lecar | `MorrisLecarNeuron` starts with gate 0.01 and phi 0.0667 to match the Julia parameters. |
| Gamma oscillations | `KuramotoSolver` replays the three initial phases and angular frequencies modulo 2π. Wilson-Cowan and Ermentrout-Kopell rate models lack the shared phase-shift symmetry. |
| STDP | For isolated spikes one step apart, Q2.14 trace amplitudes use square roots because the synapse multiplies by amplitude twice. Simultaneous Rust spikes potentiate, while the Julia curve depresses. |

Absolute tolerances account for integration and quantisation. At 1, 2
and 3 ms the Hodgkin-Huxley test allows 0.1 mV and 0.0001 per gate.
The largest differences in the recorded run were 0.04433 mV and
0.0000411 per gate. The Kuramoto comparison uses a circular distance
below 0.001 rad. STDP allows two fixed-point units for rounding and
truncation at nonzero lag. The remaining bounds are next to the model
parameters in the Rust test.

The test also checks counterexamples. The forced SC equilibrium ODE differs
from a sliding bit average. The phase field includes cubic drift that changes
the mean. Continuous prediction errors differ from the surprise-driven
`PredictiveCodingNeuron`. The PI controller changes a rate, while
`HomeostaticLif` adapts a spike threshold. The memristor, decoherence and
diffusion solvers have no Rust comparison here.

## 8c. Reproducing the comparison

Run the Rust test alone to replay the checked-in samples. To refresh the
samples use Julia 1.11.9 and DifferentialEquations.jl 7.17.0 in a private
checkout. The generator seeds the random inputs. Compare the generated samples
with the reference before replacing it.

```bash
samples=$(mktemp)
trap 'rm -f "$samples"' EXIT
julia --startup-file=no tests/test_accel/fusion_traces.jl > "$samples"
diff -u engine/tests/fusion_traces.txt "$samples"
cargo test --locked --no-default-features --test fusion_traces
```

The Python wrapper tests run Julia itself and check the count of timed solves
on two counted cases, how the script reads its argument, and the report of a
failed run. They do not run the solvers of ``fusion_solver.jl``, which need
``DifferentialEquations``, and do not validate numerical solutions.

## 9. Limitations

- **Startup.** Package loading and compilation can dominate short runs.
- **Parameters.** Only the Julia functions accept the model parameters.

- **One Julia process per call.** JIT cache is lost between
  ``run_dynamics`` invocations. For warm-cache reuse, run the Julia
  script manually from a long-lived process or switch to
  PythonCall.jl (out of scope for this façade).
- **Scope.** Agreement at the sampled times does not establish equal spike
  times, long-run firing rates or hardware behaviour.

---

## Reference

- Python façade: ``src/sc_neurocore/accel/julia/solvers/__init__.py``

- Julia sources:
  ``src/sc_neurocore/accel/julia/solvers/{fusion_solver,neuron_zoo,dynamical_analysis,spike_analysis}.jl``.
- Benchmark: rerun ``julia fusion_solver.jl`` for current numbers.

::: sc_neurocore.accel.julia.solvers
    options:
      show_root_heading: true
