# Named Physical and Model Constants

**Module:** `sc_neurocore.constants`
**Source:** `src/sc_neurocore/constants.py`

This page lists every constant, its provenance citation, and which
ones are actually used.

---

## 1. Purpose

The module holds 44 named constants with their source: a textbook, a hardware design
choice or a convention. Sixteen modules of the package import them (§3), and a test
compares that list with the source. The Rust engine keeps its own copies of the values
(§5.1).

---

## 2. The 44 constants by group

### 2.1 LIF neuron defaults — Gerstner & Kistler 2002

> Gerstner W., Kistler W. M. *Spiking Neuron Models: Single Neurons,
> Populations, Plasticity*. Cambridge University Press (2002).
> Table 1.1, normalised units.

| Name | Value | Unit |
|------|------:|------|
| `LIF_V_REST` | `0.0` | mV (normalised) |
| `LIF_V_RESET` | `0.0` | mV (normalised) |
| `LIF_V_THRESHOLD` | `1.0` | mV (normalised) |
| `LIF_TAU_MEM` | `20.0` | ms — Ch. 1 |
| `LIF_RESISTANCE` | `1.0` | MΩ (normalised) |
| `LIF_DT` | `1.0` | ms |
| `LIF_NOISE_STD` | `0.0` | mV |
| `LIF_REFRACTORY_PERIOD` | `0` | ms |
| `LIF_LAYER_NOISE_STD` | `0.02` | mV |

### 2.2 Izhikevich neuron — Izhikevich 2003 ("Regular Spiking")

> Izhikevich E. M. "Simple Model of Spiking Neurons." *IEEE Trans
> Neural Networks* 14(6):1569-1572 (2003). Table 1.

| Name | Value | Unit |
|------|------:|------|
| `IZH_A` | `0.02` | 1/ms |
| `IZH_B` | `0.2` | 1/ms |
| `IZH_C` | `-65.0` | mV |
| `IZH_D` | `8.0` | mV |
| `IZH_SPIKE_THRESHOLD` | `30.0` | mV spike-detect peak, not an adaptive membrane threshold |

### 2.3 Homeostatic threshold adaptation — Turrigiano 2012

> Turrigiano G. "Homeostatic Synaptic Plasticity." *Cold Spring
> Harbor Perspectives in Biology* 4:a005736 (2012).

| Name | Value | Unit |
|------|------:|------|
| `HOMEOSTATIC_TARGET_RATE` | `0.1` | spikes/step |
| `HOMEOSTATIC_ADAPTATION_RATE` | `0.01` | dimensionless |
| `HOMEOSTATIC_TRACE_DECAY` | `0.95` | dimensionless |
| `HOMEOSTATIC_THRESHOLD_FLOOR` | `0.1` | mV |
| `HOMEOSTATIC_THRESHOLD_CEILING_MULT` | `10.0` | × initial |

### 2.4 Dendritic XOR — Koch 1999

> Koch C. *Biophysics of Computation*. Oxford UP (1999), Ch. 12.

| Name | Value | Unit |
|------|------:|------|
| `DENDRITIC_THRESHOLD` | `0.5` | dimensionless |

### 2.5 Fixed-point hardware — matches `sc_lif_neuron.v` RTL

| Name | Value | Note |
|------|------:|------|
| `FP_DATA_WIDTH` | `16` | Q8.8 total width |
| `FP_FRACTION` | `8` | fractional bits in Q8.8 |
| `FP_V_THRESHOLD` | `256` | Q8.8 representation of 1.0 |
| `FP_REFRACTORY_PERIOD` | `2` | clock cycles; the Verilog parameter `REFRACTORY_PERIOD` has the default 0 |
| `FP_LFSR_WIDTH` | `16` | bits |
| `FP_LFSR_SEED` | `0xACE1` | maximal-length LFSR seed |

### 2.6 STDP and reward-modulated STDP — Bi & Poo 1998 / Izhikevich 2007

> Bi G., Poo M. "Synaptic Modifications in Cultured Hippocampal
> Neurons." *J Neurosci* 18(24):10464-10472 (1998), Fig. 1.
>
> Izhikevich E. M. "Solving the Distal Reward Problem through
> Linkage of STDP and Dopamine Signaling." *Cerebral Cortex*
> 17(10):2443-2452 (2007).

| Name | Value | Note |
|------|------:|------|
| `STDP_LEARNING_RATE` | `0.01` | dimensionless |
| `STDP_WINDOW_SIZE` | `5` | timesteps |
| `STDP_LTD_RATIO` | `0.5` | LTD/LTP asymmetry |
| `SYNAPSE_DEFAULT_LENGTH` | `256` | bits |
| `SYNAPSE_DEFAULT_WEIGHT` | `0.5` | dimensionless |
| `RSTDP_TRACE_DECAY` | `0.9` | dimensionless |
| `RSTDP_ANTI_HEBBIAN_SCALE` | `0.5` | dimensionless |

### 2.7 Layer defaults

| Name | Value | Unit |
|------|------:|------|
| `LAYER_DEFAULT_LENGTH` | `1024` | bits |
| `LAYER_CONV_LENGTH` | `256` | bits |
| `DENSE_LAYER_LENGTH` | `2048` | bits |
| `DENSE_Y_MIN` | `0.0` | current source lower bound |
| `DENSE_Y_MAX` | `0.1` | current source upper bound |

### 2.8 Reservoir / echo-state — Jaeger 2001

> Jaeger H. "The Echo State Approach to Analysing and Training
> Recurrent Neural Networks." *GMD Report* 148 (2001).

| Name | Value | Note |
|------|------:|------|
| `RESERVOIR_FEEDBACK_STRENGTH` | `0.5` | dimensionless |
| `RESERVOIR_INPUT_STRENGTH` | `0.5` | dimensionless |
| `RESERVOIR_SPECTRAL_RADIUS` | `0.9` | echo state property bound |

### 2.9 Memristive crossbar — Prezioso et al. 2015

> Prezioso M. *et al.* "Training and operation of an integrated
> neuromorphic network based on metal-oxide memristors." *Nature*
> 521:61-64 (2015).

| Name | Value | Note |
|------|------:|------|
| `MEMRISTIVE_STUCK_RATE` | `0.01` | fraction stuck at 0 or 1 |
| `MEMRISTIVE_VARIABILITY` | `0.05` | σ of conductance drift |

### 2.10 RNG seed offset

| Name | Value | Note |
|------|------:|------|
| `NEURON_SEED_OFFSET` | `10_000` | separates neuron from synapse RNG streams |

---

## 3. Which modules use them

`tests/test_constants.py` parses the source under `src/sc_neurocore` and compares its
imports with this table:

| Source file | Imported constants |
|-------------|--------------------|
| `src/sc_neurocore/layers/fusion.py` | `LAYER_DEFAULT_LENGTH` |
| `src/sc_neurocore/layers/jax_dense_layer.py` | `LAYER_DEFAULT_LENGTH`, `LIF_DT`, `LIF_LAYER_NOISE_STD`, `LIF_RESISTANCE`, `LIF_TAU_MEM`, `LIF_V_RESET`, `LIF_V_REST`, `LIF_V_THRESHOLD` |
| `src/sc_neurocore/layers/memristive.py` | `MEMRISTIVE_STUCK_RATE`, `MEMRISTIVE_VARIABILITY` |
| `src/sc_neurocore/layers/recurrent.py` | `LAYER_DEFAULT_LENGTH`, `RESERVOIR_FEEDBACK_STRENGTH`, `RESERVOIR_INPUT_STRENGTH`, `RESERVOIR_SPECTRAL_RADIUS` |
| `src/sc_neurocore/layers/sc_conv_layer.py` | `LAYER_CONV_LENGTH` |
| `src/sc_neurocore/layers/sc_dense_layer.py` | `DENSE_LAYER_LENGTH`, `DENSE_Y_MAX`, `DENSE_Y_MIN`, `LIF_DT`, `LIF_LAYER_NOISE_STD`, `LIF_RESISTANCE`, `LIF_TAU_MEM`, `LIF_V_RESET`, `LIF_V_REST`, `LIF_V_THRESHOLD`, `NEURON_SEED_OFFSET` |
| `src/sc_neurocore/layers/sc_learning_layer.py` | `LAYER_DEFAULT_LENGTH`, `STDP_LEARNING_RATE`, `STDP_LTD_RATIO` |
| `src/sc_neurocore/layers/vectorized_layer.py` | `LAYER_DEFAULT_LENGTH` |
| `src/sc_neurocore/neurons/dendritic.py` | `DENDRITIC_THRESHOLD` |
| `src/sc_neurocore/neurons/fixed_point_lif.py` | `FP_DATA_WIDTH`, `FP_FRACTION`, `FP_LFSR_SEED`, `FP_LFSR_WIDTH`, `FP_REFRACTORY_PERIOD`, `FP_V_THRESHOLD` |
| `src/sc_neurocore/neurons/homeostatic_lif.py` | `HOMEOSTATIC_ADAPTATION_RATE`, `HOMEOSTATIC_TARGET_RATE`, `HOMEOSTATIC_THRESHOLD_CEILING_MULT`, `HOMEOSTATIC_THRESHOLD_FLOOR`, `HOMEOSTATIC_TRACE_DECAY` |
| `src/sc_neurocore/neurons/sc_izhikevich.py` | `IZH_A`, `IZH_B`, `IZH_C`, `IZH_D`, `IZH_SPIKE_THRESHOLD`, `LIF_DT` |
| `src/sc_neurocore/neurons/stochastic_lif.py` | `LIF_DT`, `LIF_NOISE_STD`, `LIF_REFRACTORY_PERIOD`, `LIF_RESISTANCE`, `LIF_TAU_MEM`, `LIF_V_RESET`, `LIF_V_REST`, `LIF_V_THRESHOLD` |
| `src/sc_neurocore/synapses/r_stdp.py` | `RSTDP_ANTI_HEBBIAN_SCALE`, `RSTDP_TRACE_DECAY`, `STDP_LTD_RATIO`, `STDP_WINDOW_SIZE` |
| `src/sc_neurocore/synapses/sc_synapse.py` | `SYNAPSE_DEFAULT_LENGTH`, `SYNAPSE_DEFAULT_WEIGHT` |
| `src/sc_neurocore/synapses/stochastic_stdp.py` | `STDP_LEARNING_RATE`, `STDP_LTD_RATIO`, `STDP_WINDOW_SIZE` |

Together they import all 44 names.

---

## 4. Tests

| Property | Test in `tests/test_constants.py` |
|----------|-----------------------------------|
| names, values and types of the 44 constants | `test_public_constant_ledger_matches_documented_values` |
| physical ranges | `test_dimensionless_constants_remain_in_physical_ranges` |
| the Q8.8 constants agree with each other | `test_fixed_point_q88_constants_are_self_consistent` |
| the imports of §3 | `test_source_import_map_matches_current_adoption_boundary` |

```bash
PYTHONPATH=src python3 -m pytest tests/test_constants.py -q
```

---

## 5. Known limits

### 5.1 The Rust engine has its own copies

The LIF neurons of the engine (`engine/src/neurons/`) contain their own copies of the
defaults (`tau_mem = 20.0`, `v_threshold = 1.0` and others). Both languages compare their
LIF defaults with one table, `engine/tests/lif_defaults.toml`. It holds the values of the
stochastic and of the fixed-point neuron and a short trajectory of each, so a change on one
side fails until the table and the other side follow:

```bash
python -m pytest tests/test_constants.py tests/test_lif_defaults.py
cargo test --locked --manifest-path engine/Cargo.toml --no-default-features --test lif_defaults
```

The other constants have no such comparison: whoever changes one of them here changes the
Rust source too.

### 5.2 `IZH_SPIKE_THRESHOLD` is a spike peak

`IZH_SPIKE_THRESHOLD = 30.0` mV is the peak at which a spike is detected, not a membrane
threshold that adapts.

---

## 6. References

All citations are inline in the source file and reproduced in §2 by
group. The primary references:

- Gerstner W., Kistler W. M. *Spiking Neuron Models* (2002)
- Izhikevich E. M. *IEEE TNN* 14(6):1569-1572 (2003)
- Turrigiano G. *Cold Spring Harb Perspect Biol* 4:a005736 (2012)
- Koch C. *Biophysics of Computation* (1999)
- Bi G., Poo M. *J Neurosci* 18(24):10464-10472 (1998)
- Izhikevich E. M. *Cerebral Cortex* 17(10):2443-2452 (2007)
- Jaeger H. *GMD Report* 148 (2001)
- Prezioso M. *et al.* *Nature* 521:61-64 (2015)

Internal:

- Fixed-point formats of the compiler: [`api/compiler.md`](compiler.md)

---

## 7. Auto-rendered API

::: sc_neurocore.constants
    options:
      show_root_heading: true
      show_source: true
