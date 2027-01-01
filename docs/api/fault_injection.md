# `sc_neurocore.fault_injection` — Fault injection for bitstreams

## 1. Scope

The package measures how the value of a stochastic bitstream changes under faults: flipped
bits, bits stuck at 0 or 1, lost pulses and noise. It answers two questions:

- How large is the error of the encoded probability at a given bit error rate (BER)?
- Which reaction does the degradation policy recommend for a layer's bitstreams?

It works on bitstreams, not on a running network, a netlist or a device. Its results are
estimates from a random generator: they are no radiation test and no safety certificate.

## 2. Public API surface

The package re-exports the injector, the Monte-Carlo benchmark, the degradation
policy and the resilience mode, among them:

```python
import numpy as np

from sc_neurocore.fault_injection import (
    FaultModel,             # enum: BIT_FLIP / STUCK_AT_0 / STUCK_AT_1 / GAUSSIAN_NOISE / DROPOUT
    RadiationProfile,       # dataclass: name + BER preset + description
    FaultInjectionResult,   # dataclass: counts of one injection
    ResilienceReport,       # dataclass: error statistics of a run
    FaultInjector,          # applies one fault model to a bitstream
    ResilienceBenchmark,    # random bitstreams with faults, one BER or a sweep
    GracefulDegradationPolicy,
    FaultInjectionResilienceMode,
    ResilienceModeConfig,
)
```

`sc_neurocore.fault_injection.__all__` lists the complete surface.

## 3. Fault models

| Enum value | Physical mechanism it stands for | What `inject` does |
|---|---|---|
| `BIT_FLIP` | an ion flips a memory cell | inverts each bit with probability `ber` |
| `STUCK_AT_0` | a latch-up holds a cell at 0 | sets each bit to 0 with probability `ber` |
| `STUCK_AT_1` | a latch-up holds a cell at 1 | sets each bit to 1 with probability `ber` |
| `DROPOUT` | a pulse is lost | the same operation as `STUCK_AT_0` |
| `GAUSSIAN_NOISE` | analogue noise before the threshold | adds normal noise with standard deviation `noise_std` and thresholds at 0.5 |

`GAUSSIAN_NOISE` has no bit error rate: its strength is `noise_std`, a finite value of at least 0.
Without `noise_std` it still reads `ber` as the standard deviation, as releases before 5.0.0 did,
and gives a `DeprecationWarning`. The BER of a radiation profile is far too small for that and
changes nothing on a binary stream.

## 4. Radiation profiles

Four presets hold a BER each. The values are round numbers in the order of harshness, not
rates measured or calculated for an orbit:

| Profile | BER per injected bit | Environment it stands for |
|---|---:|---|
| `RadiationProfile.terrestrial()` | 1 × 10⁻¹⁰ | sea level |
| `RadiationProfile.leo()` | 1 × 10⁻⁷ | low Earth orbit |
| `RadiationProfile.geo()` | 5 × 10⁻⁶ | geostationary orbit |
| `RadiationProfile.deep_space()` | 1 × 10⁻⁴ | interplanetary space |

For an assessment replace them with rates for your orbit, shielding, process and scrubbing
interval.

Custom profiles are constructed directly:

```python
custom = RadiationProfile(
    name="my-orbit",
    ber=2e-8,                       # your own rate
    description="rate from the mission's transport analysis",
)
```

## 5. Injection

`FaultInjector(seed=42).inject(bitstream, model, ber, noise_std=None)` takes a one-dimensional array and
returns a changed copy and the number of bits affected. The input stays as it was. For the
stuck-at models and `DROPOUT` the count holds only the bits that really changed.
`noise_std` together with a discrete model, or with a BER, raises `ValueError`.
`inject_at_positions(bitstream, positions)` flips the named bits.

An empty or two-dimensional array, a BER outside `[0, 1]` and, for the four discrete models,
values other than 0 and 1 raise `ValueError`.

`ResilienceBenchmark` generates random bitstreams of one probability, injects faults and
returns a `ResilienceReport`; `sweep_ber` repeats that for a list of BER values:

```python
bench = ResilienceBenchmark(seed=42)
report = bench.run(
    fault_model=FaultModel.BIT_FLIP,
    ber=RadiationProfile.leo().ber,
    bitstream_length=4096,
    probability=0.5,
    num_trials=1000,
)
print(report.mean_error)
```

`FaultInjectionResilienceMode` runs seeded trials directly on a layer's
existing binary SC bitstreams and combines the drift statistics with
`GracefulDegradationPolicy`:

```python
mode = FaultInjectionResilienceMode(
    ResilienceModeConfig(
        layer_id="encoder.l0",
        radiation_profile=RadiationProfile.leo(),
        num_trials=256,
        seed=17,
    )
)
bitstreams = np.random.default_rng(3).integers(0, 2, size=(8, 1024), dtype=np.uint8)
report = mode.run(bitstreams)  # shape: (neurons, bits), values 0/1
print(report.recommended_action.value)
```

For a layer with eight neurons and 64 bits per neuron, a complete bit
flip changes 512 bits. The observation reports `affected_bits = 512`,
`affected_ratio = 1.0` and `bitstream_length = 64`. The default replay
multiplier of four gives 256 bits per neuron. Changing the number of
neurons changes the total number of bits but leaves the width of each
stream alone.

## 6. Kernels in other languages

The five fault models also exist as Rust, Julia, Go and Mojo kernels. `FaultInjector` always
runs in Python; the kernels are called by `benchmarks/bench_fault_injection.py`, which
compares them.

Kernel sources:

| Backend | Entry point | Source |
|---|---|---|
| Python | `FaultInjector.inject` | `src/sc_neurocore/fault_injection/fault_injection.py` |
| Rust | `py_inject_{model}_u8` | `engine/src/fault.rs` + `engine/src/lib.rs` |
| Julia | `FaultInjectionAccel.inject_{model}` | `src/sc_neurocore/accel/julia/fault_injection/fault_injection.jl` |
| Go | `inject_{model}_c` | `src/sc_neurocore/accel/go/fault_injection/fault.go` |
| Mojo | `inject_{model}_c` | `src/sc_neurocore/accel/mojo/fault_injection/fault.mojo` |

Each language has a generator of its own, so equal seeds do not give equal faults. The
benchmark checks that the number of changed bits lies within 4σ of its binomial expectation on
a stream of 1 Mbit. `GAUSSIAN_NOISE` changes a bit when the noise carries it over the threshold,
half a unit away; at σ = 0.5 these are 15.87 % of the bits.

## 7. Speed of the kernels

Median wall time of 5 calls on a stream of 1 Mbit, BER 1e-3, Gaussian σ = 0.5, with
Python 3.12.3 and NumPy 2.2.6. The record is
`benchmarks/results/bench_fault_injection.json`. It dates from 17 April 2026, and no newer
one is stored. `FaultInjector.inject` has changed since then and now checks every stream, so
the Python column and the factors in the last column describe the version of April, not the
present one:

| Fault model | Python | Rust | Julia | Go | Mojo | Fastest |
|---|---:|---:|---:|---:|---:|:---|
| `BIT_FLIP` | 3.52 ms | 1.51 ms | 2.74 ms | 6.64 ms | **1.28 ms** | Mojo 2.7× |
| `STUCK_AT_0` | 7.98 ms | 1.58 ms | 2.54 ms | 5.08 ms | **1.05 ms** | Mojo 7.6× |
| `STUCK_AT_1` | 3.78 ms | 1.44 ms | 2.00 ms | 6.10 ms | **0.98 ms** | Mojo 3.9× |
| `DROPOUT` | 7.86 ms | 1.36 ms | 2.58 ms | 5.10 ms | **0.96 ms** | Mojo 8.2× |
| `GAUSSIAN_NOISE` | 22.12 ms | 4.48 ms | **3.88 ms** | 11.94 ms | 19.54 ms | Julia 5.7× |

Repeat the measurement with:

```bash
PYTHONPATH=src python benchmarks/bench_fault_injection.py \
    --json benchmarks/results/bench_fault_injection.json
```

`ResilienceBenchmark.run()` is not measured.

## 8. Tests

| Files | What they cover |
|---|---|
| `tests/test_fault_injection/test_fault_injection_*.py` | the fault models, the profiles, the benchmark, the public surface and refused arguments |
| `tests/test_fault_injection_module_*.py` | the data classes, injection at positions, seeds and the sweep |
| `tests/test_fault_injection/test_resilience_mode*.py` | configuration, reports and repeatability of the resilience mode |
| `tests/test_fault_injection/test_resilience_policy*.py` | the thresholds of the policy and its recommended actions |

## 9. Known limits

### 9.1 No correlated faults

Every bit fails on its own. One ion can upset several neighbouring cells; the injector
has no model of such bursts.

### 9.2 No persistence and no recovery

A stuck bit exists only in the array that `inject` returns. The package has no model of
time: neither of a fault that stays until a reset nor of the recovery after it.

## 10. References

- IEC 61508-2 (Ed 2.0): Functional safety — Requirements for
  E/E/PE safety-related systems. Geneva: IEC.
- IEC 62396 (Ed 2.0): Process management for avionics —
  Atmospheric radiation effects. Geneva: IEC.
- ECSS-Q-ST-60-15C: Space product assurance — Radiation hardness
  assurance — EEE components. Noordwijk: ESA.
- JEDEC JESD89A: Measurement and reporting of alpha particle and
  terrestrial cosmic ray-induced soft errors in semiconductor
  devices. Arlington VA: JEDEC.
- Petersen, E. (2011). *Single Event Effects in Aerospace*.
  IEEE Press.
