<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — Interfaces and CCW audio controls
-->

# Interfaces

Use a source checkout for the brain-computer interfaces, CCW audio bridge
and dynamic vision sensor input. The standard wheel omits this research package.

## BCI

::: sc_neurocore.interfaces.bci

## Closed-Loop BCI HIL

::: sc_neurocore.interfaces.bci_closed_loop

::: sc_neurocore.interfaces.bci_hil_manifest

`build_bci_hil_reference_manifest()` exposes deterministic reference
manifests for `pynq_shd` and `probe_384ch`. Both use the
`ClosedLoopBCITemplate` path:

```text
raw waveform window
  -> WaveformCodec compression
  -> threshold spike raster
  -> AER payload generation
  -> rate decoder
  -> feedback frame
  -> DeviceTelemetry summary
```

The `pynq_shd` profile uses the repository's documented SHD topology
(`700 -> 256 -> 20`) as the reference model shape and defaults to the
in-process implant emulator. Physical PYNQ use still requires the external
bitstream and an explicit hardware feedback sink.

## CCW Bridge

Pass the dictionary from `get_global_metrics(layers)` to
`CCWBridge.scpn_metrics_to_ccw`. A descriptive key takes precedence over
the short layer name if both occur. Each control uses the mean *m* of its
last ten observations, or all observations so far if fewer. An absent
layer contributes no value and its control takes the default for this call.

| Layer | Descriptive key | Control | Value |
| --- | --- | --- | --- |
| `l1` | `l1_quantum_coherence` | `modulation_depth` | 0.3 + 0.5 × *m* |
| `l2` | `l2_neurochemical_activity` | `carrier_blend` | *m* |
| `l4` | `l4_cellular_sync` | `binaural_offset` | (4 + 36 × *m*) Hz |
| `l5` | `l5_organismal_coherence` | `amplitude` | 0.3 + 0.7 × *m* |
| `l6` | `l6_planetary_coherence` | `schumann_blend` | *m* |
| `l7` | `l7_symbolic_health` | `sacred_geometry_intensity` | *m* |

For a nested result of `run_integrated_step`, call `generate_ccw_metadata`.
It keeps the original field names in `scpn_metrics`, prefixed by the
layer. The short forms `l1_coherence` and `l4_synchronization` drive depth
and offset. A single step also provides `l6_planetary_coherence` and
`l7_symbolic_health`. The two other controls take their defaults unless
the caller supplies the corresponding scalars. The bridge does not infer
them from arrays. To reproduce smoothed controls, start with a fresh
bridge and pass each `scpn_metrics` dictionary to `scpn_metrics_to_ccw`
in the original order.

The local stereo generator applies the amplitude and modulation depth to
both channels. It adds the offset to the carrier frequency on the right.
The two blend values and the geometry intensity travel in the dictionary
for the application. Changing them alone leaves the local samples unchanged.

::: sc_neurocore.interfaces.ccw_bridge

## DVS Input

::: sc_neurocore.interfaces.dvs_input

`DVSInputLayer` validates sensor dimensions, decay constants, AER event
addresses, event timestamps, polarities, and generated bitstream lengths before
mutating the event-density surface. Rejected event batches leave
`surface` and `last_update_time` unchanged. Empty batches return the current
probability frame without exposing mutable internal state.

Event coordinates outside the configured frame are ignored as sparse
out-of-field sensor noise, but malformed coordinate types are rejected. Valid
events are integrated in timestamp order, decayed by `decay_tau`, converted
through `tanh(surface)`, and exposed as `[0, 1]` probabilities for stochastic
bitstream generation.

The Rust safety mirror (`accel/rust/safety/dvs_input.rs`), Julia validation
mirror (`accel/julia/interfaces/dvs_input.jl`), and Mojo FFI validation shim
(`accel/mojo/kernels/dvs_input.mojo`) enforce the same geometry, decay,
timestamp, polarity, and bitstream-length boundaries. The Python benchmark in
`benchmarks/benchmark_advanced_modules.py` uses monotonic precomputed DVS event
batches so the measured path respects the same layer-clock contract.

## Supply a Signal

In a source checkout, pass one row per channel to `BCIEncoder.encode`.
The encoder averages the samples within each row before rate coding. It
returns one row per time step and one column per channel.

```python
import numpy as np

from sc_neurocore.interfaces import BCIEncoder

window = np.array([[0.0, 0.0], [0.2, 0.8], [1.0, 1.0]])
spikes = BCIEncoder(n_channels=3).encode(window, T=64)
assert spikes.shape == (64, 3)
assert spikes[:, 0].sum() == 0
assert spikes[:, 2].sum() == 64
```

An application using Lab Streaming Layer must open and read its own inlet.
Check channel order, sample count and timestamps at acquisition. Transpose
a sample-major window before encoding it. Applications using ROS 2 must
publish commands through their own node. The offline example
`python -m sc_neurocore.experiments.agent_synergy_demo` computes channel
means from a known ramp and sends no commands.
