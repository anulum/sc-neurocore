# Audio

Audio entrainment pipeline: adaptive session engine, entrainment verification scoring (EVS),
SSGF-based geometry-to-audio mapping, and per-user profile persistence.

The package facade is the stable import path for application code:

```python
from sc_neurocore.audio import (
    AdaptiveAudioEngine,
    EVSEngine,
    EVSSnapshot,
    SSGFEngine,
    UserProfile,
)
```

`tests/test_audio_package_api.py` locks the package-level exports and verifies
that an imported `SSGFEngine` can advance one step and produce the documented
audio mapping keys.

## Adaptive Engine

`AdaptiveAudioEngine` is the public closed-loop controller for adaptive audio
sessions. Each `EVSSnapshot` advances one controller tick, updates the session
phase, adjusts the `SSGFEngine` configuration when feedback trends change, runs
one geometry step, and returns the current audio mapping.

The controller exposes three stable session phases:

- `discovery`: sweeps the target frequency and keeps geometry parameters in an
  exploratory range.
- `lock_on`: responds to EVS decline or improvement by adjusting geometry
  coupling and learning rate.
- `deepening`: increases field pressure and geometry coupling while reducing
  the learning rate for stability.

`AdaptiveSessionReport` summarises total ticks, EVS statistics, verified
percentage, phase durations, adaptation count, and the final audio mapping in a
JSON-compatible dictionary.

::: sc_neurocore.audio.adaptive_engine

## EVS Engine

`EVSEngine` verifies whether an audio session is tracking its target band by
combining target-band power increase, spectral peak alignment, band dominance,
and recent score stability. Focused EVS contract tests cover baseline gating,
finite target validation, tiny-window fail-closed FFT behaviour, zero-baseline
relative-increase handling, score-history copying, snapshot serialisation, and
reset semantics.

*Correction, 26 December 2026.* In releases up to 4.3.0 the power of a band was the mean
over its frequencies. The band dominance was therefore no share of the total power, and
a baseline shorter than the window of the engine always counted as a full increase. The
powers are mean squares of the signal now, so scores and stored baseline powers of an
earlier release are not comparable with new ones.

::: sc_neurocore.audio.evs_engine

## SSGF Engine

Each `outer_step()` runs a cycle of Kuramoto steps and then moves the latent vector `z` down
the gradient of the cost that this cycle reached: `1 - R`, with `R` the coherence of the
phases, and 0.01 times the mean square of the weights. The gradient is carried back through
all steps of the cycle, so the geometry follows its own effect on the coherence.

With the default settings this effect is too small to see. A cycle lasts 10 ms and the
learning rate is 0.01: within 2,000 steps the latent vector of length 1.05 moves by 0.008, and
the mean coherence is 0.730 with learning and without. Longer cycles and a higher rate let it
act: 16 oscillators with `dt=0.01`, `micro_steps=20`, `sigma_g=0.05` and `lr_z=20.0` reach a
mean coherence that is more than 0.05 higher than without learning.

*Correction, 28 December 2026.* In releases up to 4.3.0 the gradient held only the term of the
weights, because the coherence was not measured again for a changed geometry. The geometry did
not follow the oscillators at any setting.

`get_audio_mapping()` gives `binaural_hz` as the mean turning rate of the second oscillator
during the last outer step, limited to 0.5 to 40 Hz. This oscillator turns at 40 Hz of its own.
Coupling and noise move the rate by about half a hertz to both sides, so with the default
settings the value lies between 39.5 and 40 Hz and stands at the upper limit in about half of
the steps.

*Correction, 28 December 2026.* In releases up to 4.3.0 the change of the phase over a whole
cycle was divided by the time of one integration step and not converted to hertz. With the
default settings `binaural_hz` was 40.0 in every step.

::: sc_neurocore.audio.ssgf_engine

## User Profile

`UserProfile` persists chronotype defaults, preferred target frequency,
per-band baseline powers, SSGF cost weights, and sensitivity multipliers as a
JSON-compatible profile dictionary. Focused contract tests cover explicit target
overrides, high-EVS target adoption and smoothing, baseline band-power updates,
and package-facade exports.

::: sc_neurocore.audio.user_profile
