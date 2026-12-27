# Homeostasis

Homeostatic regulation: thresholds that follow the activity of a population, and a sleep phase for its weights.

`NetworkRegulator` moves the thresholds of a population towards a target firing rate and lowers the learning rate
when few neurons do all the work. The band around the target, the size of a step, the lowest threshold and the
allowed spread are yours to choose. The regulator rejects malformed scalar and array
inputs before changing thresholds or learning rates, including bool aliases,
empty rate vectors, non-finite values, non-numeric arrays, and invalid
sleep-consolidation seeds.

- Threshold adaptation: overactive populations raise thresholds; quiet
  populations lower them, down to `min_threshold`.
- Learning-rate scaling: when the standard deviation of the rates exceeds `max_spread` times their mean, the
  learning rate is multiplied by `lr_scale_factor`.
- Sleep consolidation: every weight is drawn towards a target size by the power
  law of Massey et al. (2026), with optional noise.

```python
from sc_neurocore.homeostasis import NetworkRegulator, SleepConsolidation
```

See [Tutorial 68: Homeostasis](../tutorials/68_homeostasis.md).

::: sc_neurocore.homeostasis
    options:
      show_root_heading: true
