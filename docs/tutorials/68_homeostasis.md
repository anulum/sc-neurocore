# Tutorial 68: Homeostatic Network Regulation

Self-stabilising SNNs that maintain healthy activity levels without
manual tuning. Homeostasis adjusts thresholds and the learning rate to
keep firing rates in a target range, even as inputs change or the network
learns new tasks; a sleep phase keeps the weights in range.

The regulator provides bounded feedback for training or deployment loops.

## Why Homeostasis

Without regulation, SNNs are fragile:

- Too much excitation → runaway activity → epileptic-like seizures
- Too much inhibition → network goes silent → no computation
- Training changes weights → activity drifts → performance degrades

Biological neural circuits solve this with homeostatic plasticity:
negative feedback loops that stabilise activity over hours to days.

## Network Regulator

```python
import numpy as np
from sc_neurocore.homeostasis import NetworkRegulator

reg = NetworkRegulator(
    target_rate=0.1,       # target: 10% of neurons active per timestep
    rate_tolerance=0.5,    # acceptable population-rate band around target
    threshold_step=0.01,   # how much to adjust thresholds per step
    lr_scale_factor=0.95,  # high variance multiplies LR by this factor
)

# Simulated network state
rng = np.random.default_rng(42)
n_neurons = 128
firing_rates = rng.random(n_neurons).astype(np.float32) * 0.2 + 0.16
thresholds = np.ones(n_neurons, dtype=np.float32)
learning_rate = 0.001
model_weights = [rng.standard_normal((64, 128)).astype(np.float32) * 0.1]

# One regulation step
new_thresholds, new_lr, metrics = reg.regulate(
    firing_rates, thresholds, learning_rate, weights=model_weights,
)

print(metrics.summary())
# Network Stability: UNSTABLE
#   Mean firing rate: 0.2578
#   Rate variance: 0.0030
#   E/I ratio: 1.00
#   Weight norm: 9.0837
#   Adjustments: thresholds +0.010
```

### How It Works

Three regulation mechanisms, matching biology:

1. **Threshold homeostasis:** Populations above the target band get higher
   thresholds. Populations below the target band get lower thresholds.

   ```text
   thresholds += threshold_step        # overactive population
   thresholds -= threshold_step        # quiet population
   ```

2. **Learning rate scaling:** If the network is unstable (high rate
   variance), the learning rate is reduced to slow weight changes.

3. **Weight monitoring:** Optional weight matrices are validated and summarised
   as a mean norm in the returned metrics. Direct synaptic scaling lives in the
   sleep-consolidation path below.

## Sleep Consolidation

After a long phase of learning some weights are far too large. The synaptic homeostasis
hypothesis (Tononi & Cirelli 2003) says that sleep scales them back. `SleepConsolidation` does it with
the power law of Massey et al. (2026): every weight goes a part of the way to a target size.

```python
import numpy as np
from sc_neurocore.homeostasis import SleepConsolidation

sleep = SleepConsolidation(
    decay_exponent=0.9,       # 1 changes nothing, 0 gives every weight the target size
    noise_amplitude=0.0,      # standard deviation of noise added to the weights
    duration_fraction=0.1,    # share of the epochs that end with a sleep phase
    target_weight=0.2,        # size to which the weights are drawn
)

weights = [np.array([0.02, 0.2, 2.0, -2.0])]
for epoch in range(31):
    # train_one_epoch(model, data) comes here
    if sleep.should_sleep(epoch, total_epochs=31):
        weights = sleep.apply(weights, seed=epoch)
        print(f"after epoch {epoch}: {np.round(weights[0], 3)}")
```

```text
after epoch 10: [ 0.025  0.2    1.589 -1.589]
after epoch 20: [ 0.031  0.2    1.291 -1.291]
after epoch 30: [ 0.037  0.2    1.072 -1.072]
```

Large weights shrink, small ones grow, and their order and signs stay:

```text
w_new = sign(w) * target_weight * (|w| / target_weight)^decay_exponent + noise
```

### Sleep Schedule

`duration_fraction` sets how often the network sleeps, not how strongly:

```text
interval = max(1, int(1.0 / duration_fraction))
```

With `duration_fraction=0.1` a sleep phase follows the epochs 10, 20, 30 and so on. In the paper the
network also runs during the sleep, driven by noise alone, and may go on learning. That needs the
network itself and is not part of `apply`.

## Integration with Training

```python
from sc_neurocore.training import SpikingNet, train_epoch, auto_device
from sc_neurocore.training.utils import SpikeMonitor
from sc_neurocore.homeostasis import NetworkRegulator

device = auto_device()
model = SpikingNet(n_input=784, n_hidden=128, n_output=10).to(device)
monitor = SpikeMonitor(model)
reg = NetworkRegulator(target_rate=0.1)

for epoch in range(50):
    train_epoch(model, train_loader, optimizer, n_timesteps=25, device=device)

    # Measure firing rates
    rates = {}
    for name in monitor.layer_names:
        raster = monitor.get(name)
        if raster is not None:
            rates[name] = raster.float().mean(dim=(0, 1)).cpu().numpy()
    monitor.reset()

    # Regulate thresholds based on measured rates
    # (adjust model thresholds directly)
```

## When to Use

| Scenario | Regulation Type |
|----------|----------------|
| Activity drift during training | Threshold homeostasis |
| Continual learning (new tasks) | Threshold + LR scaling |
| Post-deployment adaptation | Threshold homeostasis (on-chip) |
| Long training runs (>100 epochs) | Sleep consolidation |
| Network pruning aftermath | Synaptic scaling (restore activity) |

## FPGA Deployment

Homeostatic regulation runs on-chip as a simple feedback loop:

```text
Per neuron, every N timesteps:
  if firing_rate > target + margin:
    threshold += step
  elif firing_rate < target - margin:
    threshold -= step
```

Cost: 1 counter + 1 comparator + 1 adder per neuron. On iCE40, this
adds ~2 LUTs per neuron.

## References

- Turrigiano (2008). "The Self-Tuning Neuron: Synaptic Scaling of
  Excitatory Synapses." Cell 135(3):422-435.
- Tononi & Cirelli (2003). "Sleep and synaptic homeostasis: a
  hypothesis." Brain Research Bulletin 62(2):143-150.
- Massey, Hubin, Nichele & Sæbø (2026). "Sleep-Based Homeostatic Regularization for Stabilizing
  Spike-Timing-Dependent Plasticity in Recurrent Spiking Neural Networks." arXiv:2601.08447.
- Zenke & Gerstner (2017). "Continual Learning Through Synaptic
  Intelligence." ICML 2017.
