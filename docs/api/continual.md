# Continual Learning — Elastic Weight Consolidation

`ContinualLearner` keeps a network's weights and the penalty that protects its earlier tasks (elastic weight consolidation, Kirkpatrick et al. 2017). You train the network yourself, with any optimiser, and add the penalty or its gradient.

## Steps

1. Train task A.
2. `compute_fisher(gradients)` with the gradient of the log-likelihood of each sample. The mean of their squares, the diagonal of the Fisher information, says how much task A depends on each weight.
3. Train task B on its own loss plus `ewc_penalty()`, `λ/2 · Σ F_i (w_i − w*_i)²`; its gradient is `ewc_gradient()`.
4. Call `compute_fisher` again after task B. The penalties add up, so A stays protected.

## Components

- **`ContinualLearner`**

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `weights` | (required) | Weight matrix of each layer |
| `layer_names` | numbered | Name of each layer |
| `ewc_lambda` | 1000.0 | Weight of the penalty |
| `plasticity_rule` | "stdp" | Plasticity rule on the chip |

- `compute_fisher(gradients_per_sample)` protects the present weights
- `ewc_penalty()` and `ewc_gradient()` give the penalty and its gradient for each layer
- `update_weights(new_weights)` replaces the weights after a step of the training
- `register_task(accuracy)` and `report()` keep the accuracies for a `ContinualReport`
- `extract_plasticity_configs()` suggests one `PlasticityConfig` per layer. This is a rule of thumb from the spread and range of the weights, not a result of the training: time constants and the target rate are fixed values

## Usage

```python
import numpy as np
from sc_neurocore.continual import ContinualLearner

learner = ContinualLearner([np.array([[1.0, 2.0]])], ewc_lambda=1.0)
learner.compute_fisher([[np.array([[3.0, 0.0]])]])  # task A needs only the first weight
learner.update_weights([np.array([[1.5, 7.0]])])
print(learner.ewc_penalty(), learner.ewc_gradient()[0])
```

```text
1.125 [[4.5 0. ]]
```

**Reference:** Kirkpatrick et al. 2017 — "Overcoming catastrophic forgetting in neural networks" (EWC).

See [Tutorial 58: Continual Learning](../tutorials/58_continual_learning.md).

::: sc_neurocore.continual
    options:
      show_root_heading: true
