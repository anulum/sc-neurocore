# Tutorial 58: Continual Learning — Learn a New Task, Keep the Old One

A network that is trained on a second task usually forgets the first one. Elastic weight consolidation
(EWC) slows the change of the weights that the first task needs. This tutorial shows the forgetting on
two small tasks, prevents it, and says what the protection costs.

## Two tasks

Both tasks ask for a linear readout of eight inputs. In task A only the first four inputs are active;
in task B all of them, the first four weakly. The two tasks want different weights:

```python
import numpy as np

from sc_neurocore.continual import ContinualLearner

rng = np.random.default_rng(42)
NOISE = 0.1


def make_task(strength):
    """Return inputs of the given strengths and the noisy targets of a random readout."""
    wanted = rng.normal(size=(2, 8))
    inputs = rng.normal(size=(500, 8)) * strength
    return inputs, inputs @ wanted.T + NOISE * rng.normal(size=(500, 2))


task_a = make_task([1, 1, 1, 1, 0, 0, 0, 0])
task_b = make_task([0.3, 0.3, 0.3, 0.3, 1, 1, 1, 1])


def explained(weights, task):
    """Return the share of the variance of the targets that the readout explains."""
    inputs, targets = task
    return 1 - np.mean((targets - inputs @ weights.T) ** 2) / np.mean(targets**2)
```

## Train and forget

The learner holds the weights. The training is ordinary gradient descent, with the gradient of the
penalty added:

```python
def train(learner, task):
    """Follow the gradient of the task and of the penalty."""
    inputs, targets = task
    for _ in range(1000):
        weights = learner.weights[0]
        gradient = (inputs @ weights.T - targets).T @ inputs / len(inputs) / NOISE**2
        learner.update_weights([weights - 0.002 * (gradient + learner.ewc_gradient()[0])])


def show(text, learner):
    """Print how well the readout does both tasks."""
    print(f"{text:28} A {explained(learner.weights[0], task_a):5.2f}"
          f"   B {explained(learner.weights[0], task_b):5.2f}")


forgetful = ContinualLearner([np.zeros((2, 8))], layer_names=["readout"])
train(forgetful, task_a)
show("after A", forgetful)
train(forgetful, task_b)
show("after B without protection", forgetful)
```

```text
after A                      A  1.00   B -0.01
after B without protection   A -1.23   B  1.00
```

Nothing was protected yet, so the penalty was zero and task B took over all weights.

## Protect task A

At the end of task A, `compute_fisher` takes the gradient of the log-likelihood of every sample. The
mean of their squares is the diagonal of the Fisher information, and it says how much the task
depends on each weight:

```python
def sample_gradients(weights, task):
    """Return the gradient of the log-likelihood for each sample, one list entry per layer."""
    inputs, targets = task
    errors = (targets - inputs @ weights.T) / NOISE**2
    return [[np.outer(error, x)] for error, x in zip(errors, inputs)]


learner = ContinualLearner([np.zeros((2, 8))], layer_names=["readout"], ewc_lambda=1.0)
train(learner, task_a)
learner.compute_fisher(sample_gradients(learner.weights[0], task_a))
learner.register_task(accuracy=explained(learner.weights[0], task_a))

train(learner, task_b)
show("after B with protection", learner)
```

```text
after B with protection      A  0.98   B  0.92
```

The weights of the first four inputs stayed near task A, the other four were free and learnt task B.
Task B is a little worse than without protection, because it would have liked other weights for the
four weak inputs too. `ewc_lambda` sets the balance: with 1.0 a sample of the old task counts as much
as one of the new.

The penalty that was added to the loss of task B is

```text
L_EWC = lambda / 2 * sum_i F_i * (w_i - w*_i)^2
```

with `F_i` the Fisher information of weight `i` and `w*_i` its value at the end of task A.
`ewc_penalty()` returns it, for training code that works with the loss instead of the gradient.

## More tasks

Call `compute_fisher` again at the end of each task. The penalties add up in one importance and one
protected value per weight, so the memory does not grow with the number of tasks:

```python
learner.compute_fisher(sample_gradients(learner.weights[0], task_b))
learner.register_task(accuracy=explained(learner.weights[0], task_b))
print(learner.report().summary())
```

```text
Continual Learning Report: 2 tasks
  EWC lambda: 1.0
  Fisher diagonal: computed
  Plasticity configs: 1 layers
  Task 0: accuracy = 0.9960
  Task 1: accuracy = 0.9209
```

Each task leaves less room for the next one. A weight that all tasks need ends as a compromise.

## Start values for plasticity on the chip

`extract_plasticity_configs` suggests one set of values per layer for a local learning rule. It is a
rule of thumb: the learning rate follows the spread of the weights and the bounds their range. The
time constants and the target rate are fixed values, and the Fisher information is not used.

```python
for config in learner.extract_plasticity_configs():
    print(f"{config.layer_name}: {config.rule}, A+ {config.lr_potentiation:.3f}, "
          f"A- {config.lr_depression:.3f}, tau {config.tau_pre:.0f} ms")
```

```text
readout: stdp, A+ 0.050, A- 0.060, tau 20 ms
```

## References

- Kirkpatrick et al. (2017). "Overcoming catastrophic forgetting in neural networks." PNAS
  114(13):3521-3526. [arXiv:1612.00796](https://arxiv.org/abs/1612.00796)
- [API: Continual learning](../api/continual.md)
- [Tutorial 28](28_learning_rules.md), section 12: the same method in a layer of bitstream synapses
