# Tutorial 62: Noise on Spikes and Its Privacy Cost

Flip single spikes at random so that the result does not show for certain what any one of them was.
This tutorial shows the noise, what its ε covers, how costs add up, and a simple test for leaks.

## What ε covers here

Two spike rasters that differ in one entry give any noisy output with probabilities whose ratio is at
most e^ε. Rasters that differ in k entries have the ratio e^(k·ε).

| Question | Answer |
|----------|--------|
| Was there a spike of neuron 5 at step 20? | Stays uncertain, within the ratio e^ε |
| Was this recording of 100 steps and 64 neurons in the data? | Costs up to 6,400·ε, which protects nothing at the usual values |
| Can a model trained on noisy rasters leak them? | It can leak no more than the noisy rasters do |

To protect whole recordings or persons, the noise must be calibrated to a whole recording. This module
does not do that.

## Put noise on a raster

```python
import numpy as np
from sc_neurocore.privacy import PrivacyAccountant, SpikeLevelDP

rng = np.random.default_rng(42)

dp = SpikeLevelDP(
    epsilon=1.0,  # smaller values change more entries
    mechanism="randomized_response",
    seed=None,  # noise that nobody can repeat
)

raw_spikes = (rng.random((100, 64)) < 0.1).astype(np.int8)
noisy_spikes = dp.privatize(raw_spikes)

print(f"Spikes before: {raw_spikes.sum()}")
print(f"Spikes after:  {noisy_spikes.sum()}")
print(f"Changed:       {(raw_spikes != noisy_spikes).sum()}")
```

The default `seed=42` repeats the same noise in every run. That is right for tests. For real data use
`seed=None`: whoever knows the seed can draw the noise again and take it away.

### How randomised response works

Each entry is flipped with probability p = 1/(1 + e^ε): a spike may vanish, and a silent step may get
one.

| ε | Entries flipped |
|---|-----------------|
| 0.1 | 47.5 % |
| 1.0 | 26.9 % |
| 10.0 | 0.0045 % |

Rasters are sparse, so at ε = 1 most spikes of the result are noise. Measure on your own data what
that does to your model.

The other mechanism, `"subsampling"`, only drops spikes. A spike that comes through proves that there
was one, so it has no finite ε, and `per_step_epsilon` is infinite.

## Add up the cost

Each time you release a new noisy version of the same raster, the costs add up:

```python
accountant = PrivacyAccountant(target_epsilon=10.0)

for release in range(100):
    noisy_spikes = dp.privatize(raw_spikes)
    accountant.record_step(dp.per_step_epsilon)
    if accountant.budget_exhausted:
        break

print(accountant.summary())
# Privacy: epsilon=10.0000/10.0 (10 steps), delta=1e-05
```

Using one noisy raster many times costs nothing more. Training for 100 epochs on the same
`noisy_spikes` costs ε once.

## Test for leaks

`MembershipAudit` tries one simple attack: it calls a sample a member of the training data when the
output of the model is larger than the midpoint of both groups.

```python
from sc_neurocore.privacy import MembershipAudit

weights = rng.random((64, 10))


def model(spikes):
    """Stand for your network: firing rates through one weight matrix."""
    return spikes.mean(axis=0) @ weights


training = [(rng.random((100, 64)) < 0.1).astype(np.int8) for _ in range(50)]
holdout = [(rng.random((100, 64)) < 0.1).astype(np.int8) for _ in range(50)]

result = MembershipAudit(run_fn=model).audit(training, holdout)
print(f"Accuracy of the attack: {result['accuracy']:.0%}")
print(f"Above 60 %: {result['vulnerable']}")
```

An accuracy near 50 % means that this attack guesses. It does not show that the model is safe: a
stronger attack may succeed.

## References

- C. Dwork and A. Roth, "The Algorithmic Foundations of Differential Privacy", 2014.
- J. Wang, D. Zhao, G. Shen, Q. Zhang and Y. Zeng, "DPSNN: A Differentially Private Spiking Neural
  Network with Temporal Enhanced Pooling", arXiv:2205.12718. It adds the noise to the gradients in
  training and so protects samples, which this module does not.
