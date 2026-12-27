# Fault Resilience

Damage copies of the weight matrices of a network, test it each time and see how much of its accuracy is left. The suite
needs the weights and a function that returns the accuracy for them; it needs no hardware.

## Faults

| `FaultType` | A damaged weight | Example in hardware |
|-------------|------------------|---------------------|
| `STUCK_AT_ZERO` | reads 0 | a memory cell that lost its value |
| `STUCK_AT_ONE` | reads the largest number of its memory | a cell that always conducts, a stream that is always 1 |
| `WEIGHT_BIT_FLIP` | has one other bit | radiation in a memory |
| `DEAD_SYNAPSE` | reads 0, as with `STUCK_AT_ZERO` | a broken connection |
| `NOISY_MEMBRANE` | has Gaussian noise added; the membrane itself is not touched | drift of an analogue weight |
| `BITSTREAM_BIAS` | moves towards 0.5, for weights that are probabilities | a worn source of random bits |

`rate` is the chance of each weight to be damaged. The memory has `bits` for each weight and holds numbers up to
`largest`; both belong to the suite.

## Usage

```python
import numpy as np
from sc_neurocore.resilience import FaultModel, FaultResilienceSuite, FaultType

rng = np.random.default_rng(0)
weights = [rng.normal(size=(10, 32))]
inputs = rng.random((200, 32))
labels = (inputs @ weights[0].T).argmax(axis=1)


def accuracy(damaged):
    return float(np.mean((inputs @ damaged[0].T).argmax(axis=1) == labels))


suite = FaultResilienceSuite(accuracy, weights, bits=8)

result = suite.run_single(FaultModel(FaultType.STUCK_AT_ZERO, rate=0.1))
print(f"10% of the weights at 0: {result.degradation:.0%} of the accuracy lost")

report = suite.sweep(FaultType.WEIGHT_BIT_FLIP, rates=[0.01, 0.05, 0.2], seeds=range(5))
for rate, lost in report.degradation_curve(FaultType.WEIGHT_BIT_FLIP):
    print(f"{rate:.0%} of the weights with a flipped bit: {lost:.0%} lost")

print("weakest layer:", suite.full_audit().most_vulnerable_layer())
```

```text
10% of the weights at 0: 14% of the accuracy lost
1% of the weights with a flipped bit: 0% lost
5% of the weights with a flipped bit: 5% lost
20% of the weights with a flipped bit: 36% lost
weakest layer: 0
```

See [Tutorial 63: Fault Resilience](../tutorials/63_fault_resilience.md).

::: sc_neurocore.resilience
    options:
      show_root_heading: true
      members:
        - FaultResilienceSuite
        - FaultModel
        - FaultType
        - FaultResult
        - ResilienceReport
