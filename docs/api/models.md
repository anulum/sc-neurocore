# Models

Pre-built network architectures and model registry.

- `SCDigitClassifier` — Pre-configured SC network for MNIST digit classification. Architecture: Conv (28x28, 1ch->4ch, kernel 3, stride 2) + Vectorised dense + output.
- [`SCIzhikevichNeuron`](models/izhikevich.md) — maintained Izhikevich software neuron reference with explicit baseline/RK4 integrator paths, cross-language RK4 parity, and latest benchmark evidence.

The [model zoo](model_zoo.md) provides ten untrained network configurations.
For an example of inference with a trained network, see the
[MNIST checkpoint](../model_cards/mnist_conv.md).

| Config | Task |
|--------|------|
| Brunel balanced | E/I balance dynamics |
| Cortical column | Layered cortical model |
| CPG | Central pattern generator |
| Decision-making | 2-pool WTA |
| Working memory | Persistent activity |
| Visual cortex V1 | Orientation selectivity |
| MNIST classifier | Digit recognition |
| SHD classifier | Speech (Spiking Heidelberg Digits) |
| DVS gesture | Event camera gestures |
| Auditory | Sound processing |

```python
import numpy as np

from sc_neurocore.models import SCDigitClassifier

model = SCDigitClassifier()
image = np.zeros((28, 28), dtype=float)
image[4:24, 14] = 1.0
output = model.forward(image)
assert 0 <= output < 10
```

The example checks the range of the output. This classifier starts with
untrained weights, so a vertical line need not be classified as a one.

::: sc_neurocore.models.zoo
    options:
      show_root_heading: true
