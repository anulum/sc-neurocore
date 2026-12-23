<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — Model card of the initial weights in the model zoo
-->

# Initial Weights of the Model Zoo

Three files of random initial weights. **They are not trained**, although the function that loads them is called
`load_pretrained`.

| File | SHA-256 |
|---|---|
| `src/sc_neurocore/model_zoo/weights/mnist_784_128_10.npz` | `e6ca76b51bbfa10dfa93d584894e78edfc1bc11875f3e3ae46afbbd651c63857` |
| `src/sc_neurocore/model_zoo/weights/shd_700_256_20.npz` | `9532d1c4b42f9df65b24a279d746261eb99fd59ac1a93b8f3c732f9100c2fc5b` |
| `src/sc_neurocore/model_zoo/weights/dvs_256_256_11.npz` | `88756021d86cc1d2dcaa2d898ceda162cb8ef3df7af2b6680453e5fc55d68ace` |

## Model

One matrix for each connection of `mnist_classifier`, `shd_speech_classifier` and `dvs_gesture_classifier`. The names say
which data set has inputs and classes of that number, not where the weights come from.

## Training

None. Each matrix was drawn once from a uniform distribution within ±0.5 · √(6 / (inputs + outputs)). The program and the
seed that drew them were not kept.

## Measured Results

There is no accuracy to state. The test suite holds that every matrix still has the distribution above.

## Limits

- The three networks do not classify anything with these weights.
- Use the files as a fixed starting point that is the same on every machine, not as a baseline for a trained network.

## Use

```python
from sc_neurocore.model_zoo import load_pretrained

network = load_pretrained("mnist")
print([(projection.source.n, projection.target.n) for projection in network.projections])
```

```text
[(784, 128), (128, 10)]
```

## Licence and Data

The files are under AGPL-3.0-or-later with a commercial licence on request; see
[Licensing](../development/licensing.md). No data set was used.
