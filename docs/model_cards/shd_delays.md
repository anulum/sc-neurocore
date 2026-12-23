<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — Model card of the delay networks for spoken digits
-->

# Delay Networks for Spoken Digits

Six states of a small spiking network with learned delays that recognises spoken digits. They come from two training
runs that differ only in the seed.

| File | SHA-256 |
|---|---|
| `results/vertex/director_ai_tim_20260506/dcls_max_standard_lif_seed2/best.pth` | `2652d319139419c71d9dffcc405ef9854f811f7cd3b0daadc2c838cc93355fbc` |
| `results/vertex/director_ai_tim_20260506/dcls_max_standard_lif_seed2/best_rounded.pth` | `b4e5637839a27cdb4522a6861bdfc9364ff6a189b7cbdcdf766d15cbc0c1d008` |
| `results/vertex/director_ai_tim_20260506/dcls_max_standard_lif_seed2/last.pth` | `a68d6076a290856633dd6704b24815e8de14137b9ebcbd55d2c13d80f5b9d134` |
| `results/vertex/director_ai_tim_20260506/dcls_max_standard_lif_seed4/best.pth` | `ebf313df1db49b59803769fca50c5cd2720ee71517a289d43e83c2311dc0323b` |
| `results/vertex/director_ai_tim_20260506/dcls_max_standard_lif_seed4/best_rounded.pth` | `5cff50cbc7aae3afce880f96ef8c5565e32a658c61370b18d73fa3ef3197cb8d` |
| `results/vertex/director_ai_tim_20260506/dcls_max_standard_lif_seed4/last.pth` | `150f45d75f35379d2ccbb2a7f1de852196aa821de41988805b950d9e82f36a65` |

`best.pth` is the epoch with the best validation accuracy when the delays are rounded to whole steps. `best_rounded.pth`
holds the same state with rounded delays, as hardware needs them. `last.pth` is the last epoch.

## Model

140 input channels, two hidden layers with 128 leaky integrate-and-fire neurons each and 20 outputs, one for each digit
in German and English. Each input channel and each neuron of the first hidden layer has one learned delay. During
training a delay is a triangular window whose width shrinks to zero (Hammouamri et al. 2024,
[arXiv:2306.17670](https://arxiv.org/abs/2306.17670)).

## Training

Script `data/masquelier_shd/train_dcls_max.py`, 150 epochs on one NVIDIA T4, window width from 15 to 0 along a cosine,
no penalty on the delays. The `config.json` beside each file holds the settings and results, `training_log.csv` the
course. The script builds on training code of the method's authors that is not part of this repository, so the runs cannot
be repeated from the repository alone.

## Measured Results

| | Seed 2 | Seed 4 |
|---|---:|---:|
| Validation accuracy of `best_rounded.pth` | 78.67 % | 83.43 % |
| Test accuracy of `best_rounded.pth` | 75.01 % | 78.75 % |
| Test accuracy of `last.pth` | 74.49 % | 76.46 % |

The states were chosen on the validation data, not on the test data. Two seeds differ by almost four percentage points,
so a single run says little about the method.

## Limits

- Published networks with learned delays reach more than 90 % on this data set. These states document an experiment about
  whole-step delays; they are not the best that the method gives.
- The `reference` field of both `config.json` files names a wrong arXiv number, 2306.00817. The link above is right.
- Only the 20 spoken digits of the data set were learned. Do not use the states for other speech.

## Licence and Data

The weights are under AGPL-3.0-or-later with a commercial licence on request; see
[Licensing](../development/licensing.md). The Spiking Heidelberg Digits (Cramer et al. 2022) are published by the
[Zenke laboratory](https://zenkelab.org/datasets/) under their own terms and are not part of the repository.
