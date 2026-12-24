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
| `results/vertex/director_ai_tim_20260506/dcls_max_standard_lif_seed2/best.safetensors` | `0e0c74b1ca2650e4a1d5fbd383ff71305b7fc3b55cb32a8635f76d5ed3c40d34` |
| `results/vertex/director_ai_tim_20260506/dcls_max_standard_lif_seed2/best_rounded.safetensors` | `419abe0a87d54fa815f0d2c63453795b407efa453fb4fbdf85b8095e3f44fdf2` |
| `results/vertex/director_ai_tim_20260506/dcls_max_standard_lif_seed2/last.safetensors` | `39a4d99c9c8bd1c79751563ed8583c467e1648232a3bf75053ec29c2934f7942` |
| `results/vertex/director_ai_tim_20260506/dcls_max_standard_lif_seed4/best.safetensors` | `9759abc32a6a9b7b0e73d6f1ce6d51bc63e486c3c9d70e6631219f2eba96fe58` |
| `results/vertex/director_ai_tim_20260506/dcls_max_standard_lif_seed4/best_rounded.safetensors` | `0b8d1cf05e0aef31ac23bbe14eea5250950315634f7d5aa61a1e39f5ba92dcf5` |
| `results/vertex/director_ai_tim_20260506/dcls_max_standard_lif_seed4/last.safetensors` | `a8c241cb4be70bec6342f288ba42cf03b665978df924db35b14dd1294c997b44` |

`best.safetensors` is the epoch with the best validation accuracy when the delays are rounded to whole steps. `best_rounded.safetensors`
holds the same state with rounded delays, as hardware needs them. `last.safetensors` is the last epoch.

The files are in the Safetensors format, which holds no code. Up to version 4.3.0 they were PyTorch files; the
[training page](../benchmarks/training.md#verify-the-released-weights) shows how to compare both.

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
| Validation accuracy of `best_rounded.safetensors` | 78.67 % | 83.43 % |
| Test accuracy of `best_rounded.safetensors` | 75.01 % | 78.75 % |
| Test accuracy of `last.safetensors` | 74.49 % | 76.46 % |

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
