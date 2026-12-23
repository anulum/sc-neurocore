<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — Model cards of the weight files
-->

# Model Cards

A model card says what a weight file is, how it was made, what was measured and what it must not be used for. Every
weight file that the repository tracks has one; a test compares each path and SHA-256 digest with the files.

| Card | Files | Trained | In the installed package |
|---|---:|---|---|
| [Convolutional networks for MNIST](mnist_conv.md) | 2 | yes, on MNIST | no |
| [Delay networks for spoken digits](shd_delays.md) | 6 | yes, on Spiking Heidelberg Digits | no |
| [Initial weights of the model zoo](model_zoo_initial_weights.md) | 3 | no, random | yes |

The recorded networks under `tests/fixtures/nir_interop/` come from other projects and only test the import. Their origin
and licence stand beside them.

The repository holds no data set. The cards name the data sets that were used and where they are published.

## Add a Weight File

Add its path and digest to the card of its model, or write a new card with the same sections. Load a file only when its
digest matches: a checkpoint in the PyTorch format can carry code.
