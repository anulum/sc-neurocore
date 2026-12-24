<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — Model weight format
-->

The eight MNIST and Vertex checkpoints now use Safetensors. Update the file extension and the trusted SHA-256
digest together. The model tensors, training results and exported matrices are unchanged.
Both checkpoint readers reject duplicate fields and non-finite numbers in the embedded
training metadata. Tensor values are unchanged.
`tools/train_pretrained_mnist.py` writes this format only and refuses an `--output` with another ending before it trains.
