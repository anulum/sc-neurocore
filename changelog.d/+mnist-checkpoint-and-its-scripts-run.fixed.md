<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The MNIST checkpoint in `weights/` can be loaded by `examples/12_load_pretrained_model.py`. It held the exported
weights as NumPy arrays, which safe loading refuses. All values are the same bit for bit; only the container changed,
so the file has a new SHA-256. `tools/train_pretrained_mnist.py` failed after the training, before it saved anything,
and the export at the end of the two examples failed as well.
