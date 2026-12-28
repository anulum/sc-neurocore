<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Studio's training stream and training job tests no longer shorten the stream's terminal grace window or replace
torchvision's MNIST dataset: the stream test holds the record unsealed for longer than the product's own window
and times the stream against it, and the MNIST test trains on a small dataset in the real MNIST file format,
placed where Studio looks for it and loaded by torchvision itself.
