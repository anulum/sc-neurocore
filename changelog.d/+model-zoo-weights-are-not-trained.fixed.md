<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The documentation no longer calls the weights that `load_pretrained` loads trained. They are random initial weights: no
data set was used, and the three networks do not classify anything. Tutorial 35 had claimed 95.5 % accuracy, and five of
its ten neuron counts and the speed-up of the Rust backend were wrong; it is written anew, and a test compares its
printed results.
