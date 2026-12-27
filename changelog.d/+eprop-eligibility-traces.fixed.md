<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`EpropTrainer` follows the rule of Bellec et al. (2020). It multiplied each raw input by the pseudo-derivative and
filtered the product; the rule filters the input like the membrane and multiplies that by the pseudo-derivative, which
the trainer also read after the reset, where it is smallest for the neurons that fired. The readout averages the spikes
over `tau_trace`, as the filter of the traces assumes, so `output` is smooth now and a learning rate chosen for an
earlier version has to be chosen again. `train_sequence` refuses inputs and targets of different lengths.
