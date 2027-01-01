<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`OnlineTrainer`: a neuron that fires learns from the voltage that made it fire. The distance from the threshold was
taken after the reset, where a neuron that had just fired looked far away and its trace was up to 36 times too small.
Lower layers are judged by the weights that gave the answer, no longer by weights that the same step had changed.
