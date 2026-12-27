<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

In the networks of `sc_neurocore.model_zoo` a step of 1 ms is 1 ms for every neuron, and every population fires. Until
now the inhibitory neurons of `decision_making_circuit` ran at half speed, the neurons of `cortical_column` at a tenth
and the excitatory ones of `working_memory_circuit` at a fiftieth. The outputs of the three classifiers fired in almost
every step, and seven of the eight populations of `cortical_column` were silent. Weights and inputs are new, and
each population of the column has the background sources of Potjans and Diesmann; the numbers of spikes differ from 4.3.0.
