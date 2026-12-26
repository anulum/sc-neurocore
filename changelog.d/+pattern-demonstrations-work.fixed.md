<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`sc_neurocore.experiments.demo_sc_pipeline` never produced a spike, because its current held the membrane at
0.43 of the threshold. The current range is three times as wide now and the neuron fires at about 35 Hz.
The pattern demonstrations gave neighbouring trials partly the same random streams; every trial draws its own
now, so the printed rates and accuracies differ from earlier ones. The four copies of the trial code are one
module, `sc_neurocore.experiments.pattern_trials`; the demonstrations keep the functions that they offered.
The demonstrations return what they compute, and `demo_pattern_pca --output FILE` writes its figure to a file.
