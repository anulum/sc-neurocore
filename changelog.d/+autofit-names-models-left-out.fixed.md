<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`sc_neurocore.autofit.fit` says which candidates it leaves out. A name that no neuron model has, a model without a
voltage and one that cannot follow the current give a `RuntimeWarning` with the reason; before, they were missing in
the results without a word. A fit without named candidates no longer tries `HindmarshRoseNeuron`, `ThetaNeuron` and
`ResonateAndFireNeuron`, which have no voltage and never gave a result.
