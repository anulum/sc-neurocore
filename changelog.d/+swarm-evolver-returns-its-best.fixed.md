<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`SwarmEvolver.get_best_weights()` returns the weights that reached the best fitness. It looked up their place
in the following generation before and returned another individual in 19 of 20 runs, mostly an offspring that
had never been evaluated. Weights that an earlier version saved are not those of the reported fitness.
