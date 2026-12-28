<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`SCLearningLayer` and `EWC_SCLayer` applied the learning rate twice, so weights moved with its square, and ignored
`ltd_ratio` in the size of a step. They now move by the rate once. `base_seed`, 0 included, fixes the initial weights and
every draw; NumPy's global generator is no longer used. Runs with a seed give other numbers than before.
