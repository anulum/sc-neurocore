<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->
`sc-neurocore compile "<equation>"` prints for every function call of the circuit the largest error it measured, in
units of the model and in steps of the format, and advises `--function-lowering v2` when a fixed table is off by more
than one step. Before, a circuit that stayed silent because its tables were too coarse gave no hint of it.
