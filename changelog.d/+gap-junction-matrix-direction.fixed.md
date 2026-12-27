<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`GapJunction.current_matrix` refuses a rectifying junction. It used to ignore `rectification` without a word and gave the
currents of an ohmic one; a symmetric matrix does not say which of two neurons is the presynaptic one. `current` handles
rectifying junctions as before.
