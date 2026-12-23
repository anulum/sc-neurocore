<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`SpikingLQR` computes its gain exactly. It used to stop after 200 rounds of a recursion: a system with a short time
step or a weak input got a gain up to fifty times too small, and an unstable one could stay unstable. A system that the
regulator cannot make stable is now refused with a `ValueError`.
