<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`EnergyLandscape.analyze()` takes energies that differ only by the rounding of their sums for one level. With weights
such as 0.1 and 0.3 a level fell apart: `spectral_gap` was about 2e-16 in place of 0.2, `degeneracy` too small and
`n_unique_energies` too large.
