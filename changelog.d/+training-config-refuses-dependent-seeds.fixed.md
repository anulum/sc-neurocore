<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`DifferentiableSCConfig` refuses two seeds whose streams depend on each other: seeds that start a generator in the
same state, and register seeds at a distance that spoils the product. Seeds 1 and 2 of the 16-bit register gave 0.25
for 0.25 × 0.5. Configurations with such seeds need another `weight_seed`.
