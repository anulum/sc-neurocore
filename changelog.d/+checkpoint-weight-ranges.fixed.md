<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Importing signed eight-bit weights could turn zero into a probability of 128.
`SCBridge` now scales the full integer range and very large finite floating
point weights into the unit interval for unipolar layers. It previously
loaded `[-1, 1]` as `[0, 1]` in a bipolar layer, losing the negative sign.
If this affected your results, reload the original weights and repeat
the calculation. An infinity or a NaN in a matching matrix now stops
the import before any layer changes.
