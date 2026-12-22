<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The surrogate gradients in `sc_neurocore.training` refuse a slope, beta, alpha or width that is not positive and
finite. A triangle of width zero gave NaN gradients, and a negative slope gave a gradient without bound, both without
an error.
