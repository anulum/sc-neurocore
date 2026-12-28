<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->
The architecture search of `sc_neurocore.nas` has a budget of multipliers (`max_multipliers`), by default those of the
target. It compared only look-up tables and offered networks that need several times the multipliers of the device. The
architecture doctor judges the scarcest resource, `fit_to_target` and the platform comparison name what is exceeded,
and the power model of `deploy` lists the multipliers and the clock that a routed layer reached.
