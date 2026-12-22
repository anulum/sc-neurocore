<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`population_decode` returns NaN for a sample without spikes and sends no gradient back from it. It returned 0, which is
also a decoded value, with a gradient of up to 1e8 times the preferred values. Integer and double preferred values are
accepted; values that do not fit the number of neurons are refused.
