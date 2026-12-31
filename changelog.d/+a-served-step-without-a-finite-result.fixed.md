<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The inference server answered a step whose result was infinite or not a number with `Infinity` or `NaN`, which is
not JSON and which strict readers refuse. It answers with status 500 and says what happened. Steps with finite
results are answered as before.
