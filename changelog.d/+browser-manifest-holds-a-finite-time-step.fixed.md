<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`sc-neurocore deploy --target web` and `WebDeploymentConfig` refuse a time step that is infinite or not a number. The
manifest held `NaN` or `Infinity`, which is not JSON, so the generated page ended with a parse error of the browser.
