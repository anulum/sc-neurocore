<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A figure from `POST /api/export/svg` with a fresh random trial did not say which seed it shows, so nobody could make it
again. Its `<desc>` element, which is not drawn, holds the model, the time step, the seed and the digest of the
experiment now. `traces_to_svg` takes this sentence as `description`.
