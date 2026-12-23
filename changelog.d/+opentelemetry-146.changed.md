<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The `studio` and `full` extras accept `opentelemetry-api` 1.46.1 and later 1.46 releases. They refuse 1.46.0 alone,
which does not take the positional logger arguments of FastAPI before 0.168.
