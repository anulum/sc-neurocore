<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Paired recording validation and decoding now raise `DatastreamValidationError`
when the source mode is a JSON array or object, or a telemetry or optimiser
number exceeds the floating-point range. The error names the affected field.
