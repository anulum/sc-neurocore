<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Verify camera batches produced by Spike Format Bridge with the
`dataset verify-dvs-projection` command or the `open_dvs_projection` Python
API. A selected receipt binds the batch order, digests, camera geometry and
clock. The consumer checks each batch before passing it to the chosen reader.
