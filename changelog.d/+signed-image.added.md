<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The release image on GHCR will be signed with cosign and carry an attested SPDX bill of materials beside its build
provenance. The Docker workflow reads all three back from the registry (`tools/check_image_referrers.py`) and fails if
one is missing.
