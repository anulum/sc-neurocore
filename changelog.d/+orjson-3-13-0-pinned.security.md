<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

orjson 3.13.0, pinned only by the CI optics lock through gdsfactory, carries four advisories published on
2026-12-08 and 2026-12-10 (PYSEC-2026-4403 to PYSEC-2026-4406: a key substitution through hash collisions, two
heap buffer overflows in serialisation and a use-after-free in decoding) and has no fixed release. The Python
lock audit and the security packet can now accept a pip-audit advisory on a CI-only lock while no fixed release
exists, for at most two weeks per review. The four orjson advisories are accepted until 2026-12-18; sc_neurocore
does not import orjson, and any fixed release, any non-CI lock that pins it or the review date ends the
acceptance.
