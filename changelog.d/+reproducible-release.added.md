<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Releases of `sc-neurocore` are built twice, on two machines, with one recipe (`tools/build_release_payload.py`), and
stop if a byte differs. Each GitHub Release will carry the record of the comparison and the Sigstore bundle that signs
its attachments. CI builds the package twice on every push. Before, the file modes and times of the build machine went
into the archives.
