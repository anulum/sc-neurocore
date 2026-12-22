<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The Studio desktop runtime job asserts the CPython 3.14.11 it now installs. The Python 3.14 switch moved its
interpreter, wheel tags and portable runtime to 3.14.11 but left two `sys.version_info == (3, 12, 16)` checks,
one on the producer and one on the bundled runtime, so the job failed on `f182e0a91` before assembling anything.
