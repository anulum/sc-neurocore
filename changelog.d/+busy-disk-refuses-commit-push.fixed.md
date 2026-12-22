<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A busy disk no longer refuses a commit or a push that has no fault. The documentation ratchets and the preflight gave
Git 30 seconds to list the files of the checkout, and Cargo 10 seconds to answer; on a loaded workstation the listing
took 56 seconds. Both now have three minutes.
