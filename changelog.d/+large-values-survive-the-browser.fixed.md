<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Studio verifies evidence and replays packs that hold very large values after a
browser saved them. A browser writes a whole number from 2^53 up to 1e21 as its
shortest digits and zeros, which the server read as a different integer: it
refused the evidence of a run that grew without bound, and called its replay
pack changed. Seals and pack identities of earlier files stay the same, and a
seed still keeps every digit.
