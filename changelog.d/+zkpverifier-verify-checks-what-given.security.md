<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`ZKPVerifier.verify` checks what it is given: the opened stream against the commitment, the challenge against the one
the commitment asks for, and the stated bit against the stream. It returned `True` for every input before. The
documentation now says what the protocol is, a hash commitment with a full opening, and no longer calls it a
zero-knowledge proof.
