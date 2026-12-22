<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Studio's finish client, chunk framing and finish protocol, `platform/storage_finish_client.py`,
`platform/storage_finish_chunks.py` and `platform/storage_finish_protocol.py`, leave the coverage omit list and
are measured by the full-suite gate. New tests hold a recording read from a worker's spool for its finish: a file
of another size than declared is refused before it is hashed, bytes unlike the declared digest fail integrity
verification, and a recording whose modification time really moves while it is verified is refused with its
private copy already closed. A verified recording is sent from its private copy, frame by frame, and sealed byte
for byte even when the spool file is overwritten after verification.
