<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The job that signs the release attachments checks them with plain commands only,
which start no other program and write no file before the signature. A staged
file that is empty, or whose name holds a folder, a blank, a leading dot or two
dots in a row, ends the job, as does a line of the manifest that is no checksum.
