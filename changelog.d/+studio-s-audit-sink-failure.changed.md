<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Studio's audit sink failure tests no longer replace ``Path.open`` and ``Path.read_text``: the audit file is made
read-only before an append, or unreadable before an export, so the operating system refuses for real, and each
refusal is checked not to carry the file's path.
