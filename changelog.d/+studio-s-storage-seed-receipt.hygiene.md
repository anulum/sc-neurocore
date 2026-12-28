<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Studio's storage seed receipt, `platform/storage_seed_files.py`, leaves the coverage omit list and is measured by
the full-suite gate; the omit pattern that covered it is replaced by exact pins of the six other files it held.
The staging copy writes each received chunk with one call, because its buffered stream writes every byte or
raises, so the guard against a write that made no progress, which no real stream could reach, is gone; the
stream's ownership is handed over through an exit stack instead of a lint suppression.
