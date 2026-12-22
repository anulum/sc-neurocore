<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The test of the schema loader's `tomli` path passes on CPython 3.15, whose compiled `tomli` has no code for an older
Python. It runs in an interpreter of its own and compares the result with that of `tomllib`.
