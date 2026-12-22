<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`SECURITY.md` and the NeuroML guide now warn that the `neuroml` extra installs
PyTables, for which CVE-2026-134019 has no repaired version. SC-NeuroCore does not
import PyTables; the fault concerns HDF5 files opened with libNeuroML, PyTables or
`pandas.read_hdf`.
