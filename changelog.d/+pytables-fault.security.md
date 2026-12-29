<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The `neuroml` extra requires PyTables 3.12 or newer, which can open an HDF5 file without running code that stands in it
(CVE-2026-134019). It still runs such code by default. `SECURITY.md` and the NeuroML guide name the setting that turns
it off for libNeuroML, PyTables and `pandas.read_hdf`. SC-NeuroCore itself does not import PyTables.
