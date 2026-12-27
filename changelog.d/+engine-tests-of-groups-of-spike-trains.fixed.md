<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

In the compiled engine `py_unitary_events`, `py_cell_assembly_detection` and `py_synfire_chain_detection` compare with
chance as the Python functions do. The number of coincidences had not entered the test of unitary events, assemblies
of similar strength were mixed, and a chain needed no delay that is more frequent than chance. The default threshold
of an assembly is 1 instead of 2, and `py_synfire_chain_detection` has the new parameter `alpha`.
