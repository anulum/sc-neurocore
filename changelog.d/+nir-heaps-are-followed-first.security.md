<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The check of NIR files follows the heaps in which HDF5 keeps names and texts. A damaged heap of names made HDF5 take
memory without an end, and a damaged collection of texts made it hang; HDF5 1.10 could also end the process there. Such
files are refused with `NirRefusal` now, before HDF5 reads the heap.
