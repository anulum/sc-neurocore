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
files are refused with `NirRefusal` now, before HDF5 reads the heap. Virtual datasets and external storage were refused
only after HDF5 had opened them, for which a damaged list of their sources made it take memory without an end. They are
recognised by the header of the dataset now. A dataset of texts whose fill value stands in a table for the whole file is
refused too; `nir.write()` does not write such files.
