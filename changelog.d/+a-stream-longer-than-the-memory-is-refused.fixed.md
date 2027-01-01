<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`lfsr_encode_packed` and `lfsr_encode_bits` raise a `MemoryError` for a stream that the memory cannot hold. The native
core engine ended the Python program there. The C functions of the core engine, the evolution core and the hypervectors
that return nothing answer with a status now: 0 for done, 1 for a refused argument, which they had dropped without a
word. `hv_hamming` and `hv_similarity` give no number for a refused pointer instead of the distance of two different
vectors.
